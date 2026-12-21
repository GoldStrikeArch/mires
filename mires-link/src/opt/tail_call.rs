//! SSA self-tail-call elimination and iterative recursive `Box<T>` drop-glue lowering.
//!
//! Both passes operate purely on verified JIR-R [`Func`]s before physical ABI rewriting and fail
//! closed (leaving the original function untouched) whenever any safety or verification check
//! cannot be proven statically.
//!
//! 1. **Self-tail-call elimination ([`eliminate_self_tail_calls_verified`])**: converts direct
//!    self-recursive calls in true tail position into back-edges to a fresh loop header receiving
//!    the function's entry parameters. Rejects any function with an escaping frame-local
//!    `BorrowView`/`RawView` because `lower/js` hoists boxed cell allocations to the function
//!    prelude rather than allocating a fresh box per loop iteration.
//! 2. **Iterative recursive `Box<T>` drop-glue lowering ([`eliminate_recursive_drop_glue`])**:
//!    turns 0..=4-hop tail-recursive `DropGlue(Box<T, Global>)` cycles (`Box<Node> -> Node ->
//!    Option<Box<Node>> -> Box<Node>`, `Box<List> -> List -> Box<List>`, etc.) into an O(1)-stack,
//!    O(1)-space loop inside `DropGlue(Box<T>)`. Under `AllocatorProvider::Default` (or when
//!    `Box<T>` was committed to `NativeBox` in `repr_bodies`), extracts the child `Box<T>` value
//!    before freeing the dead parent `Box<T>`, preserving exact Rust drop order on both normal
//!    return and panic unwind.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use mires_jir_ssa::repr::{
    BlockTarget, Carrier, CellDef, CellId, Func, InvokeOp, Op, OpKind, PassResult, Proj, RBlock,
    RBlockId, RCallee, RTerm, Root, ValueDef, ValueId, VerifiedFunc,
};
use mires_object::index_vec::IndexVec;
use mires_object::item::AllocatorProvider;
use mires_object::jir::interns::{Interns, SigId, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId, SourceFact};
use mires_object::jir::semantic::{
    BodySemantic, CallSemantic, Callee, ConstTree, DropGlue, GlobalReference, StandardOperation,
    TypeId,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, FieldKey, NominalAbi, PinnedBoundary, RepresentationCandidate,
    SigDescriptor, TypeDescriptor, TypeKind, TypeTable,
};
use mires_object::object::ItemKind;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::opt::cfg::Cfg;
use crate::opt::observed_carriers;
use crate::plan::native_types::NativeBody;
use crate::ptr_key::InternsKey;

const MAX_TAIL_HOPS: usize = 16;
const MAX_DROP_WRAPPER_HOPS: usize = 4;
const MAX_WRAPPER_BLOCKS: usize = 64;
const MAX_WRAPPER_OPS: usize = 256;
const MAX_FREE_BLOCKS: usize = 16;
const MAX_FREE_OPS: usize = 48;

/// Statistics reported by self-tail-call elimination on one function.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SelfTcoStats {
    pub sites_eliminated: u32,
}

/// Statistics reported by recursive drop-glue loopification across a function map.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DropGlueTcoStats {
    pub funcs_transformed: BTreeSet<JsName>,
    pub repr_bodies_replaced: BTreeSet<JsName>,
    pub new_callees: BTreeSet<JsName>,
}

/// Options governing whole-program or partition-scoped recursive drop-glue loopification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DropGlueTcoOptions {
    /// Whether any item in the program installs a custom `#[global_allocator]`.
    pub has_custom_allocator: bool,
    /// Allow inlining wrapper drop-glues from a different `Interns` universe (only safe when
    /// `table` owns mutable per-item `Interns` and cache invalidation is not partition-local).
    pub allow_cross_universe: bool,
}

#[derive(Clone, Debug)]
struct SelfTailSite {
    block: RBlockId,
    op_idx: usize,
    is_invoke: bool,
    args: Vec<ValueId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CarriedRet {
    Unit,
    Value(ValueId),
    Cell(CellId),
}

/// Returns `true` if `func` contains any direct self-recursive call in tail position and rewrites
/// every such site in place into a loop back-edge to a fresh loop header block.
///
/// Callers in the compiler driver should prefer [`eliminate_self_tail_calls_verified`], which
/// executes transactionally with full SSA verification and rollback on failure.
pub fn eliminate_self_tail_calls(
    self_name: &JsName,
    func: &mut Func,
    table: &TypeTable,
    interns: &Interns,
) -> bool {
    eliminate_self_tail_calls_inner(self_name, func, table, interns).sites_eliminated > 0
}

/// Transactionally applies self-tail-call elimination to a verified function, returning `Some`
/// iff at least one self-tail-call was eliminated and the result passed SSA verification.
pub fn eliminate_self_tail_calls_verified<S>(
    self_name: &JsName,
    func: &VerifiedFunc<S>,
    interns: &Interns,
) -> Option<(VerifiedFunc<S>, SelfTcoStats)> {
    if !func_has_direct_self_call(self_name, func.as_func(), interns) {
        return None;
    }
    let before_self_calls = count_direct_self_calls(self_name, func.as_func(), interns);
    let res = func.clone().try_pass_with_interns(
        interns,
        observed_carriers,
        |candidate| {
            if !eliminate_self_tail_calls(self_name, candidate, &interns.types, interns) {
                return PassResult::Abort(());
            }
            PassResult::Changed(())
        },
        |_| (),
    );
    let Ok((verified, ())) = res else {
        return None;
    };
    let after_self_calls = count_direct_self_calls(self_name, verified.as_func(), interns);
    let stats = SelfTcoStats {
        sites_eliminated: before_self_calls.saturating_sub(after_self_calls),
    };
    if crate::opt::witness::enabled()
        && (after_self_calls >= before_self_calls
            || verified.blocks.len() < 2
            || !matches!(verified.blocks[RBlockId(0)].term, RTerm::Goto(_)))
    {
        return None;
    }
    Some((verified, stats))
}

/// Runs [`eliminate_self_tail_calls_verified`] across every verified function in `funcs` (optionally
/// restricted to `only_names` when `Some`), returning the set of modified function names.
pub fn run_self_tail_calls<S>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    interns_overrides: Option<&BTreeMap<JsName, Arc<Interns>>>,
    only_names: Option<&BTreeSet<JsName>>,
) -> BTreeSet<JsName> {
    let mut modified = BTreeSet::new();
    for (name, res) in funcs.iter_mut() {
        if let Some(allowed) = only_names {
            if !allowed.contains(name) {
                continue;
            }
        }
        let Ok(func) = res else {
            continue;
        };
        let interns = interns_overrides
            .and_then(|map| map.get(name).map(Arc::as_ref))
            .or_else(|| table.get(name).and_then(|item| item.jir.interns()));
        let Some(interns) = interns else {
            continue;
        };
        if let Some((verified, _)) = eliminate_self_tail_calls_verified(name, func, interns) {
            *func = verified;
            modified.insert(name.clone());
        }
    }
    modified
}

/// Returns `true` if `table` contains any item with a custom or conflicting global allocator.
pub fn table_has_custom_allocator(table: &BTreeMap<JsName, LinkItem>) -> bool {
    table.values().any(|item| {
        matches!(
            item.allocator_provider,
            AllocatorProvider::Custom | AllocatorProvider::Conflict
        )
    })
}

/// Collects up to `MAX_DROP_WRAPPER_HOPS` transitive drop-glue wrapper callee names starting from
/// `DropGlue(Box<T, Global>)` items in `seed_names` (for building helper bodies in partitioned
/// `dev` builds before running [`eliminate_recursive_drop_glue`]).
///
/// When `allowed_helpers` is `Some`, restricts collection to helpers inside that set that share
/// the exact same `Interns` universe as the originating seed so partition caches stay coherent.
pub fn collect_box_drop_wrapper_callees(
    table: &BTreeMap<JsName, LinkItem>,
    seed_names: &[JsName],
    allowed_helpers: Option<&BTreeSet<JsName>>,
) -> Vec<JsName> {
    let mut frontier: VecDeque<(JsName, usize, InternsKey<'_>)> = VecDeque::new();
    let mut seen: BTreeSet<JsName> = BTreeSet::new();
    let mut helpers: Vec<JsName> = Vec::new();
    let seed_set: BTreeSet<&JsName> = seed_names.iter().collect();

    for name in seed_names {
        let Some(item) = table.get(name) else {
            continue;
        };
        if !is_global_box_drop_glue_item(item) {
            continue;
        }
        let Some(seed_interns) = item.jir.interns() else {
            continue;
        };
        if seen.insert(name.clone()) {
            frontier.push_back((name.clone(), 0, InternsKey::new(seed_interns)));
        }
    }

    while let Some((cur, depth, seed_interns_key)) = frontier.pop_front() {
        if depth > MAX_DROP_WRAPPER_HOPS {
            continue;
        }
        let Some(item) = table.get(&cur) else {
            continue;
        };
        let mut next_targets: Vec<JsName> = Vec::new();
        if let (Some(fn_body), Some(interns)) =
            (item.jir.body().and_then(|b| b.as_fn()), item.jir.interns())
        {
            for block in &fn_body.blocks {
                match &block.terminator {
                    mires_object::jir::semantic::Terminator::Drop {
                        glue: DropGlue::Direct(direct),
                        ..
                    } => {
                        if let Some(target_name) = interns.str(direct.link_name) {
                            next_targets.push(JsName::new(target_name.to_owned()));
                        }
                    }
                    mires_object::jir::semantic::Terminator::Call(call) => {
                        if let Callee::Direct(direct) = &call.callee {
                            if let Some(target_name) = interns.str(direct.link_name) {
                                next_targets.push(JsName::new(target_name.to_owned()));
                            }
                        }
                    }
                    _ => {}
                }
            }
        } else {
            for dep in &item.refs {
                next_targets.push(dep.clone());
            }
        }

        for target in next_targets {
            if let Some(allowed) = allowed_helpers {
                if !allowed.contains(&target) {
                    continue;
                }
            }
            if !seen.insert(target.clone()) {
                continue;
            }
            let Some(target_item) = table.get(&target) else {
                continue;
            };
            if target_item.kind != ItemKind::Fn {
                continue;
            }
            if allowed_helpers.is_some()
                && !target_item
                    .jir
                    .interns()
                    .is_some_and(|ti| InternsKey::new(ti) == seed_interns_key)
            {
                continue;
            }
            if let Some(sem) = target_item.jir.semantic() {
                if !matches!(sem, BodySemantic::DropGlue { .. }) {
                    continue;
                }
            } else if !target_item
                .jir
                .summary()
                .is_some_and(|s| s.has_body() && s.abi().is_some_and(|a| a.parameters == 1))
            {
                continue;
            }
            if !seed_set.contains(&target) {
                helpers.push(target.clone());
            }
            if depth < MAX_DROP_WRAPPER_HOPS {
                frontier.push_back((target, depth + 1, seed_interns_key));
            }
        }
    }

    helpers
}

fn is_global_box_drop_glue_item(item: &LinkItem) -> bool {
    let (Some(BodySemantic::DropGlue { ty, .. }), Some(interns)) =
        (item.jir.semantic(), item.jir.interns())
    else {
        return false;
    };
    global_box_pointee(&interns.types, ty).is_some()
}

fn global_box_pointee(table: &TypeTable, box_ty: TypeId) -> Option<TypeId> {
    let desc = table.get(box_ty)?;
    if desc.candidate() != RepresentationCandidate::Box
        || desc.abi() != NominalAbi::Rust
        || desc.allocator() != AllocatorIdentity::Global
        || desc.boundary() != PinnedBoundary::None
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
    {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let pointee = *args.first()?;
    if pointee == box_ty {
        return None;
    }
    let pdesc = table.get(pointee)?;
    if !pdesc.layout.is_sized() || pdesc.layout.is_zst() {
        return None;
    }
    Some(pointee)
}

fn func_has_direct_self_call(self_name: &JsName, func: &Func, interns: &Interns) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if *item == func.item && interns.str(*link_name) == Some(self_name.as_str()) {
                    return true;
                }
            }
        }
    }
    false
}

fn count_direct_self_calls(self_name: &JsName, func: &Func, interns: &Interns) -> u32 {
    let mut count = 0u32;
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if *item == func.item && interns.str(*link_name) == Some(self_name.as_str()) {
                    count += 1;
                }
            }
        }
    }
    count
}

fn eliminate_self_tail_calls_inner(
    self_name: &JsName,
    func: &mut Func,
    table: &TypeTable,
    interns: &Interns,
) -> SelfTcoStats {
    if func.blocks.is_empty() {
        return SelfTcoStats::default();
    }
    // Never reuse a stack frame when any frame-local cell or value address can escape, because
    // `lower/js` hoists boxed cell allocations to the function prelude rather than allocating fresh
    // boxes per loop iteration.
    if has_escaping_frame_borrow(func) {
        return SelfTcoStats::default();
    }

    let borrowed_cells = collect_borrowed_cells(func);
    let entry_params: Vec<ValueId> = func.params().to_vec();
    let cfg = Cfg::of(func);

    let mut sites: Vec<SelfTailSite> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(block_id) {
            continue;
        }
        for (op_idx, op) in block.all_ops().enumerate() {
            let OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                args,
                track_caller,
                semantic: CallSemantic::Ordinary,
            } = &op.kind
            else {
                continue;
            };
            if *item != func.item || interns.str(*link_name) != Some(self_name.as_str()) {
                continue;
            }
            if !caller_location_matches_self(func.sig.abi.caller_location, *track_caller) {
                continue;
            }
            if !args_match_entry_params(func, &entry_params, args) {
                continue;
            }
            let is_invoke = block.is_invoke_op(op_idx);
            if !is_true_tail_return(func, table, &borrowed_cells, block_id, op_idx, is_invoke) {
                continue;
            }
            sites.push(SelfTailSite {
                block: block_id,
                op_idx,
                is_invoke,
                args: args.clone(),
            });
        }
    }

    if sites.is_empty() {
        return SelfTcoStats::default();
    }

    // Split `bb0` into a 0-op entry pre-header jumping to `loop_header`, which carries the
    // function's parameters as loop-carried block parameters.
    let loop_header = split_entry_to_loop_header(func);
    let entry_param_map: BTreeMap<ValueId, ValueId> = func.blocks[RBlockId(0)]
        .params
        .iter()
        .copied()
        .zip(func.blocks[loop_header].params.iter().copied())
        .collect();

    let mut eliminated = 0u32;
    for site in sites {
        let block_id = if site.block == RBlockId(0) {
            loop_header
        } else {
            site.block
        };
        let mapped_args: Vec<ValueId> = site
            .args
            .into_iter()
            .map(|v| entry_param_map.get(&v).copied().unwrap_or(v))
            .collect();
        let block = &mut func.blocks[block_id];
        if !site.is_invoke {
            block.plain_ops.truncate(site.op_idx);
        }
        block.term = RTerm::Goto(BlockTarget::new(loop_header, mapped_args));
        eliminated += 1;
    }

    prune_unreachable_and_compact(func);
    SelfTcoStats {
        sites_eliminated: eliminated,
    }
}

fn caller_location_matches_self(func_tracks_caller: bool, site: CallerLocation) -> bool {
    if func_tracks_caller {
        matches!(site, CallerLocation::Forward | CallerLocation::None)
    } else {
        matches!(site, CallerLocation::NotTracked | CallerLocation::None)
    }
}

fn args_match_entry_params(func: &Func, entry_params: &[ValueId], args: &[ValueId]) -> bool {
    if args.len() != entry_params.len() {
        return false;
    }
    for (&arg, &param) in args.iter().zip(entry_params.iter()) {
        let (Some(a_def), Some(p_def)) = (func.values.get(arg), func.values.get(param)) else {
            return false;
        };
        if a_def.ty != p_def.ty || a_def.carrier != p_def.carrier {
            return false;
        }
    }
    true
}

/// Moves `bb0`'s body into a new `loop_header` block whose block parameters mirror `bb0.params`,
/// rewrites all body uses of entry params to the loop-header params, redirects any existing edges
/// to `bb0` toward `loop_header`, and turns `bb0` into `Goto(loop_header, bb0.params)`.
fn split_entry_to_loop_header(func: &mut Func) -> RBlockId {
    let entry_params = func.blocks[RBlockId(0)].params.clone();
    let mut loop_params = Vec::with_capacity(entry_params.len());
    let mut param_map: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for &p in &entry_params {
        let def = func.values[p];
        let lp = func.values.push(def);
        loop_params.push(lp);
        param_map.insert(p, lp);
    }

    let old_ops = std::mem::take(&mut func.blocks[RBlockId(0)].plain_ops);
    let old_term = std::mem::replace(&mut func.blocks[RBlockId(0)].term, RTerm::Unreachable);
    let loop_header = func.blocks.push(RBlock {
        params: loop_params,
        plain_ops: old_ops,
        term: old_term,
    });

    for (bi, block) in func.blocks.iter_enumerated_mut() {
        if bi == RBlockId(0) {
            continue;
        }
        block.visit_values_mut(|v| {
            if let Some(&lp) = param_map.get(v) {
                *v = lp;
            }
        });
        block.term.targets_mut(|target| {
            if *target == RBlockId(0) {
                *target = loop_header;
            }
        });
    }

    func.blocks[RBlockId(0)].term = RTerm::Goto(BlockTarget::new(loop_header, entry_params));
    loop_header
}

fn collect_borrowed_cells(func: &Func) -> BTreeSet<CellId> {
    let mut borrowed = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    borrowed.insert(*c);
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    borrowed.insert(*c);
                }
                _ => {}
            }
        }
    }
    borrowed
}

/// Returns `true` if any `BorrowView`/`RawView` rooted at frame-local storage (i.e. whose path
/// does not begin with `Proj::Deref`) can escape beyond direct local reads/writes.
fn has_escaping_frame_borrow(func: &Func) -> bool {
    let mut tainted: BTreeSet<ValueId> = BTreeSet::new();
    let mut worklist: VecDeque<ValueId> = VecDeque::new();

    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } = &op.kind {
                if !matches!(path.first(), Some(Proj::Deref)) {
                    let Some(res) = op.result else {
                        return true;
                    };
                    if tainted.insert(res) {
                        worklist.push_back(res);
                    }
                }
            }
        }
    }

    if tainted.is_empty() {
        return false;
    }

    while let Some(cur) = worklist.pop_front() {
        for block in &func.blocks {
            for op in block.all_ops() {
                let mut uses_cur = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        uses_cur = true;
                    }
                });
                if !uses_cur {
                    continue;
                }
                match &op.kind {
                    // Direct read/write through the local view itself does not leak the address.
                    OpKind::Deref(ptr) if *ptr == cur => {}
                    OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {}
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        if let Some(res) = op.result {
                            if tainted.insert(res) {
                                worklist.push_back(res);
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(src),
                        path,
                        ..
                    } if *src == cur && matches!(path.first(), Some(Proj::Deref)) => {
                        if let Some(res) = op.result {
                            if tainted.insert(res) {
                                worklist.push_back(res);
                            }
                        }
                    }
                    // Anything else (calls, casts, storing the pointer into memory/aggregates/cells,
                    // binary offset, slice views, etc.) conservatively counts as an escape.
                    _ => return true,
                }
            }
            match &block.term {
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) if *v == cur => return true,
                RTerm::Switch { scrut, .. } if *scrut == cur => return true,
                _ => {
                    for (target, edge_args) in block.term.edges() {
                        let Some(tblock) = func.blocks.get(target) else {
                            continue;
                        };
                        for (&param, &arg) in tblock.params.iter().zip(edge_args.iter()) {
                            if arg == cur && tainted.insert(param) {
                                worklist.push_back(param);
                            }
                        }
                    }
                }
            }
        }
    }

    false
}

/// Checks whether a block reaches `RTerm::Throw(None)` across at most `MAX_TAIL_HOPS` empty
/// `Goto` blocks containing only `DropGlue::None` no-op drops.
fn is_trivial_rethrow_target(func: &Func, start: RBlockId) -> bool {
    let mut cur = start;
    let mut visited = BTreeSet::new();
    for _ in 0..MAX_TAIL_HOPS {
        if !visited.insert(cur) {
            return false;
        }
        let Some(block) = func.blocks.get(cur) else {
            return false;
        };
        if !block.plain_ops.iter().all(|op| {
            matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
            )
        }) {
            return false;
        }
        match &block.term {
            RTerm::Throw(None) => return true,
            RTerm::Goto(target) => cur = target.block,
            _ => return false,
        }
    }
    false
}

/// Checks whether the call at `(call_block, op_idx)` is in true tail-return position:
/// - if `Invoke`, its `unwind` target is a trivial `Throw(None)` rethrow;
/// - every op from right after the call to `RTerm::Return` is a no-op drop, `Copy`/`Move` of the
///   carried return value, `Const(Unit)` (for ZST returns), or store+load through a non-borrowed
///   return cell, across at most `MAX_TAIL_HOPS` `Goto` transitions.
fn is_true_tail_return(
    func: &Func,
    table: &TypeTable,
    borrowed_cells: &BTreeSet<CellId>,
    call_block: RBlockId,
    op_idx: usize,
    is_invoke: bool,
) -> bool {
    let ret_is_zst = table.is_zst(func.sig.result);
    let call_op = match func.blocks[call_block].op(op_idx) {
        Some(op) => op,
        None => return false,
    };

    let mut carried = if ret_is_zst {
        CarriedRet::Unit
    } else if let Some(res) = call_op.result {
        CarriedRet::Value(res)
    } else {
        return false;
    };
    let mut aliases: BTreeSet<ValueId> = BTreeSet::new();
    if let CarriedRet::Value(v) = carried {
        aliases.insert(v);
    }

    let (mut cur_block, mut start_op) = if is_invoke {
        let RTerm::Invoke { normal, unwind, .. } = &func.blocks[call_block].term else {
            return false;
        };
        if !is_trivial_rethrow_target(func, unwind.block) {
            return false;
        }
        (normal.block, 0usize)
    } else {
        (call_block, op_idx + 1)
    };

    let mut visited = BTreeSet::new();
    for _ in 0..MAX_TAIL_HOPS {
        if start_op == 0 && !visited.insert(cur_block) {
            return false;
        }
        let Some(block) = func.blocks.get(cur_block) else {
            return false;
        };
        for op in &block.plain_ops[start_op..] {
            match &op.kind {
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Const(ConstTree::Unit) if ret_is_zst => {}
                OpKind::Move(src) | OpKind::Copy(src) => {
                    if let CarriedRet::Value(_) = carried {
                        if aliases.contains(src) {
                            let Some(dst) = op.result else {
                                return false;
                            };
                            carried = CarriedRet::Value(dst);
                            aliases.insert(dst);
                            continue;
                        }
                    }
                    return false;
                }
                OpKind::CellStore { cell, v } => {
                    if let CarriedRet::Value(_) = carried {
                        if aliases.contains(v) && !borrowed_cells.contains(cell) {
                            carried = CarriedRet::Cell(*cell);
                            continue;
                        }
                    }
                    return false;
                }
                OpKind::CellLoad(cell) => {
                    if carried == CarriedRet::Cell(*cell) {
                        let Some(dst) = op.result else {
                            return false;
                        };
                        carried = CarriedRet::Value(dst);
                        aliases.insert(dst);
                        continue;
                    }
                    return false;
                }
                _ => return false,
            }
        }
        match &block.term {
            RTerm::Return(ret_opt) => {
                return match (carried, ret_opt) {
                    (CarriedRet::Unit, None) => true,
                    (CarriedRet::Unit, Some(r)) => {
                        func.values.get(*r).is_some_and(|d| table.is_zst(d.ty))
                    }
                    (CarriedRet::Value(_), Some(r)) => aliases.contains(r),
                    _ => false,
                };
            }
            RTerm::Goto(target) => {
                let Some(next_block) = func.blocks.get(target.block) else {
                    return false;
                };
                if let CarriedRet::Value(_) = carried {
                    for (&param, &arg) in next_block.params.iter().zip(target.args.iter()) {
                        if aliases.contains(&arg) {
                            carried = CarriedRet::Value(param);
                            aliases.insert(param);
                        }
                    }
                }
                cur_block = target.block;
                start_op = 0;
            }
            _ => return false,
        }
    }
    false
}

/// Drops blocks unreachable from `RBlockId(0)` and compacts both `func.blocks` and `func.values`
/// so every `ValueDef` remains defined exactly once for [`Func::verify`].
fn prune_unreachable_and_compact(func: &mut Func) {
    let n_blocks = func.blocks.len();
    if n_blocks == 0 {
        return;
    }

    let mut reachable = vec![false; n_blocks];
    let mut queue = VecDeque::new();
    reachable[0] = true;
    queue.push_back(RBlockId(0));
    while let Some(b) = queue.pop_front() {
        func.blocks[b].term.for_each_succ(|succ| {
            let idx = succ.0 as usize;
            if idx < n_blocks && !reachable[idx] {
                reachable[idx] = true;
                queue.push_back(succ);
            }
        });
    }

    if reachable.iter().any(|&r| !r) {
        let mut block_remap: Vec<Option<RBlockId>> = vec![None; n_blocks];
        let mut new_blocks: IndexVec<RBlockId, RBlock> = IndexVec::new();
        for (idx, block) in std::mem::take(&mut func.blocks).into_iter().enumerate() {
            if reachable[idx] {
                let new_id = new_blocks.push(block);
                block_remap[idx] = Some(new_id);
            }
        }
        for block in &mut new_blocks {
            block.term.targets_mut(|target| {
                if let Some(mapped) = block_remap.get(target.0 as usize).copied().flatten() {
                    *target = mapped;
                }
            });
        }
        func.blocks = new_blocks;
    }

    let n_values = func.values.len();
    let mut alive = vec![false; n_values];
    for block in &func.blocks {
        for &p in &block.params {
            if let Some(slot) = alive.get_mut(p.0 as usize) {
                *slot = true;
            }
        }
        for op in block.all_ops() {
            if let Some(r) = op.result {
                if let Some(slot) = alive.get_mut(r.0 as usize) {
                    *slot = true;
                }
            }
        }
    }
    if alive.iter().all(|&a| a) {
        return;
    }

    let mut val_remap: Vec<Option<ValueId>> = vec![None; n_values];
    let mut new_values: IndexVec<ValueId, ValueDef> = IndexVec::new();
    for (idx, def) in std::mem::take(&mut func.values).into_iter().enumerate() {
        if alive[idx] {
            val_remap[idx] = Some(new_values.push(def));
        }
    }
    let remap_v = |v: ValueId| val_remap.get(v.0 as usize).copied().flatten().unwrap_or(v);
    func.values = new_values;
    for block in &mut func.blocks {
        for p in &mut block.params {
            *p = remap_v(*p);
        }
        for mut op in block.all_ops_mut() {
            if let Some(r) = op.result_mut() {
                *r = remap_v(*r);
            }
            op.visit_values_mut(|v| *v = remap_v(*v));
        }
        block.term.visit_values_mut(|v| *v = remap_v(*v));
    }
}

// ---------------------------------------------------------------------------
// Part 2: Iterative recursive `Box<T, Global>` drop-glue lowering
// ---------------------------------------------------------------------------

/// Transforms tail-recursive `DropGlue(Box<T, Global>)` cycles in `funcs` into O(1)-stack
/// iterative loops, writing any cross-universe merged `Interns` directly into `table`.
///
/// When a transformed `DropGlue(Box<T>)` was previously committed as a `NativeBox` entry in
/// `repr_bodies`, elides `<Box<T> as Drop>::drop` completely and removes the entry from
/// `repr_bodies` so Phase C lowers the iterative, dealloc-free SSA loop instead of the recursive
/// 3-line `NativeBody`.
pub fn eliminate_recursive_drop_glue<S>(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    only_names: Option<&BTreeSet<JsName>>,
    options: DropGlueTcoOptions,
) -> DropGlueTcoStats {
    let mut overrides: BTreeMap<JsName, Arc<Interns>> = BTreeMap::new();
    let stats = eliminate_recursive_drop_glue_with_overrides(
        table,
        funcs,
        repr_bodies,
        &mut overrides,
        only_names,
        options,
    );
    for (name, new_interns) in overrides {
        if let Some(item) = table.get_mut(&name) {
            item.jir.use_shared_interns(new_interns);
        }
    }
    stats
}

/// Parallel-safe variant of [`eliminate_recursive_drop_glue`] taking `&table` immutably and
/// storing any updated per-item `Interns` in `interns_overrides` (for isolated ThinLTO partitions).
pub fn eliminate_recursive_drop_glue_with_overrides<S>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    interns_overrides: &mut BTreeMap<JsName, Arc<Interns>>,
    only_names: Option<&BTreeSet<JsName>>,
    options: DropGlueTcoOptions,
) -> DropGlueTcoStats {
    let mut stats = DropGlueTcoStats::default();
    let candidate_names: Vec<JsName> = funcs
        .iter()
        .filter_map(|(name, res)| {
            if res.is_err() {
                return None;
            }
            if let Some(allowed) = only_names {
                if !allowed.contains(name) {
                    return None;
                }
            }
            let item = table.get(name)?;
            if !is_global_box_drop_glue_item(item) {
                return None;
            }
            Some(name.clone())
        })
        .collect();

    if candidate_names.is_empty() {
        return stats;
    }

    for d_box_name in candidate_names {
        let is_native_box = repr_bodies.contains_key(&d_box_name);
        let outcome = try_loopify_box_drop_glue(
            &d_box_name,
            table,
            funcs,
            Some(interns_overrides),
            is_native_box,
            options,
        );
        let Some(LoopifiedBoxDrop {
            func: verified,
            new_interns: maybe_new_interns,
            spliced_callees,
        }) = outcome
        else {
            continue;
        };
        if let Some(new_interns) = maybe_new_interns {
            interns_overrides.insert(d_box_name.clone(), new_interns);
        }
        funcs.insert(d_box_name.clone(), Ok(verified));
        stats.funcs_transformed.insert(d_box_name.clone());
        stats.new_callees.extend(spliced_callees);
        if is_native_box {
            repr_bodies.remove(&d_box_name);
            stats.repr_bodies_replaced.insert(d_box_name);
        }
    }

    stats
}

fn item_interns<'a>(
    name: &JsName,
    table: &'a BTreeMap<JsName, LinkItem>,
    overrides: Option<&'a BTreeMap<JsName, Arc<Interns>>>,
) -> Option<&'a Interns> {
    overrides
        .and_then(|map| map.get(name).map(Arc::as_ref))
        .or_else(|| table.get(name).and_then(|it| it.jir.interns()))
}

fn pointee_of(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    match table.get(peeled)?.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => Some(pointee),
        _ => None,
    }
}

fn is_raw_pointer(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(TypeKind::RawPointer { .. })
    )
}

struct BoxDropHead {
    p0: ValueId,
    drop_bb: RBlockId,
    drop_oi: usize,
    is_invoke: bool,
    pointee_glue_name: JsName,
    normal_entry: Option<RBlockId>,
    unwind_entry: Option<RBlockId>,
}

/// Result of inspecting the post-drop continuation of `D_box`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PostDropKind {
    /// Post-drop continuation performs zero side effects before `Return`.
    Empty,
    /// Post-drop continuation performs `Box<T, Global>` deallocation only (safe to commute under
    /// `AllocatorProvider::Default`).
    BoxDealloc,
}

struct LoopifiedBoxDrop<S> {
    func: VerifiedFunc<S>,
    new_interns: Option<Arc<Interns>>,
    spliced_callees: BTreeSet<JsName>,
}

fn try_loopify_box_drop_glue<S>(
    d_box_name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    overrides: Option<&BTreeMap<JsName, Arc<Interns>>>,
    is_native_box: bool,
    options: DropGlueTcoOptions,
) -> Option<LoopifiedBoxDrop<S>> {
    let d_box_verified = funcs.get(d_box_name)?.as_ref().ok()?;
    let d_box_func = d_box_verified.as_func();
    let d_box_item = table.get(d_box_name)?;
    let d_box_interns = item_interns(d_box_name, table, overrides)?;

    let Some(BodySemantic::DropGlue { ty: box_ty, .. }) = d_box_item.jir.semantic() else {
        return None;
    };
    let _pointee_ty = global_box_pointee(&d_box_interns.types, box_ty)?;
    if d_box_func.blocks.is_empty()
        || d_box_func.params().len() != 1
        || d_box_func.sig.abi.caller_location
        || !d_box_interns.types.is_zst(d_box_func.sig.result)
        || Cfg::of(d_box_func).has_cycle()
    {
        return None;
    }

    let p0 = d_box_func.params()[0];
    let p0_def = d_box_func.values.get(p0)?;
    if p0_def.carrier != Carrier::Baseline {
        return None;
    }
    let p0_ty = p0_def.ty;
    if pointee_of(&d_box_interns.types, p0_ty) != Some(box_ty) {
        return None;
    }

    // Case A: `D_box` already has direct self-recursive tail drop(s) (e.g. after Phase O inlined
    // `D_T` / `D_OptBoxT` into `D_box`).
    if let Some(direct) = try_loopify_already_inlined_box_drop(
        d_box_name,
        d_box_verified,
        d_box_interns,
        box_ty,
        p0,
        p0_ty,
        is_native_box,
        options.has_custom_allocator,
    ) {
        return Some(LoopifiedBoxDrop {
            func: direct,
            new_interns: None,
            spliced_callees: BTreeSet::new(),
        });
    }

    // Case B: Canonical `D_box -> D_T -> ... -> D_box` 1..=4-hop drop-glue cycle.
    let head = parse_canonical_box_drop(d_box_name, d_box_func, d_box_interns, p0)?;
    let chain = find_tail_drop_chain(
        d_box_name,
        &head.pointee_glue_name,
        d_box_interns,
        table,
        funcs,
        overrides,
        options.allow_cross_universe,
    )?;

    let mut working_interns: Option<Interns> = None;
    let mut prepared_wrappers: Vec<(JsName, Func)> = Vec::with_capacity(chain.len());
    let mut spliced_callees: BTreeSet<JsName> = BTreeSet::new();

    for wrapper_name in &chain {
        let wrapper_func = funcs.get(wrapper_name)?.as_ref().ok()?.as_func();
        let wrapper_interns = item_interns(wrapper_name, table, overrides)?;
        collect_direct_callees(wrapper_func, wrapper_interns, &mut spliced_callees);

        if std::ptr::eq(d_box_interns, wrapper_interns) {
            prepared_wrappers.push((wrapper_name.clone(), wrapper_func.clone()));
        } else {
            if !options.allow_cross_universe {
                return None;
            }
            let dst = working_interns.get_or_insert_with(|| d_box_interns.clone());
            let remapped = remap_drop_wrapper_into_interns(wrapper_func, wrapper_interns, dst)?;
            prepared_wrappers.push((wrapper_name.clone(), remapped));
        }
    }

    let active_interns: &Interns = working_interns.as_ref().unwrap_or(d_box_interns);
    let mut candidate = d_box_func.clone();

    // Ensure `post_drop_norm` is valid before mutating.
    let (norm_entry, post_kind) = prepare_box_drop_post_blocks(
        &mut candidate,
        &head,
        box_ty,
        active_interns,
        is_native_box,
        options.has_custom_allocator,
    )?;

    // Build loop header + `cur_slot` cell before splicing wrappers.
    let entry_origin = candidate.values[p0].origin;
    let cur_slot = candidate.cells.push(CellDef {
        ty: box_ty,
        boxed: !active_interns.types.is_indirect(box_ty),
        origin: entry_origin,
    });
    let loop_header = split_entry_to_loop_header(&mut candidate);
    candidate.blocks[RBlockId(0)]
        .plain_ops
        .push(Op::effect(entry_origin, OpKind::CellAlloc(cur_slot)));

    let map_block = |b: RBlockId| if b == RBlockId(0) { loop_header } else { b };
    let drop_bb = map_block(head.drop_bb);
    let norm_entry = map_block(norm_entry);
    let unw_entry = head.unwind_entry.map(map_block);

    // Splice the first wrapper (`D_T`) at `D_box`'s unique pointee `Drop` site.
    let (first_name, first_wrapper) = prepared_wrappers.remove(0);
    debug_assert_eq!(first_name, head.pointee_glue_name);
    let site_origin = candidate.blocks[drop_bb]
        .op(head.drop_oi)
        .map_or(entry_origin, |op| op.origin);
    splice_drop_site(
        &mut candidate,
        drop_bb,
        head.drop_oi,
        first_wrapper,
        site_origin,
        &active_interns.types,
        if is_native_box { None } else { unw_entry },
    )?;

    // Splice each subsequent tail wrapper in `chain` (`D_OptBoxT`, etc.) wherever it appears in
    // tail position before `norm_entry`.
    for (wrapper_name, wrapper_func) in prepared_wrappers {
        let mut target_sites = find_drop_sites_reaching_free(
            &candidate,
            active_interns,
            &wrapper_name,
            norm_entry,
            if is_native_box { None } else { unw_entry },
        );
        if target_sites.is_empty() {
            return None;
        }
        // Splice in reverse op order within each block so indices remain valid.
        target_sites.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        for (bb, oi) in target_sites {
            let orig = candidate.blocks[bb]
                .op(oi)
                .map_or(entry_origin, |op| op.origin);
            splice_drop_site(
                &mut candidate,
                bb,
                oi,
                wrapper_func.clone(),
                orig,
                &active_interns.types,
                if is_native_box { None } else { unw_entry },
            )?;
        }
    }

    // Rewrite every tail-position `Drop(..., D_box)` back to `loop_header` (freeing `cur_box`
    // after extracting `next_box` when `post_kind == PostDropKind::BoxDealloc`).
    let self_sites = find_drop_sites_reaching_free(
        &candidate,
        active_interns,
        d_box_name,
        norm_entry,
        if is_native_box { None } else { unw_entry },
    );
    if self_sites.is_empty() {
        return None;
    }

    let b_free_continue = build_free_and_continue_block(
        &mut candidate,
        loop_header,
        cur_slot,
        box_ty,
        p0_ty,
        norm_entry,
        post_kind,
        entry_origin,
        &active_interns.types,
    )?;

    for (site_bb, site_oi) in self_sites {
        rewrite_tail_box_drop_to_loop(
            &mut candidate,
            site_bb,
            site_oi,
            b_free_continue,
            box_ty,
            p0_ty,
            &active_interns.types,
        )?;
    }

    prune_unreachable_and_compact(&mut candidate);

    let verified = match d_box_verified.clone().try_pass_with_interns(
        active_interns,
        observed_carriers,
        |slot| {
            *slot = candidate;
            PassResult::Changed(())
        },
        |_| (),
    ) {
        Ok((verified, ())) => verified,
        Err(()) => return None,
    };

    if crate::opt::witness::enabled() {
        if !Cfg::of(verified.as_func()).has_cycle() {
            return None;
        }
        // When replacing a `NativeBox` body, ensure no `Box::drop` / `dealloc` call was left in
        // the loopified body.
        if is_native_box && func_calls_box_dealloc(verified.as_func(), active_interns, box_ty) {
            return None;
        }
    }

    spliced_callees.remove(d_box_name);
    for w in &chain {
        spliced_callees.remove(w);
    }
    Some(LoopifiedBoxDrop {
        func: verified,
        new_interns: working_interns.map(Arc::new),
        spliced_callees,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "handles 0-hop already-inlined recursive Box drop glues using the same verified loopification core"
)]
fn try_loopify_already_inlined_box_drop<S>(
    d_box_name: &JsName,
    d_box_verified: &VerifiedFunc<S>,
    interns: &Interns,
    box_ty: TypeId,
    p0: ValueId,
    p0_ty: TypeId,
    is_native_box: bool,
    has_custom_allocator: bool,
) -> Option<VerifiedFunc<S>> {
    let func = d_box_verified.as_func();
    let table = &interns.types;
    let p0_derived = collect_p0_derived_values(func, interns, p0);
    let p0_aliases = collect_p0_direct_aliases(func, p0);

    // Collect every direct self-drop or self-call inside `D_box` whose normal continuation is
    // strictly a valid box-dealloc-and-return subgraph (never reading pointee fields or running
    // user drops).
    let cfg = Cfg::of(func);
    let mut sites: Vec<(RBlockId, usize, RBlockId, Option<RBlockId>, PostDropKind)> = Vec::new();
    for (bb, block) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bb) {
            continue;
        }
        for (oi, op) in block.all_ops().enumerate() {
            let is_self_drop = match &op.kind {
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => interns.str(target.link_name) == Some(d_box_name.as_str()),
                OpKind::Call {
                    callee: RCallee::Direct { item, link_name },
                    args,
                    semantic: CallSemantic::Ordinary,
                    ..
                } => {
                    *item == func.item
                        && interns.str(*link_name) == Some(d_box_name.as_str())
                        && args.len() == 1
                        && func.values.get(args[0]).is_some_and(|d| d.ty == p0_ty)
                }
                _ => false,
            };
            if !is_self_drop {
                continue;
            }
            let is_invoke = block.is_invoke_op(oi);
            let (norm_start, unw_opt) = if is_invoke {
                let RTerm::Invoke { normal, unwind, .. } = &block.term else {
                    continue;
                };
                if !normal.args.is_empty() || !unwind.args.is_empty() {
                    continue;
                }
                if !is_valid_box_unwind_subgraph(
                    func,
                    interns,
                    unwind.block,
                    &p0_aliases,
                    box_ty,
                    d_box_name,
                    has_custom_allocator && !is_native_box,
                ) {
                    continue;
                }
                (normal.block, Some(unwind.block))
            } else {
                // Plain op must be at the end of straight-line no-op tail before Goto/Return.
                if !block.plain_ops[oi + 1..].iter().all(|tail_op| {
                    matches!(
                        tail_op.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } | OpKind::Const(ConstTree::Unit)
                    )
                }) {
                    continue;
                }
                let next_bb = match &block.term {
                    RTerm::Return(None) => bb,
                    RTerm::Return(Some(r)) if table.is_zst(func.values[*r].ty) => bb,
                    RTerm::Goto(t) if t.args.is_empty() => t.block,
                    _ => continue,
                };
                (next_bb, None)
            };

            let post_kind = if norm_start == bb {
                PostDropKind::Empty
            } else {
                let Some(classified) = classify_box_post_drop_subgraph(
                    func,
                    interns,
                    norm_start,
                    &p0_derived,
                    &p0_aliases,
                    box_ty,
                    d_box_name,
                    has_custom_allocator && !is_native_box,
                    true,
                ) else {
                    continue;
                };
                if is_native_box {
                    PostDropKind::Empty
                } else {
                    classified
                }
            };
            sites.push((bb, oi, norm_start, unw_opt, post_kind));
        }
    }

    if sites.is_empty() {
        return None;
    }

    // All tail sites must agree on the same post-drop entry block (or all be Empty).
    let canonical_norm = sites[0].2;
    let canonical_kind = sites[0].4;
    if sites.iter().any(|&(_, _, n, _, k)| {
        k != canonical_kind || (canonical_kind == PostDropKind::BoxDealloc && n != canonical_norm)
    }) {
        return None;
    }

    let mut candidate = func.clone();
    let entry_origin = candidate.values[p0].origin;
    let cur_slot = candidate.cells.push(CellDef {
        ty: box_ty,
        boxed: !table.is_indirect(box_ty),
        origin: entry_origin,
    });
    let loop_header = split_entry_to_loop_header(&mut candidate);
    candidate.blocks[RBlockId(0)]
        .plain_ops
        .push(Op::effect(entry_origin, OpKind::CellAlloc(cur_slot)));
    let map_block = |b: RBlockId| if b == RBlockId(0) { loop_header } else { b };
    let norm_entry = map_block(canonical_norm);

    if is_native_box {
        for &(bb, _, norm_b, unw_opt, _) in &sites {
            if norm_b != bb {
                let mapped_norm = map_block(norm_b);
                candidate.blocks[mapped_norm].plain_ops.clear();
                candidate.blocks[mapped_norm].term = RTerm::Return(None);
            }
            if let Some(unw_b) = unw_opt {
                let mapped_unw = map_block(unw_b);
                candidate.blocks[mapped_unw].plain_ops.clear();
                candidate.blocks[mapped_unw].term = RTerm::Throw(None);
            }
        }
    }

    let b_free_continue = build_free_and_continue_block(
        &mut candidate,
        loop_header,
        cur_slot,
        box_ty,
        p0_ty,
        norm_entry,
        canonical_kind,
        entry_origin,
        table,
    )?;

    for (bb, oi, _, _, _) in sites {
        let site_bb = map_block(bb);
        rewrite_tail_box_drop_to_loop(
            &mut candidate,
            site_bb,
            oi,
            b_free_continue,
            box_ty,
            p0_ty,
            table,
        )?;
    }

    prune_unreachable_and_compact(&mut candidate);
    if is_native_box && func_calls_box_dealloc(&candidate, interns, box_ty) {
        return None;
    }
    let verified = match d_box_verified.clone().try_pass_with_interns(
        interns,
        observed_carriers,
        |slot| {
            *slot = candidate;
            PassResult::Changed(())
        },
        |_| (),
    ) {
        Ok((verified, ())) => verified,
        Err(()) => return None,
    };
    if crate::opt::witness::enabled() && !Cfg::of(verified.as_func()).has_cycle() {
        return None;
    }
    Some(verified)
}

fn parse_canonical_box_drop(
    d_box_name: &JsName,
    func: &Func,
    interns: &Interns,
    p0: ValueId,
) -> Option<BoxDropHead> {
    // Walk straight-line pure pointer extraction from `bb0` to the unique `DropGlue::Direct` op.
    let mut cur = RBlockId(0);
    let mut visited = BTreeSet::new();
    let mut found: Option<BoxDropHead> = None;

    for _ in 0..MAX_TAIL_HOPS {
        if !visited.insert(cur) {
            return None;
        }
        let block = func.blocks.get(cur)?;
        for (oi, op) in block.plain_ops.iter().enumerate() {
            match &op.kind {
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    let target_name = JsName::new(interns.str(target.link_name)?.to_owned());
                    if target_name == *d_box_name {
                        return None;
                    }
                    found = Some(BoxDropHead {
                        p0,
                        drop_bb: cur,
                        drop_oi: oi,
                        is_invoke: false,
                        pointee_glue_name: target_name,
                        normal_entry: None,
                        unwind_entry: None,
                    });
                    break;
                }
                OpKind::Drop {
                    glue: DropGlue::Dynamic,
                    ..
                }
                | OpKind::Call { .. }
                | OpKind::Host { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::StoreThrough { .. }
                | OpKind::SetField { .. }
                | OpKind::SetDiscriminant { .. }
                | OpKind::Assert { .. } => return None,
                _ => {}
            }
        }
        if found.is_some() {
            break;
        }
        match &block.term {
            RTerm::Goto(target) if target.args.is_empty() => {
                cur = target.block;
            }
            RTerm::Invoke { op, normal, unwind } => {
                let OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } = &op.as_op().kind
                else {
                    return None;
                };
                if !normal.args.is_empty() || !unwind.args.is_empty() {
                    return None;
                }
                let target_name = JsName::new(interns.str(target.link_name)?.to_owned());
                if target_name == *d_box_name {
                    return None;
                }
                found = Some(BoxDropHead {
                    p0,
                    drop_bb: cur,
                    drop_oi: block.plain_ops.len(),
                    is_invoke: true,
                    pointee_glue_name: target_name,
                    normal_entry: Some(normal.block),
                    unwind_entry: Some(unwind.block),
                });
                break;
            }
            _ => return None,
        }
    }

    let head = found?;

    // Confirm no other `DropGlue::Direct`/`Dynamic` exists anywhere in `D_box`.
    let mut direct_drop_count = 0usize;
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Drop {
                    glue: DropGlue::Direct(_),
                    ..
                } => direct_drop_count += 1,
                OpKind::Drop {
                    glue: DropGlue::Dynamic,
                    ..
                } => return None,
                _ => {}
            }
        }
    }
    if direct_drop_count != 1 {
        return None;
    }

    Some(head)
}

/// Ensures `D_box`'s post-drop continuation lives in a dedicated normal entry block `norm_entry`,
/// validates that it only performs box deallocation (or nothing), and elides deallocation when
/// `is_native_box` is true.
fn prepare_box_drop_post_blocks(
    func: &mut Func,
    head: &BoxDropHead,
    box_ty: TypeId,
    interns: &Interns,
    is_native_box: bool,
    has_custom_allocator: bool,
) -> Option<(RBlockId, PostDropKind)> {
    let p0_derived = collect_p0_derived_values(func, interns, head.p0);
    let p0_aliases = collect_p0_direct_aliases(func, head.p0);

    let norm_entry = if head.is_invoke {
        head.normal_entry?
    } else {
        // Split plain post-drop ops out of `head.drop_bb` into a dedicated `norm_entry` block.
        let tail_ops = func.blocks[head.drop_bb]
            .plain_ops
            .split_off(head.drop_oi + 1);
        let tail_term = std::mem::replace(&mut func.blocks[head.drop_bb].term, RTerm::Unreachable);
        let norm_bb = func.blocks.push(RBlock {
            params: Vec::new(),
            plain_ops: tail_ops,
            term: tail_term,
        });
        func.blocks[head.drop_bb].term = RTerm::Goto(BlockTarget::bare(norm_bb));
        norm_bb
    };

    if is_native_box {
        // `plan_box_drops` already proved `<Box<T, Global> as Drop>::drop` is a no-op under GC.
        func.blocks[norm_entry].plain_ops.clear();
        func.blocks[norm_entry].term = RTerm::Return(None);
        if let Some(unw) = head.unwind_entry {
            func.blocks[unw].plain_ops.clear();
            func.blocks[unw].term = RTerm::Throw(None);
        }
        return Some((norm_entry, PostDropKind::Empty));
    }

    let post_kind = classify_box_post_drop_subgraph(
        func,
        interns,
        norm_entry,
        &p0_derived,
        &p0_aliases,
        box_ty,
        &head.pointee_glue_name,
        has_custom_allocator,
        true,
    )?;

    if let Some(unw) = head.unwind_entry {
        if !is_valid_box_unwind_subgraph(
            func,
            interns,
            unw,
            &p0_aliases,
            box_ty,
            &head.pointee_glue_name,
            has_custom_allocator,
        ) {
            return None;
        }
    }

    Some((norm_entry, post_kind))
}

fn is_pure_box_layout_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "size_of_val"
            | "align_of_val"
            | "min_align_of_val"
            | "ub_checks"
            | "likely"
            | "unlikely"
            | "assume"
    )
}

/// Computes the set of values derived strictly from `p0` (and constants/pure projections of `p0`)
/// so post-drop validation can prove `B_free_norm` never touches any field of `*v_ptr`.
fn collect_p0_derived_values(func: &Func, interns: &Interns, p0: ValueId) -> BTreeSet<ValueId> {
    let mut derived = BTreeSet::new();
    derived.insert(p0);
    let mut changed = true;
    while changed {
        changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                if derived.contains(&res) {
                    continue;
                }
                let ok = match &op.kind {
                    OpKind::Const(_) => true,
                    OpKind::Copy(v)
                    | OpKind::Move(v)
                    | OpKind::Deref(v)
                    | OpKind::Field { base: v, .. }
                    | OpKind::Discriminant(v)
                    | OpKind::Unary { v, .. }
                    | OpKind::VtableEq { fat: v, .. }
                    | OpKind::Cast { v, .. } => derived.contains(v),
                    OpKind::Binary { l, r, .. } => derived.contains(l) && derived.contains(r),
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        path,
                        ..
                    } => {
                        derived.contains(v)
                            && path.iter().all(|step| match step {
                                Proj::Index(idx) => derived.contains(idx),
                                _ => true,
                            })
                    }
                    OpKind::SliceView { ptr, len } => {
                        derived.contains(ptr) && derived.contains(len)
                    }
                    OpKind::Aggregate { fields, .. } => fields.iter().all(|f| derived.contains(f)),
                    OpKind::Repeat { v, .. } => derived.contains(v),
                    OpKind::Intrinsic { name, args, .. }
                        if interns.str(*name).is_some_and(is_pure_box_layout_intrinsic) =>
                    {
                        args.iter().all(|a| derived.contains(a))
                    }
                    _ => false,
                };
                if ok && derived.insert(res) {
                    changed = true;
                }
            }
            for (target, args) in block.term.edges() {
                let Some(tblock) = func.blocks.get(target) else {
                    continue;
                };
                for (&param, &arg) in tblock.params.iter().zip(args.iter()) {
                    if derived.contains(&arg) && derived.insert(param) {
                        changed = true;
                    }
                }
            }
        }
    }
    derived
}

/// Computes the set of direct identity/reborrow aliases of `p0` itself (never following field
/// projections or dereferences into pointee data), proving that a canonical
/// `<Box<T, Global> as Drop>::drop` call acts strictly on `p0` rather than a child field.
fn collect_p0_direct_aliases(func: &Func, p0: ValueId) -> BTreeSet<ValueId> {
    let mut aliases = BTreeSet::new();
    aliases.insert(p0);
    let mut changed = true;
    while changed {
        changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                if aliases.contains(&res) {
                    continue;
                }
                let ok = match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) | OpKind::Cast { v, .. } => {
                        aliases.contains(v)
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        path,
                        ..
                    } => aliases.contains(v) && matches!(path.as_slice(), [] | [Proj::Deref]),
                    _ => false,
                };
                if ok && aliases.insert(res) {
                    changed = true;
                }
            }
            for (target, args) in block.term.edges() {
                let Some(tblock) = func.blocks.get(target) else {
                    continue;
                };
                for (&param, &arg) in tblock.params.iter().zip(args.iter()) {
                    if aliases.contains(&arg) && aliases.insert(param) {
                        changed = true;
                    }
                }
            }
        }
    }
    aliases
}

#[expect(
    clippy::too_many_arguments,
    reason = "verifies that the post-drop subgraph performs only Box<T, Global> deallocation"
)]
fn classify_box_post_drop_subgraph(
    func: &Func,
    interns: &Interns,
    start: RBlockId,
    p0_derived: &BTreeSet<ValueId>,
    p0_aliases: &BTreeSet<ValueId>,
    box_ty: TypeId,
    forbidden_callee: &JsName,
    has_custom_allocator: bool,
    allow_canonical_box_drop_call: bool,
) -> Option<PostDropKind> {
    let table = &interns.types;
    let mut visited: Vec<RBlockId> = Vec::new();
    let mut seen: BTreeSet<RBlockId> = BTreeSet::new();
    let mut queue: VecDeque<RBlockId> = VecDeque::new();
    seen.insert(start);
    queue.push_back(start);

    let mut total_ops = 0usize;
    let mut has_dealloc_call = false;
    let mut local_defs: BTreeSet<ValueId> = BTreeSet::new();

    while let Some(bb) = queue.pop_front() {
        if visited.len() >= MAX_FREE_BLOCKS {
            return None;
        }
        visited.push(bb);
        let block = func.blocks.get(bb)?;
        for &p in &block.params {
            local_defs.insert(p);
        }
        for op in block.all_ops() {
            if let Some(r) = op.result {
                local_defs.insert(r);
            }
        }
        match &block.term {
            RTerm::Goto(t) => {
                if seen.insert(t.block) {
                    queue.push_back(t.block);
                }
            }
            RTerm::Switch { cases, default, .. } => {
                for c in cases {
                    if seen.insert(c.target.block) {
                        queue.push_back(c.target.block);
                    }
                }
                if seen.insert(default.block) {
                    queue.push_back(default.block);
                }
            }
            RTerm::Invoke { normal, unwind, .. } => {
                if !is_trivial_rethrow_target(func, unwind.block) {
                    return None;
                }
                if seen.insert(normal.block) {
                    queue.push_back(normal.block);
                }
            }
            RTerm::Return(None) | RTerm::Unreachable => {}
            RTerm::Return(Some(r)) if table.is_zst(func.values[*r].ty) => {}
            _ => return None,
        }
    }

    // Must be acyclic.
    if subgraph_has_cycle(func, &seen) {
        return None;
    }

    for &bb in &visited {
        let block = &func.blocks[bb];
        for op in block.all_ops() {
            total_ops += 1;
            if total_ops > MAX_FREE_OPS {
                return None;
            }
            // Every operand read in `B_free_norm` must come strictly from `p0_derived` or inside
            // `B_free_norm` itself (never from `*v_ptr` or pointee fields).
            let mut all_uses_safe = true;
            op.kind.for_each_use(|u| {
                if !p0_derived.contains(&u) && !local_defs.contains(&u) {
                    all_uses_safe = false;
                }
            });
            if !all_uses_safe {
                return None;
            }
            match &op.kind {
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::Deref(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::VtableEq { .. }
                | OpKind::Cast { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Call {
                    callee: RCallee::Nop,
                    ..
                } => {}
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if has_custom_allocator {
                        return None;
                    }
                    if !is_allowed_box_dealloc_call(
                        func,
                        interns,
                        callee,
                        args,
                        semantic,
                        p0_aliases,
                        box_ty,
                        forbidden_callee,
                        allow_canonical_box_drop_call,
                    ) {
                        return None;
                    }
                    has_dealloc_call = true;
                }
                OpKind::Intrinsic { name, .. }
                    if interns.str(*name).is_some_and(is_pure_box_layout_intrinsic) => {}
                _ => return None,
            }
        }
    }

    if has_dealloc_call {
        Some(PostDropKind::BoxDealloc)
    } else {
        Some(PostDropKind::Empty)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks Box::drop and dealloc call legality against p0 provenance"
)]
fn is_allowed_box_dealloc_call(
    func: &Func,
    interns: &Interns,
    callee: &RCallee,
    args: &[ValueId],
    semantic: &CallSemantic,
    p0_aliases: &BTreeSet<ValueId>,
    box_ty: TypeId,
    forbidden_callee: &JsName,
    allow_canonical_box_drop_call: bool,
) -> bool {
    if matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::TypedDealloc
                | StandardOperation::TypedDeallocRaw
                | StandardOperation::BoxDrop
        )
    ) {
        return true;
    }
    match callee {
        RCallee::Runtime { member, .. } => interns.str(*member) == Some("dealloc"),
        RCallee::Direct { link_name, .. } => {
            let Some(name) = interns.str(*link_name) else {
                return false;
            };
            if name == forbidden_callee.as_str() {
                return false;
            }
            if is_raw_dealloc_symbol(name) {
                return true;
            }
            // In a canonical `DropGlue(Box<T, Global>)` shim (`_1: *mut Box<T>` or `&mut Box<T>`),
            // the single post-pointee call taking a direct alias/reborrow of `_1` (`&mut (*_1)`) is
            // `<Box<T, Global> as Drop>::drop`.
            if allow_canonical_box_drop_call
                && args.len() == 1
                && p0_aliases.contains(&args[0])
                && func
                    .values
                    .get(args[0])
                    .is_some_and(|d| pointee_of(&interns.types, d.ty) == Some(box_ty))
            {
                return true;
            }
            false
        }
        RCallee::Foreign { symbol, .. } => interns.str(*symbol).is_some_and(is_raw_dealloc_symbol),
        _ => false,
    }
}

fn is_raw_dealloc_symbol(name: &str) -> bool {
    name == "__rust_dealloc"
        || name == "___rust_dealloc"
        || name.ends_with("___rust_dealloc")
        || name.ends_with("__rust_dealloc")
}

fn is_valid_box_unwind_subgraph(
    func: &Func,
    interns: &Interns,
    start: RBlockId,
    p0_aliases: &BTreeSet<ValueId>,
    box_ty: TypeId,
    forbidden_callee: &JsName,
    has_custom_allocator: bool,
) -> bool {
    let mut seen: BTreeSet<RBlockId> = BTreeSet::new();
    let mut queue: VecDeque<RBlockId> = VecDeque::new();
    seen.insert(start);
    queue.push_back(start);

    let mut visited_count = 0usize;
    while let Some(bb) = queue.pop_front() {
        visited_count += 1;
        if visited_count > MAX_FREE_BLOCKS {
            return false;
        }
        let Some(block) = func.blocks.get(bb) else {
            return false;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Drop {
                    glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                    ..
                } => return false,
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } if !matches!(callee, RCallee::Nop)
                    && (has_custom_allocator
                        || !is_allowed_box_dealloc_call(
                            func,
                            interns,
                            callee,
                            args,
                            semantic,
                            p0_aliases,
                            box_ty,
                            forbidden_callee,
                            true,
                        )) =>
                {
                    return false;
                }
                _ => {}
            }
        }
        match &block.term {
            RTerm::Throw(None) | RTerm::Unreachable => {}
            RTerm::Goto(t) => {
                if seen.insert(t.block) {
                    queue.push_back(t.block);
                }
            }
            RTerm::Switch { cases, default, .. } => {
                for c in cases {
                    if seen.insert(c.target.block) {
                        queue.push_back(c.target.block);
                    }
                }
                if seen.insert(default.block) {
                    queue.push_back(default.block);
                }
            }
            RTerm::Invoke { normal, unwind, .. } => {
                if seen.insert(normal.block) {
                    queue.push_back(normal.block);
                }
                if seen.insert(unwind.block) {
                    queue.push_back(unwind.block);
                }
            }
            _ => return false,
        }
    }
    !subgraph_has_cycle(func, &seen)
}

fn subgraph_has_cycle(func: &Func, nodes: &BTreeSet<RBlockId>) -> bool {
    // Iterative 3-color DFS (`0` unvisited, `1` on stack, `2` finished).
    let mut color: BTreeMap<RBlockId, u8> = BTreeMap::new();
    for &root in nodes {
        if color.get(&root).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut stack: Vec<(RBlockId, Vec<RBlockId>)> = Vec::new();
        color.insert(root, 1);
        let succs: Vec<RBlockId> = func.blocks[root]
            .term
            .successors()
            .into_iter()
            .filter(|s| nodes.contains(s))
            .collect();
        stack.push((root, succs));
        while let Some((node, rem)) = stack.last_mut() {
            if let Some(next) = rem.pop() {
                match color.get(&next).copied().unwrap_or(0) {
                    1 => return true,
                    0 => {
                        color.insert(next, 1);
                        let next_succs: Vec<RBlockId> = func.blocks[next]
                            .term
                            .successors()
                            .into_iter()
                            .filter(|s| nodes.contains(s))
                            .collect();
                        stack.push((next, next_succs));
                    }
                    _ => {}
                }
            } else {
                color.insert(*node, 2);
                stack.pop();
            }
        }
    }
    false
}

fn func_calls_box_dealloc(func: &Func, interns: &Interns, box_ty: TypeId) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } = &op.kind
            {
                if matches!(
                    semantic,
                    CallSemantic::Standard(
                        StandardOperation::TypedDealloc
                            | StandardOperation::TypedDeallocRaw
                            | StandardOperation::BoxDrop
                    )
                ) {
                    return true;
                }
                match callee {
                    RCallee::Runtime { member, .. } if interns.str(*member) == Some("dealloc") => {
                        return true;
                    }
                    RCallee::Direct { link_name, .. }
                        if interns.str(*link_name).is_some_and(is_raw_dealloc_symbol)
                            || (args.len() == 1
                                && func.values.get(args[0]).is_some_and(|d| {
                                    pointee_of(&interns.types, d.ty) == Some(box_ty)
                                })) =>
                    {
                        return true;
                    }
                    RCallee::Foreign { symbol, .. }
                        if interns.str(*symbol).is_some_and(is_raw_dealloc_symbol) =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

/// Finds a bounded `1..=MAX_DROP_WRAPPER_HOPS` chain of eligible `DropGlue` functions starting
/// from `start_glue` and reaching `d_box_name` via tail-position `OpKind::Drop` edges.
fn find_tail_drop_chain<S>(
    d_box_name: &JsName,
    start_glue: &JsName,
    d_box_interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    overrides: Option<&BTreeMap<JsName, Arc<Interns>>>,
    allow_cross_universe: bool,
) -> Option<Vec<JsName>> {
    // Iterative BFS over short chains (depth <= MAX_DROP_WRAPPER_HOPS).
    let mut queue: VecDeque<Vec<JsName>> = VecDeque::new();
    queue.push_back(vec![start_glue.clone()]);

    while let Some(path) = queue.pop_front() {
        let cur_name = path.last()?;
        let cur_item = table.get(cur_name)?;
        if !matches!(cur_item.jir.semantic(), Some(BodySemantic::DropGlue { .. })) {
            continue;
        }
        let cur_func = funcs.get(cur_name)?.as_ref().ok()?.as_func();
        let cur_interns = item_interns(cur_name, table, overrides)?;
        if !allow_cross_universe && !std::ptr::eq(d_box_interns, cur_interns) {
            continue;
        }
        if !wrapper_drop_glue_eligible(cur_func, cur_interns) {
            continue;
        }

        let tail_targets = collect_tail_drop_targets(cur_func, cur_interns);
        if tail_targets.contains(d_box_name) {
            return Some(path);
        }
        if path.len() >= MAX_DROP_WRAPPER_HOPS {
            continue;
        }
        for next in tail_targets {
            if next == *d_box_name || path.contains(&next) {
                continue;
            }
            let mut next_path = path.clone();
            next_path.push(next);
            queue.push_back(next_path);
        }
    }

    None
}

fn wrapper_drop_glue_eligible(func: &Func, interns: &Interns) -> bool {
    if func.blocks.is_empty()
        || func.blocks.len() > MAX_WRAPPER_BLOCKS
        || func.params().len() != 1
        || func.sig.abi.caller_location
        || !interns.types.is_zst(func.sig.result)
    {
        return false;
    }
    let p0 = func.params()[0];
    let Some(p0_def) = func.values.get(p0) else {
        return false;
    };
    if p0_def.carrier != Carrier::Baseline || pointee_of(&interns.types, p0_def.ty).is_none() {
        return false;
    }
    let total_ops: usize = func.blocks.iter().map(RBlock::op_count).sum();
    if total_ops > MAX_WRAPPER_OPS {
        return false;
    }
    if Cfg::of(func).has_cycle() {
        return false;
    }
    true
}

/// Returns every `DropGlue::Direct` callee name appearing in true tail-return position in `func`.
fn collect_tail_drop_targets(func: &Func, interns: &Interns) -> BTreeSet<JsName> {
    let mut targets = BTreeSet::new();
    let cfg = Cfg::of(func);
    for (bb, block) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bb) {
            continue;
        }
        for (oi, op) in block.all_ops().enumerate() {
            let OpKind::Drop {
                glue: DropGlue::Direct(direct),
                ..
            } = &op.kind
            else {
                continue;
            };
            let is_invoke = block.is_invoke_op(oi);
            if !is_tail_drop_site(func, &interns.types, bb, oi, is_invoke) {
                continue;
            }
            if let Some(name) = interns.str(direct.link_name) {
                targets.insert(JsName::new(name.to_owned()));
            }
        }
    }
    targets
}

fn is_tail_drop_site(
    func: &Func,
    table: &TypeTable,
    block_id: RBlockId,
    op_idx: usize,
    is_invoke: bool,
) -> bool {
    let (mut cur, mut start_op) = if is_invoke {
        let RTerm::Invoke { normal, unwind, .. } = &func.blocks[block_id].term else {
            return false;
        };
        if !is_trivial_rethrow_target(func, unwind.block) {
            return false;
        }
        (normal.block, 0)
    } else {
        (block_id, op_idx + 1)
    };

    let mut visited = BTreeSet::new();
    for _ in 0..MAX_TAIL_HOPS {
        if start_op == 0 && !visited.insert(cur) {
            return false;
        }
        let Some(block) = func.blocks.get(cur) else {
            return false;
        };
        if !block.plain_ops[start_op..].iter().all(|op| {
            matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } | OpKind::Const(ConstTree::Unit)
            )
        }) {
            return false;
        }
        match &block.term {
            RTerm::Return(None) => return true,
            RTerm::Return(Some(r)) => {
                return func.values.get(*r).is_some_and(|d| table.is_zst(d.ty))
            }
            RTerm::Goto(t) => {
                cur = t.block;
                start_op = 0;
            }
            _ => return false,
        }
    }
    false
}

/// Finds every `OpKind::Drop { glue: Direct(target_name) }` site in `func` whose normal path leads
/// straight through empty `Goto`s to `norm_free_entry` (with no intervening side effects) and whose
/// unwind path (if `Invoke`) leads straight to `unw_free_entry` or a trivial `Throw(None)`.
fn find_drop_sites_reaching_free(
    func: &Func,
    interns: &Interns,
    target_name: &JsName,
    norm_free_entry: RBlockId,
    unw_free_entry: Option<RBlockId>,
) -> Vec<(RBlockId, usize)> {
    let mut sites = Vec::new();
    let cfg = Cfg::of(func);
    for (bb, block) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bb) {
            continue;
        }
        for (oi, op) in block.all_ops().enumerate() {
            let OpKind::Drop {
                glue: DropGlue::Direct(direct),
                ..
            } = &op.kind
            else {
                continue;
            };
            if interns.str(direct.link_name) != Some(target_name.as_str()) {
                continue;
            }
            let is_invoke = block.is_invoke_op(oi);
            let (norm_start, start_op) = if is_invoke {
                let RTerm::Invoke { normal, unwind, .. } = &block.term else {
                    continue;
                };
                let unw_ok = match unw_free_entry {
                    Some(expected_unw) => {
                        reaches_block_trivially(func, unwind.block, expected_unw)
                            || is_trivial_rethrow_target(func, unwind.block)
                    }
                    None => is_trivial_rethrow_target(func, unwind.block),
                };
                if !unw_ok {
                    continue;
                }
                (normal.block, 0)
            } else {
                (bb, oi + 1)
            };
            if reaches_block_trivially_from(func, norm_start, start_op, norm_free_entry) {
                sites.push((bb, oi));
            }
        }
    }
    sites
}

fn reaches_block_trivially(func: &Func, start: RBlockId, goal: RBlockId) -> bool {
    reaches_block_trivially_from(func, start, 0, goal)
}

fn reaches_block_trivially_from(
    func: &Func,
    mut cur: RBlockId,
    mut start_op: usize,
    goal: RBlockId,
) -> bool {
    let mut visited = BTreeSet::new();
    for _ in 0..MAX_TAIL_HOPS {
        if start_op == 0 && cur == goal {
            return true;
        }
        if start_op == 0 && !visited.insert(cur) {
            return false;
        }
        let Some(block) = func.blocks.get(cur) else {
            return false;
        };
        if !block.plain_ops[start_op..].iter().all(|op| {
            matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } | OpKind::Const(ConstTree::Unit)
            )
        }) {
            return false;
        }
        match &block.term {
            RTerm::Goto(t) if t.args.is_empty() => {
                cur = t.block;
                start_op = 0;
            }
            _ => return false,
        }
    }
    false
}

/// Splices a 1-parameter `DropGlue` `callee` over the `OpKind::Drop` at `(block_id, op_idx)`.
///
/// Preserves internal `RTerm::Invoke` unwind handlers inside `callee` (e.g. `<Node as Drop>::drop`
/// unwinding to drop remaining fields) while redirecting unprotected throwing ops and callee
/// `RTerm::Throw(None)` exits to `caller_unwind` when `Some`.
fn splice_drop_site(
    func: &mut Func,
    block_id: RBlockId,
    op_idx: usize,
    mut callee: Func,
    site_origin: OriginId,
    table: &TypeTable,
    caller_unwind: Option<RBlockId>,
) -> Option<()> {
    let callee_param = *callee.params().first()?;
    let callee_param_ty = callee.values.get(callee_param)?.ty;
    let is_invoke_site = func.blocks[block_id].is_invoke_op(op_idx);

    let (drop_root, drop_path) = match &func.blocks[block_id].op(op_idx)?.kind {
        OpKind::Drop { root, path, .. } => (*root, path.clone()),
        _ => return None,
    };

    // Normalize all spliced origins to `site_origin` so `caller`'s `OriginTable` stays intact.
    for def in &mut callee.values {
        def.origin = site_origin;
    }
    for cell in &mut callee.cells {
        cell.origin = site_origin;
    }
    for block in &mut callee.blocks {
        for mut op in block.all_ops_mut() {
            *op.origin_mut() = site_origin;
        }
    }

    let arg_kind = if is_raw_pointer(table, callee_param_ty) {
        OpKind::RawView {
            root: drop_root,
            path: drop_path,
            mutable: true,
        }
    } else {
        OpKind::BorrowView {
            root: drop_root,
            path: drop_path,
            mutable: true,
        }
    };
    let arg_val = func.values.push(ValueDef {
        ty: callee_param_ty,
        carrier: Carrier::Baseline,
        origin: site_origin,
    });

    let value_offset = func.values.len() as u32;
    let cell_offset = func.cells.len() as u32;
    let block_offset = func.blocks.len() as u32;
    let callee_block_count = callee.blocks.len();
    let continuation = RBlockId(block_offset + callee_block_count as u32);

    func.values.reserve(callee.values.len());
    for def in &callee.values {
        func.values.push(*def);
    }
    func.cells.reserve(callee.cells.len());
    for cell in &callee.cells {
        func.cells.push(*cell);
    }

    let map_val = |v: ValueId| ValueId(v.0 + value_offset);
    let map_cell = |c: CellId| CellId(c.0 + cell_offset);
    let map_blk = |b: RBlockId| RBlockId(b.0 + block_offset);
    let remap_cells = cell_offset != 0 && !callee.cells.is_empty();

    func.blocks.reserve(callee_block_count + 1);
    for mut src in callee.blocks.into_iter() {
        for p in &mut src.params {
            *p = map_val(*p);
        }
        for op in &mut src.plain_ops {
            if let Some(res) = &mut op.result {
                *res = map_val(*res);
            }
            op.kind.visit_values_mut(|v| *v = map_val(*v));
            if remap_cells {
                op.kind.visit_cells_mut(|c| *c = map_cell(*c));
            }
        }
        src.term = match src.term {
            RTerm::Return(_) => RTerm::Goto(BlockTarget::bare(continuation)),
            RTerm::Invoke {
                mut op,
                mut normal,
                mut unwind,
            } => {
                if let Some(res) = op.result_mut() {
                    *res = map_val(*res);
                }
                op.visit_values_mut(|v| *v = map_val(*v));
                if remap_cells {
                    op.visit_cells_mut(|c| *c = map_cell(*c));
                }
                normal.block = map_blk(normal.block);
                for a in &mut normal.args {
                    *a = map_val(*a);
                }
                unwind.block = map_blk(unwind.block);
                for a in &mut unwind.args {
                    *a = map_val(*a);
                }
                RTerm::Invoke { op, normal, unwind }
            }
            mut other => {
                other.visit_values_mut(|v| *v = map_val(*v));
                other.targets_mut(|b| *b = map_blk(*b));
                other
            }
        };
        func.blocks.push(src);
    }

    let (cont_ops, cont_term) = if is_invoke_site {
        let old_term = std::mem::replace(&mut func.blocks[block_id].term, RTerm::Unreachable);
        let RTerm::Invoke { normal, .. } = old_term else {
            return None;
        };
        func.blocks[block_id]
            .plain_ops
            .push(Op::value(arg_val, site_origin, arg_kind));
        func.blocks[block_id].term =
            RTerm::Goto(BlockTarget::new(map_blk(RBlockId(0)), vec![arg_val]));
        (Vec::new(), RTerm::Goto(normal))
    } else {
        let rest = func.blocks[block_id].plain_ops.split_off(op_idx + 1);
        func.blocks[block_id].plain_ops.pop();
        func.blocks[block_id]
            .plain_ops
            .push(Op::value(arg_val, site_origin, arg_kind));
        let old_term = std::mem::replace(
            &mut func.blocks[block_id].term,
            RTerm::Goto(BlockTarget::new(map_blk(RBlockId(0)), vec![arg_val])),
        );
        (rest, old_term)
    };

    func.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: cont_ops,
        term: cont_term,
    });

    if let Some(unw_target) = caller_unwind {
        let unw_edge = BlockTarget::bare(unw_target);
        let mut idx = block_offset as usize;
        while idx < func.blocks.len() {
            let cur_id = RBlockId(idx as u32);
            if cur_id == continuation {
                idx += 1;
                continue;
            }
            let throwing_pos = func.blocks[cur_id].plain_ops.iter().position(|op| {
                matches!(
                    op.kind,
                    OpKind::Call { .. }
                        | OpKind::Drop {
                            glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                            ..
                        }
                        | OpKind::Host { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Assert { .. }
                )
            });
            if let Some(pos) = throwing_pos {
                let fresh_next = func.blocks.next_idx();
                let cur_block = &mut func.blocks[cur_id];
                let tail_ops = cur_block.plain_ops.split_off(pos + 1);
                let throwing_op = cur_block.plain_ops.pop()?;
                let invoke_op = InvokeOp::try_from_op(throwing_op).ok()?;
                let tail_term = std::mem::replace(
                    &mut cur_block.term,
                    RTerm::Invoke {
                        op: Box::new(invoke_op),
                        normal: BlockTarget::bare(fresh_next),
                        unwind: unw_edge.clone(),
                    },
                );
                func.blocks.push(RBlock {
                    params: Vec::new(),
                    plain_ops: tail_ops,
                    term: tail_term,
                });
                idx += 1;
                continue;
            }
            // Existing `RTerm::Invoke` inside `callee` preserves its own internal cleanup handler;
            // only callee `Throw(None)` exits redirect to `caller_unwind` so `cur_box` is freed.
            if matches!(func.blocks[cur_id].term, RTerm::Throw(None)) {
                func.blocks[cur_id].term = RTerm::Goto(unw_edge.clone());
            }
            idx += 1;
        }
    }

    Some(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "constructs the shared free-cur-then-loop-with-next-box continuation block"
)]
fn build_free_and_continue_block(
    func: &mut Func,
    loop_header: RBlockId,
    cur_slot: CellId,
    box_ty: TypeId,
    p0_ty: TypeId,
    norm_free_entry: RBlockId,
    post_kind: PostDropKind,
    origin: OriginId,
    table: &TypeTable,
) -> Option<RBlockId> {
    let next_box = func.values.push(ValueDef {
        ty: box_ty,
        carrier: Carrier::Baseline,
        origin,
    });
    let next_ref = func.values.push(ValueDef {
        ty: p0_ty,
        carrier: Carrier::Baseline,
        origin,
    });
    let next_ref_kind = if is_raw_pointer(table, p0_ty) {
        OpKind::RawView {
            root: Root::Cell(cur_slot),
            path: Vec::new(),
            mutable: true,
        }
    } else {
        OpKind::BorrowView {
            root: Root::Cell(cur_slot),
            path: Vec::new(),
            mutable: true,
        }
    };
    let store_and_loop_ops = vec![
        Op::effect(
            origin,
            OpKind::CellStore {
                cell: cur_slot,
                v: next_box,
            },
        ),
        Op::value(next_ref, origin, next_ref_kind),
    ];
    let store_and_loop_term = RTerm::Goto(BlockTarget::new(loop_header, vec![next_ref]));

    if post_kind == PostDropKind::Empty {
        return Some(func.blocks.push(RBlock {
            params: vec![next_box],
            plain_ops: store_and_loop_ops,
            term: store_and_loop_term,
        }));
    }

    // Clone the small acyclic `norm_free_entry` subgraph (which frees `cur_box_ref`) and redirect
    // its `Return` exits to `after_free`, which stores `next_box` into `cur_slot` and loops back.
    let after_free = func.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: store_and_loop_ops,
        term: store_and_loop_term,
    });
    let cloned_entry = clone_free_subgraph_to_target(func, norm_free_entry, after_free)?;
    Some(func.blocks.push(RBlock {
        params: vec![next_box],
        plain_ops: Vec::new(),
        term: RTerm::Goto(BlockTarget::bare(cloned_entry)),
    }))
}

/// Clones the acyclic subgraph rooted at `start` (excluding external unwind blocks, which keep
/// their original block IDs), allocating fresh `ValueId`s for every value defined inside the
/// subgraph and rewriting every `RTerm::Return(_)` to `Goto(continue_target)`.
fn clone_free_subgraph_to_target(
    func: &mut Func,
    start: RBlockId,
    continue_target: RBlockId,
) -> Option<RBlockId> {
    let mut order: Vec<RBlockId> = Vec::new();
    let mut seen: BTreeSet<RBlockId> = BTreeSet::new();
    let mut queue: VecDeque<RBlockId> = VecDeque::new();
    seen.insert(start);
    queue.push_back(start);

    while let Some(bb) = queue.pop_front() {
        if order.len() >= MAX_FREE_BLOCKS {
            return None;
        }
        order.push(bb);
        match &func.blocks[bb].term {
            RTerm::Goto(t) => {
                if seen.insert(t.block) {
                    queue.push_back(t.block);
                }
            }
            RTerm::Switch { cases, default, .. } => {
                for c in cases {
                    if seen.insert(c.target.block) {
                        queue.push_back(c.target.block);
                    }
                }
                if seen.insert(default.block) {
                    queue.push_back(default.block);
                }
            }
            RTerm::Invoke { normal, .. } => {
                // Keep external trivial `unwind` target shared; only clone normal flow.
                if seen.insert(normal.block) {
                    queue.push_back(normal.block);
                }
            }
            RTerm::Return(_) | RTerm::Unreachable => {}
            RTerm::Throw(_) => return None,
        }
    }

    let mut val_map: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for &bb in &order {
        let params = func.blocks[bb].params.clone();
        for p in params {
            let def = func.values[p];
            val_map.insert(p, func.values.push(def));
        }
        let op_results: Vec<ValueId> = func.blocks[bb]
            .all_ops()
            .filter_map(|op| op.result)
            .collect();
        for r in op_results {
            let def = func.values[r];
            val_map.insert(r, func.values.push(def));
        }
    }

    let base_idx = func.blocks.len() as u32;
    let mut blk_map: BTreeMap<RBlockId, RBlockId> = BTreeMap::new();
    for (i, &bb) in order.iter().enumerate() {
        blk_map.insert(bb, RBlockId(base_idx + i as u32));
    }

    let mut cloned_blocks: Vec<RBlock> = Vec::with_capacity(order.len());
    for &bb in &order {
        let mut blk = func.blocks[bb].clone();
        for p in &mut blk.params {
            if let Some(&mapped) = val_map.get(p) {
                *p = mapped;
            }
        }
        for mut op in blk.all_ops_mut() {
            if let Some(r) = op.result_mut() {
                if let Some(&mapped) = val_map.get(r) {
                    *r = mapped;
                }
            }
            op.visit_values_mut(|v| {
                if let Some(&mapped) = val_map.get(v) {
                    *v = mapped;
                }
            });
        }
        blk.term.visit_values_mut(|v| {
            if let Some(&mapped) = val_map.get(v) {
                *v = mapped;
            }
        });
        blk.term = match blk.term {
            RTerm::Return(_) => RTerm::Goto(BlockTarget::bare(continue_target)),
            mut other => {
                other.targets_mut(|t| {
                    if let Some(&mapped) = blk_map.get(t) {
                        *t = mapped;
                    }
                });
                other
            }
        };
        cloned_blocks.push(blk);
    }

    for blk in cloned_blocks {
        func.blocks.push(blk);
    }
    blk_map.get(&start).copied()
}

fn rewrite_tail_box_drop_to_loop(
    func: &mut Func,
    site_bb: RBlockId,
    site_oi: usize,
    b_free_continue: RBlockId,
    box_ty: TypeId,
    p0_ty: TypeId,
    table: &TypeTable,
) -> Option<()> {
    let is_invoke = func.blocks[site_bb].is_invoke_op(site_oi);
    let site_op = func.blocks[site_bb].op(site_oi)?;
    let origin = site_op.origin;

    enum SiteInput {
        DropPlace(Root, Vec<Proj>),
        DirectRef(ValueId),
    }

    let input = match &site_op.kind {
        OpKind::Drop { root, path, .. } => {
            // The recursive child `Box<T>` must live inside the heap node (dereferenced path),
            // never directly in a local stack cell.
            if matches!(root, Root::Cell(_)) && !matches!(path.first(), Some(Proj::Deref)) {
                return None;
            }
            SiteInput::DropPlace(*root, path.clone())
        }
        OpKind::Call { args, .. } if args.len() == 1 => SiteInput::DirectRef(args[0]),
        _ => return None,
    };

    if !is_invoke {
        func.blocks[site_bb].plain_ops.truncate(site_oi);
    }

    let child_ref = match input {
        SiteInput::DropPlace(root, path) => {
            let ref_kind = if is_raw_pointer(table, p0_ty) {
                OpKind::RawView {
                    root,
                    path,
                    mutable: true,
                }
            } else {
                OpKind::BorrowView {
                    root,
                    path,
                    mutable: true,
                }
            };
            let v = func.values.push(ValueDef {
                ty: p0_ty,
                carrier: Carrier::Baseline,
                origin,
            });
            func.blocks[site_bb]
                .plain_ops
                .push(Op::value(v, origin, ref_kind));
            v
        }
        SiteInput::DirectRef(v) => v,
    };

    let next_box = func.values.push(ValueDef {
        ty: box_ty,
        carrier: Carrier::Baseline,
        origin,
    });
    func.blocks[site_bb]
        .plain_ops
        .push(Op::value(next_box, origin, OpKind::Deref(child_ref)));
    func.blocks[site_bb].term = RTerm::Goto(BlockTarget::new(b_free_continue, vec![next_box]));
    Some(())
}

fn collect_direct_callees(func: &Func, interns: &Interns, out: &mut BTreeSet<JsName>) {
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => {
                    if let Some(s) = interns.str(*link_name) {
                        out.insert(JsName::new(s.to_owned()));
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(direct),
                    ..
                } => {
                    if let Some(s) = interns.str(direct.link_name) {
                        out.insert(JsName::new(s.to_owned()));
                    }
                }
                _ => {}
            }
        }
    }
}

/// Remaps a small wrapper `Func` from `src` into `dst` when a recursive drop-glue cycle crosses
/// CGU/object `Interns` boundaries. Fails closed (`None`) on any incompatible enum specialization
/// or exotic construct.
fn remap_drop_wrapper_into_interns(func: &Func, src: &Interns, dst: &mut Interns) -> Option<Func> {
    let mut out = func.clone();
    let mut needed_types: Vec<TypeId> = Vec::new();
    for def in &out.values {
        needed_types.push(def.ty);
    }
    for cell in &out.cells {
        needed_types.push(cell.ty);
    }
    needed_types.push(out.sig.result);
    needed_types.extend(out.sig.arguments.iter().copied());

    let map_str = |id: StrId, dst: &mut Interns| -> Option<StrId> {
        let s = src.str(id)?;
        Some(dst.intern_str(s))
    };

    for block in &mut out.blocks {
        for mut op in block.all_ops_mut() {
            match op.as_throwing_mut() {
                Some(mires_jir_ssa::repr::ThrowingOpMut::Call {
                    callee,
                    track_caller,
                    ..
                }) => {
                    match callee {
                        RCallee::Direct { link_name, .. } => {
                            *link_name = map_str(*link_name, dst)?;
                        }
                        RCallee::Foreign { symbol, .. } => {
                            *symbol = map_str(*symbol, dst)?;
                        }
                        RCallee::Runtime { member, .. } => {
                            *member = map_str(*member, dst)?;
                        }
                        RCallee::Indirect { signature, .. } => {
                            needed_types.push(*signature);
                        }
                        RCallee::Virtual { receiver, .. } => {
                            needed_types.push(*receiver);
                        }
                        RCallee::Nop => {}
                    }
                    remap_caller_location(track_caller, src, dst)?;
                }
                Some(mires_jir_ssa::repr::ThrowingOpMut::Drop { path, glue, .. }) => {
                    for step in path.iter() {
                        if let Proj::Field { ty, .. } = step {
                            needed_types.push(*ty);
                        }
                    }
                    if let DropGlue::Direct(direct) = glue {
                        direct.link_name = map_str(direct.link_name, dst)?;
                    }
                }
                Some(mires_jir_ssa::repr::ThrowingOpMut::Intrinsic {
                    name,
                    types,
                    fallback,
                    track_caller,
                    ..
                }) => {
                    *name = map_str(*name, dst)?;
                    needed_types.extend(types.iter().copied());
                    if let Some(fb) = fallback {
                        fb.link_name = map_str(fb.link_name, dst)?;
                    }
                    remap_caller_location(track_caller, src, dst)?;
                }
                Some(mires_jir_ssa::repr::ThrowingOpMut::Assert { track_caller, .. }) => {
                    remap_caller_location(track_caller, src, dst)?;
                }
                Some(mires_jir_ssa::repr::ThrowingOpMut::Host { .. }) => return None,
                None => {
                    let plain = op.into_plain()?;
                    match &mut plain.kind {
                        OpKind::Const(tree) => {
                            remap_const_tree(tree, src, dst, &mut needed_types)?;
                        }
                        OpKind::VtableEq { vtable, .. } => {
                            *vtable = dst.intern_str(src.str(*vtable)?);
                        }
                        OpKind::Aggregate { ty, .. }
                        | OpKind::Binary { ty, .. }
                        | OpKind::Unary { ty, .. } => {
                            needed_types.push(*ty);
                        }
                        OpKind::Cast { from, to, .. } => {
                            needed_types.push(*from);
                            needed_types.push(*to);
                        }
                        OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                            for step in path.iter() {
                                if let Proj::Field { ty, .. } = step {
                                    needed_types.push(*ty);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if let RTerm::Switch { scrut_ty, .. } = &block.term {
            needed_types.push(*scrut_ty);
        }
    }

    // Copy any missing `TypeDescriptor`s transitively from `src` into `dst`.
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = needed_types;
    while let Some(tid) = stack.pop() {
        if !visited.insert(tid) {
            continue;
        }
        if dst.types.get(tid).is_some() {
            if dst.types.specialized_enum_repr(tid) != src.types.specialized_enum_repr(tid) {
                return None;
            }
            continue;
        }
        let desc = src.types.get(tid)?.clone();
        let remapped = remap_type_descriptor(desc, src, dst, &mut stack)?;
        dst.types.insert(remapped);
        if let Some(src_spec) = src.types.specialized_enum_repr(tid) {
            dst.types.set_specialized_enum_repr(tid, src_spec);
        }
    }

    Some(out)
}

fn remap_caller_location(loc: &mut CallerLocation, src: &Interns, dst: &mut Interns) -> Option<()> {
    if let CallerLocation::Site(sf_id) = loc {
        let fact = src.source_fact(*sf_id)?;
        let file = dst.intern_str(src.str(fact.file)?);
        *sf_id = dst.intern_source_fact(SourceFact {
            file,
            line: fact.line,
            col: fact.col,
        });
    }
    Some(())
}

fn remap_const_tree(
    tree: &mut ConstTree,
    src: &Interns,
    dst: &mut Interns,
    needed_types: &mut Vec<TypeId>,
) -> Option<()> {
    // Iterative stack over `&mut ConstTree` to avoid deep recursion.
    let mut stack: Vec<&mut ConstTree> = vec![tree];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. } => {}
            ConstTree::Str(id) => {
                *id = dst.intern_str(src.str(*id)?);
            }
            ConstTree::Aggregate(items) | ConstTree::Slice(items) => {
                for item in items.iter_mut() {
                    stack.push(item);
                }
            }
            ConstTree::Variant { fields, .. } => {
                for field in fields.iter_mut() {
                    stack.push(field);
                }
            }
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Global { target, .. } => match target {
                GlobalReference::Function(direct) => {
                    direct.link_name = dst.intern_str(src.str(direct.link_name)?);
                }
                GlobalReference::Static(stat) => {
                    stat.link_name = dst.intern_str(src.str(stat.link_name)?);
                }
                GlobalReference::Type(tid) => {
                    needed_types.push(*tid);
                }
            },
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => {
                needed_types.push(*concrete);
                *vtable = dst.intern_str(src.str(*vtable)?);
                stack.push(data);
            }
            ConstTree::StaticField { target, path } => {
                target.link_name = dst.intern_str(src.str(target.link_name)?);
                for step in std::iter::once(&mut path.first).chain(path.rest.iter_mut()) {
                    if let mires_object::jir::semantic::StaticStep::Field(id) = step {
                        *id = dst.intern_str(src.str(*id)?);
                    }
                }
            }
            ConstTree::StaticSlice { target, path, .. } => {
                target.link_name = dst.intern_str(src.str(target.link_name)?);
                for step in path.iter_mut() {
                    if let mires_object::jir::semantic::StaticStep::Field(id) = step {
                        *id = dst.intern_str(src.str(*id)?);
                    }
                }
            }
            ConstTree::ConstSlot { elements, .. } => {
                for item in elements.iter_mut() {
                    stack.push(item);
                }
            }
        }
    }
    Some(())
}

fn remap_field_key(key: &mut FieldKey, src: &Interns, dst: &mut Interns) -> Option<()> {
    if let FieldKey::Name(id) = key {
        *id = dst.intern_str(src.str(*id)?);
    }
    Some(())
}

fn remap_sig(
    sig_id: SigId,
    src: &Interns,
    dst: &mut Interns,
    needed: &mut Vec<TypeId>,
) -> Option<SigId> {
    let sig: &SigDescriptor = src.sigs.get(sig_id)?;
    needed.extend(sig.inputs.iter().copied());
    needed.push(sig.output);
    let cloned = sig.clone();
    Some(dst.sigs.intern(cloned))
}

fn remap_type_descriptor(
    mut desc: TypeDescriptor,
    src: &Interns,
    dst: &mut Interns,
    needed: &mut Vec<TypeId>,
) -> Option<TypeDescriptor> {
    if let Some(name) = &mut desc.name {
        *name = dst.intern_str(src.str(*name)?);
    }
    needed.push(desc.js.peeled);
    if let Some(tr) = &desc.js.transparent {
        needed.push(tr.ty);
    }
    if let Some(tail) = &desc.js.unsized_tail {
        needed.push(tail.ty);
    }
    for f in &mut desc.js.fields {
        needed.push(f.ty);
        remap_field_key(&mut f.key, src, dst)?;
    }
    match &mut desc.kind {
        TypeKind::Never
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Str
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Opaque
        | TypeKind::Foreign(_) => {}
        TypeKind::Reference { pointee, .. }
        | TypeKind::RawPointer { pointee, .. }
        | TypeKind::Slice(pointee)
        | TypeKind::Array {
            element: pointee, ..
        }
        | TypeKind::Pattern(pointee) => {
            needed.push(*pointee);
        }
        TypeKind::Tuple(elems) => {
            needed.extend(elems.iter().copied());
        }
        TypeKind::FnPtr { sig } => {
            *sig = remap_sig(*sig, src, dst, needed)?;
        }
        TypeKind::FnDef { sig, instance, .. } => {
            *sig = remap_sig(*sig, src, dst, needed)?;
            if let Some(inst) = instance {
                inst.link_name = dst.intern_str(src.str(inst.link_name)?);
            }
        }
        TypeKind::Closure {
            upvars,
            fn_pointer_shim,
            ..
        } => {
            needed.extend(upvars.iter().copied());
            if let Some(shim) = fn_pointer_shim {
                shim.link_name = dst.intern_str(src.str(shim.link_name)?);
            }
        }
        TypeKind::Dynamic { .. } => {}
        TypeKind::Adt { args, kind, .. } => {
            needed.extend(args.iter().copied());
            match kind {
                AdtKind::Struct { name, fields } | AdtKind::Union { name, fields } => {
                    *name = dst.intern_str(src.str(*name)?);
                    for f in fields {
                        needed.push(f.ty);
                        remap_field_key(&mut f.key, src, dst)?;
                    }
                }
                AdtKind::Enum {
                    variants, tag_key, ..
                } => {
                    if let Some(tk) = tag_key {
                        *tk = dst.intern_str(src.str(*tk)?);
                    }
                    for v in variants {
                        v.name = dst.intern_str(src.str(v.name)?);
                        for f in &mut v.fields {
                            needed.push(f.ty);
                            remap_field_key(&mut f.key, src, dst)?;
                        }
                    }
                }
                AdtKind::Opaque => {}
            }
        }
        // Fail closed on coroutines / exotic type kinds.
        TypeKind::Coroutine(_) | TypeKind::CoroutineClosure { .. } => return None,
    }
    Some(desc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    use crate::item::{ItemMap, LinkJir, Linkage};
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{FuncBuilder, PreAbi, SwitchCase, ThrowingOpKind};
    use crate::jir::semantic::{
        AbiSignature, BinaryOp, Body, DefinitionId, DirectItemRef, DropGlueLoop, FnBody,
        InlineHint, ItemId, Signature,
    };
    use crate::jir::summary::ItemSummary;
    use crate::jir::types::{
        AdtMeta, DropKind, EnumTagLayout, FieldDescriptor, IntFacts, IntWidth, JsFacts,
        LayoutFacts, PointerForm, VariantDescriptor, WireEnumRepr,
    };
    use mires_jsast::jsast;

    const O: OriginId = OriginId(0);
    const UNIT: TypeId = TypeId(1);
    const U32: TypeId = TypeId(2);
    const BOOL: TypeId = TypeId(3);
    const REF_U32: TypeId = TypeId(4);
    const I32: TypeId = TypeId(5);
    const NODE: TypeId = TypeId(10);
    const PTR_NODE: TypeId = TypeId(11);
    const REF_MUT_NODE: TypeId = TypeId(12);
    const BOX_NODE: TypeId = TypeId(13);
    const REF_MUT_BOX_NODE: TypeId = TypeId(14);
    const OPT_BOX_NODE: TypeId = TypeId(15);
    const REF_MUT_OPT_BOX_NODE: TypeId = TypeId(16);
    const LIST: TypeId = TypeId(20);
    const PTR_LIST: TypeId = TypeId(21);
    const REF_MUT_LIST: TypeId = TypeId(22);
    const BOX_LIST: TypeId = TypeId(23);
    const REF_MUT_BOX_LIST: TypeId = TypeId(24);
    const BAD_NODE: TypeId = TypeId(30);
    const PTR_BAD_NODE: TypeId = TypeId(31);
    const REF_MUT_BAD_NODE: TypeId = TypeId(32);
    const BOX_BAD_NODE: TypeId = TypeId(33);
    const REF_MUT_BOX_BAD_NODE: TypeId = TypeId(34);
    const REF_MUT_I32: TypeId = TypeId(35);
    const PTR_BOX_NODE: TypeId = TypeId(36);

    fn item_id(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    fn sig(args: Vec<TypeId>, result: TypeId, caller_location: bool) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                spread: None,
                caller_location,
                inline: InlineHint::None,
            },
            arguments: args,
            result,
        }
    }

    fn sized_layout(size: u64, align: u64, drop: DropKind) -> LayoutFacts {
        let mut layout = LayoutFacts::sized(size, NonZeroU64::new(align).expect("non-zero align"));
        layout.drop = drop;
        layout
    }

    fn base_interns() -> Interns {
        let mut interns = Interns::new();
        let layout_zst = LayoutFacts::zst();
        interns.types.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: layout_zst,
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: UNIT,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let layout_4 = sized_layout(4, 4, DropKind::None);
        interns.types.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: layout_4,
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: U32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.types.insert(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: layout_4,
            js: JsFacts {
                int: Some(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: I32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let layout_1 = sized_layout(1, 1, DropKind::None);
        interns.types.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: layout_1,
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: BOOL,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.types.insert(TypeDescriptor {
            id: REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: layout_4,
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: REF_U32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: Some(PointerForm::Slot),
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.types.insert(TypeDescriptor {
            id: REF_MUT_I32,
            name: None,
            kind: TypeKind::Reference {
                pointee: I32,
                mutable: true,
            },
            layout: layout_4,
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: REF_MUT_I32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: Some(PointerForm::Slot),
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns
    }

    fn insert_ref_or_ptr(
        interns: &mut Interns,
        id: TypeId,
        pointee: TypeId,
        raw: bool,
        form: PointerForm,
    ) {
        let layout = sized_layout(4, 4, DropKind::None);
        let kind = if raw {
            TypeKind::RawPointer {
                pointee,
                mutable: true,
            }
        } else {
            TypeKind::Reference {
                pointee,
                mutable: true,
            }
        };
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind,
            layout,
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: Some(form),
                byte_element: false,
                fields: Vec::new(),
            },
        });
    }

    fn insert_global_box(
        interns: &mut Interns,
        box_id: TypeId,
        pointee: TypeId,
        ptr_pointee: TypeId,
        def_hash: u64,
    ) {
        let box_name = interns.intern_str("Box");
        let layout = sized_layout(4, 4, DropKind::Own);
        let meta = AdtMeta {
            candidate: RepresentationCandidate::Box,
            abi: NominalAbi::Rust,
            allocator: AllocatorIdentity::Global,
            boundary: PinnedBoundary::None,
            ..AdtMeta::default()
        };
        interns.types.insert(TypeDescriptor {
            id: box_id,
            name: Some(box_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: def_hash,
                },
                args: vec![pointee],
                kind: AdtKind::Struct {
                    name: box_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: ptr_pointee,
                        offset: 0,
                    }],
                },
                meta,
            },
            layout,
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: Some(mires_object::jir::types::TransparentField {
                    field: 0,
                    ty: ptr_pointee,
                }),
                peeled: ptr_pointee,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: Some(PointerForm::Thin),
                byte_element: false,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: ptr_pointee,
                    offset: 0,
                }],
            },
        });
    }

    #[expect(
        clippy::too_many_lines,
        reason = "test fixture registers Node/Option/Box/List/BadNode descriptors together"
    )]
    fn node_and_list_interns() -> Interns {
        let mut interns = base_interns();
        let node_name = interns.intern_str("Node");
        let val_k = interns.intern_str("val");
        let next_k = interns.intern_str("next");
        let opt_name = interns.intern_str("Option");
        let none_v = interns.intern_str("None");
        let some_v = interns.intern_str("Some");
        let f0_k = interns.intern_str("_0");
        let f1_k = interns.intern_str("_1");
        let list_name = interns.intern_str("List");
        let nil_v = interns.intern_str("Nil");
        let cons_v = interns.intern_str("Cons");
        let bad_name = interns.intern_str("BadNode");
        let after_k = interns.intern_str("after");

        let node_layout = sized_layout(8, 4, DropKind::Own);
        interns.types.insert(TypeDescriptor {
            id: NODE,
            name: Some(node_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: node_name,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(val_k),
                            ty: I32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(next_k),
                            ty: OPT_BOX_NODE,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            layout: node_layout,
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: NODE,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Name(val_k),
                        ty: I32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(next_k),
                        ty: OPT_BOX_NODE,
                        offset: 4,
                    },
                ],
            },
        });
        insert_ref_or_ptr(&mut interns, PTR_NODE, NODE, true, PointerForm::Thin);
        insert_ref_or_ptr(&mut interns, REF_MUT_NODE, NODE, false, PointerForm::Thin);
        insert_global_box(&mut interns, BOX_NODE, NODE, PTR_NODE, 200);
        insert_ref_or_ptr(
            &mut interns,
            REF_MUT_BOX_NODE,
            BOX_NODE,
            false,
            PointerForm::Slot,
        );

        let opt_layout = sized_layout(4, 4, DropKind::Structural);
        interns.types.insert(TypeDescriptor {
            id: OPT_BOX_NODE,
            name: Some(opt_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 201,
                },
                args: vec![BOX_NODE],
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: none_v,
                            logical_discr: 0,
                            fields: Vec::new(),
                        },
                        VariantDescriptor {
                            name: some_v,
                            logical_discr: 1,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_k),
                                ty: BOX_NODE,
                                offset: 0,
                            }],
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: opt_layout,
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: OPT_BOX_NODE,
                unsized_tail: None,
                enum_repr: Some(WireEnumRepr::Tag { fieldless: false }),
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        insert_ref_or_ptr(
            &mut interns,
            REF_MUT_OPT_BOX_NODE,
            OPT_BOX_NODE,
            false,
            PointerForm::Thin,
        );

        // `enum List { Nil, Cons(i32, Box<List>) }`
        let list_layout = sized_layout(8, 4, DropKind::Structural);
        interns.types.insert(TypeDescriptor {
            id: LIST,
            name: Some(list_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: nil_v,
                            logical_discr: 0,
                            fields: Vec::new(),
                        },
                        VariantDescriptor {
                            name: cons_v,
                            logical_discr: 1,
                            fields: vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(f0_k),
                                    ty: I32,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(f1_k),
                                    ty: BOX_LIST,
                                    offset: 4,
                                },
                            ],
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: list_layout,
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: LIST,
                unsized_tail: None,
                enum_repr: Some(WireEnumRepr::Tag { fieldless: false }),
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        insert_ref_or_ptr(&mut interns, PTR_LIST, LIST, true, PointerForm::Thin);
        insert_ref_or_ptr(&mut interns, REF_MUT_LIST, LIST, false, PointerForm::Thin);
        insert_global_box(&mut interns, BOX_LIST, LIST, PTR_LIST, 202);
        insert_ref_or_ptr(
            &mut interns,
            REF_MUT_BOX_LIST,
            BOX_LIST,
            false,
            PointerForm::Slot,
        );

        // `struct BadNode { next: Box<BadNode>, after: i32 }` (where `after` drops after `next`)
        let bad_layout = sized_layout(8, 4, DropKind::Structural);
        interns.types.insert(TypeDescriptor {
            id: BAD_NODE,
            name: Some(bad_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 102,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: bad_name,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(next_k),
                            ty: BOX_BAD_NODE,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(after_k),
                            ty: I32,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            layout: bad_layout,
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: BAD_NODE,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Name(next_k),
                        ty: BOX_BAD_NODE,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(after_k),
                        ty: I32,
                        offset: 4,
                    },
                ],
            },
        });
        insert_ref_or_ptr(
            &mut interns,
            PTR_BAD_NODE,
            BAD_NODE,
            true,
            PointerForm::Thin,
        );
        insert_ref_or_ptr(
            &mut interns,
            REF_MUT_BAD_NODE,
            BAD_NODE,
            false,
            PointerForm::Thin,
        );
        insert_global_box(&mut interns, BOX_BAD_NODE, BAD_NODE, PTR_BAD_NODE, 203);
        insert_ref_or_ptr(
            &mut interns,
            REF_MUT_BOX_BAD_NODE,
            BOX_BAD_NODE,
            false,
            PointerForm::Slot,
        );

        interns
    }

    fn make_link_item(
        name: &str,
        func: &Func,
        semantic: BodySemantic,
        interns: Arc<Interns>,
        allocator_provider: AllocatorProvider,
    ) -> LinkItem {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic,
            signature: func.sig.clone(),
        });
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(func.item));
        LinkItem {
            name: js_name,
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
            allocator_provider,
            jir: LinkJir::Decoded {
                summary: Box::new(summary),
                body: Box::new(body),
                origins: None,
                object: None,
                linked_interns: Some(interns),
            },
        }
    }

    fn build_depth_func(
        interns: &mut Interns,
        name: &str,
        use_invoke: bool,
        via_trampoline: bool,
    ) -> Func {
        let sym = interns.intern_str(name);
        let id = item_id(1);
        let mut b = FuncBuilder::new(id, sig(vec![U32, U32], U32, false));
        let entry = FuncBuilder::ENTRY;
        let bb_base = b.block();
        let bb_rec = b.block();
        let bb_ret = b.block();
        let n = b.param(U32, O);
        let acc = b.param(U32, O);

        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            O,
        );
        let is_zero = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: n,
                r: zero,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: is_zero,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, bb_base)],
                default: BlockTarget::bare(bb_rec),
            },
        );

        let ret_p = b.block_param(bb_ret, U32, O);
        b.terminate(bb_ret, RTerm::Return(Some(ret_p)));
        b.terminate(bb_base, RTerm::Goto(BlockTarget::new(bb_ret, vec![acc])));

        let one = b.op(
            bb_rec,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            O,
        );
        let n1 = b.op(
            bb_rec,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: n,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let acc1 = b.op(
            bb_rec,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let call_kind = ThrowingOpKind::Call {
            callee: RCallee::Direct {
                item: id,
                link_name: sym,
            },
            args: vec![n1, acc1],
            track_caller: CallerLocation::NotTracked,
            semantic: CallSemantic::Ordinary,
        };
        if use_invoke {
            let bb_norm = b.block();
            let bb_unw = b.block();
            let res = b.invoke_op(
                bb_rec,
                call_kind,
                U32,
                O,
                BlockTarget::bare(bb_norm),
                BlockTarget::bare(bb_unw),
            );
            b.terminate(bb_unw, RTerm::Throw(None));
            if via_trampoline {
                b.terminate(bb_norm, RTerm::Goto(BlockTarget::new(bb_ret, vec![res])));
            } else {
                b.terminate(bb_norm, RTerm::Return(Some(res)));
            }
        } else {
            let res = b.op(bb_rec, call_kind.into(), U32, O);
            if via_trampoline {
                b.terminate(bb_rec, RTerm::Goto(BlockTarget::new(bb_ret, vec![res])));
            } else {
                b.terminate(bb_rec, RTerm::Return(Some(res)));
            }
        }
        b.finish()
    }

    fn lower_to_js(name: &str, func: &VerifiedFunc<PreAbi>, interns: &Interns) -> String {
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(func.item));
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let items = crate::lower::js::host::ItemIndex::new();
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let opts = crate::opts::Opts::for_profile(crate::opts::Profile::Dev);
        let input = crate::lower::LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            items: &items,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            phase: crate::lower::LoweringPhase::BuildOnly,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            heap: None,
            nested_clone: crate::lower::NestedClone::default(),
            str_repr: crate::lower::StrWireRepr::default(),
            track_panic_unwind: false,
        };
        let lowered = crate::lower::lower_func(&input, func)
            .unwrap_or_else(|d| panic!("lower_func declined `{name}`: {d:?}"));
        let cfg = crate::lower::js::verify_ast::VerifyConfig::default();
        if let Err(errs) = crate::lower::js::verify_ast::verify_decl(&lowered.decl, &cfg) {
            panic!(
                "verify_ast failed for `{name}`:\n{}\nJS:\n{}",
                crate::lower::js::verify_ast::format_errors(&errs),
                jsast::stmt_to_string(&lowered.decl),
            );
        }
        jsast::stmt_to_string(&lowered.decl)
    }

    #[test]
    fn self_tco_eliminates_plain_invoke_and_trampoline_tail_calls_and_runs_50k_in_node() {
        for (use_invoke, via_trampoline) in [(false, false), (false, true), (true, true)] {
            let mut interns = base_interns();
            let func = build_depth_func(&mut interns, "depth", use_invoke, via_trampoline);
            let verified: VerifiedFunc<PreAbi> = func
                .into_verified_with_interns(&interns)
                .expect("input func verifies");
            let name = JsName::new("depth".to_owned());
            let (out, stats) = eliminate_self_tail_calls_verified(&name, &verified, &interns)
                .expect("tail call must be eliminated");
            assert_eq!(stats.sites_eliminated, 1);
            assert_eq!(count_direct_self_calls(&name, out.as_func(), &interns), 0);
            assert!(Cfg::of(out.as_func()).has_cycle());

            let js = lower_to_js("depth", &out, &interns);
            let body_js = &js[js.find('{').expect("fn body")..];
            assert!(
                !body_js.contains("depth("),
                "expected loopified JS with zero self-calls, got:\n{js}"
            );
            let script = format!("{js}\nconsole.log(depth(50000, 0));");
            let output = std::process::Command::new("node")
                .args(["-e", &script])
                .output()
                .expect("node execution");
            assert!(
                output.status.success(),
                "node failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "50000");
        }
    }

    #[test]
    fn self_tco_handles_multi_site_and_unit_returning_functions() {
        let mut interns = base_interns();
        let sym = interns.intern_str("multi_unit");
        let id = item_id(2);
        let mut b = FuncBuilder::new(id, sig(vec![U32], UNIT, false));
        let entry = FuncBuilder::ENTRY;
        let b_done = b.block();
        let b_even = b.block();
        let b_odd = b.block();
        let n = b.param(U32, O);

        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            O,
        );
        let mask = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: n,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: n,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b_done)],
                default: BlockTarget::bare(b_even),
            },
        );
        b.terminate(b_done, RTerm::Return(None));

        let b_even_call = b.block();
        b.terminate(
            b_even,
            RTerm::Switch {
                scrut: mask,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b_even_call)],
                default: BlockTarget::bare(b_odd),
            },
        );
        let n_e = b.op(
            b_even_call,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: n,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.effect(
            b_even_call,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id,
                    link_name: sym,
                },
                args: vec![n_e],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(b_even_call, RTerm::Return(None));

        let n_o = b.op(
            b_odd,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: n,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.effect(
            b_odd,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id,
                    link_name: sym,
                },
                args: vec![n_o],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(b_odd, RTerm::Return(None));

        let verified: VerifiedFunc<PreAbi> = b
            .finish()
            .into_verified_with_interns(&interns)
            .expect("verifies");
        let name = JsName::new("multi_unit".to_owned());
        let (out, stats) =
            eliminate_self_tail_calls_verified(&name, &verified, &interns).expect("eliminates");
        assert_eq!(stats.sites_eliminated, 2);
        assert_eq!(count_direct_self_calls(&name, out.as_func(), &interns), 0);
    }

    #[test]
    fn self_tco_rejects_non_tail_arithmetic_drop_after_call_cleanup_unwind_and_escaping_local() {
        // 1. Non-tail arithmetic: `1 + f(n - 1)`
        {
            let mut interns = base_interns();
            let sym = interns.intern_str("non_tail");
            let id = item_id(3);
            let mut b = FuncBuilder::new(id, sig(vec![U32], U32, false));
            let entry = FuncBuilder::ENTRY;
            let n = b.param(U32, O);
            let one = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            let n1 = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: n,
                    r: one,
                    ty: U32,
                },
                U32,
                O,
            );
            let r = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id,
                        link_name: sym,
                    },
                    args: vec![n1],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            let plus_one = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r,
                    r: one,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(plus_one)));
            let verified: VerifiedFunc<PreAbi> =
                b.finish().into_verified_with_interns(&interns).unwrap();
            assert!(eliminate_self_tail_calls_verified(
                &JsName::new("non_tail".to_owned()),
                &verified,
                &interns
            )
            .is_none());
        }

        // 2. Real drop after self-call (`DropGlue::Direct`)
        {
            let mut interns = base_interns();
            let sym = interns.intern_str("drop_after");
            let drop_sym = interns.intern_str("drop_u32");
            let id = item_id(4);
            let mut b = FuncBuilder::new(id, sig(vec![U32], U32, false));
            let entry = FuncBuilder::ENTRY;
            let n = b.param(U32, O);
            let c = b.cell(U32, true, O);
            b.effect(entry, OpKind::CellAlloc(c), O);
            b.effect(entry, OpKind::CellStore { cell: c, v: n }, O);
            let r = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id,
                        link_name: sym,
                    },
                    args: vec![n],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.effect(
                entry,
                OpKind::Drop {
                    root: Root::Cell(c),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: item_id(99),
                        link_name: drop_sym,
                    }),
                },
                O,
            );
            b.terminate(entry, RTerm::Return(Some(r)));
            let verified: VerifiedFunc<PreAbi> =
                b.finish().into_verified_with_interns(&interns).unwrap();
            assert!(eliminate_self_tail_calls_verified(
                &JsName::new("drop_after".to_owned()),
                &verified,
                &interns
            )
            .is_none());
        }

        // 3. `Invoke` with live unwind cleanup drop
        {
            let mut interns = base_interns();
            let sym = interns.intern_str("unw_cleanup");
            let drop_sym = interns.intern_str("drop_guard");
            let id = item_id(5);
            let mut b = FuncBuilder::new(id, sig(vec![U32], U32, false));
            let entry = FuncBuilder::ENTRY;
            let bb_norm = b.block();
            let bb_unw = b.block();
            let n = b.param(U32, O);
            let c = b.cell(U32, true, O);
            b.effect(entry, OpKind::CellAlloc(c), O);
            b.effect(entry, OpKind::CellStore { cell: c, v: n }, O);
            let res = b.invoke_op(
                entry,
                ThrowingOpKind::Call {
                    callee: RCallee::Direct {
                        item: id,
                        link_name: sym,
                    },
                    args: vec![n],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
                BlockTarget::bare(bb_norm),
                BlockTarget::bare(bb_unw),
            );
            b.terminate(bb_norm, RTerm::Return(Some(res)));
            b.effect(
                bb_unw,
                OpKind::Drop {
                    root: Root::Cell(c),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: item_id(99),
                        link_name: drop_sym,
                    }),
                },
                O,
            );
            b.terminate(bb_unw, RTerm::Throw(None));
            let verified: VerifiedFunc<PreAbi> =
                b.finish().into_verified_with_interns(&interns).unwrap();
            assert!(eliminate_self_tail_calls_verified(
                &JsName::new("unw_cleanup".to_owned()),
                &verified,
                &interns
            )
            .is_none());
        }

        // 4. Escaping frame-local borrow passed into recursive call: `sneaky(n - 1, &local)`
        {
            let mut interns = base_interns();
            let sym = interns.intern_str("sneaky");
            let id = item_id(6);
            let mut b = FuncBuilder::new(id, sig(vec![U32, REF_U32], U32, false));
            let entry = FuncBuilder::ENTRY;
            let n = b.param(U32, O);
            let _p = b.param(REF_U32, O);
            let c = b.cell(U32, true, O);
            b.effect(entry, OpKind::CellAlloc(c), O);
            b.effect(entry, OpKind::CellStore { cell: c, v: n }, O);
            let local_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let r = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id,
                        link_name: sym,
                    },
                    args: vec![n, local_ref],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(r)));
            let verified: VerifiedFunc<PreAbi> =
                b.finish().into_verified_with_interns(&interns).unwrap();
            assert!(eliminate_self_tail_calls_verified(
                &JsName::new("sneaky".to_owned()),
                &verified,
                &interns
            )
            .is_none());
        }
    }

    #[test]
    fn self_tco_respects_track_caller_site_vs_forward() {
        let mut interns = base_interns();
        let sym = interns.intern_str("tc_fn");
        let file = interns.intern_str("test.rs");
        let sf = interns.intern_source_fact(SourceFact {
            file,
            line: 10,
            col: 1,
        });
        let id = item_id(7);

        let build = |loc: CallerLocation| {
            let mut b = FuncBuilder::new(id, sig(vec![U32], U32, true));
            let entry = FuncBuilder::ENTRY;
            let n = b.param(U32, O);
            let r = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id,
                        link_name: sym,
                    },
                    args: vec![n],
                    track_caller: loc,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(r)));
            b.finish()
        };

        let site_v: VerifiedFunc<PreAbi> = build(CallerLocation::Site(sf))
            .into_verified_with_interns(&interns)
            .unwrap();
        assert!(eliminate_self_tail_calls_verified(
            &JsName::new("tc_fn".to_owned()),
            &site_v,
            &interns
        )
        .is_none());

        let fwd_v: VerifiedFunc<PreAbi> = build(CallerLocation::Forward)
            .into_verified_with_interns(&interns)
            .unwrap();
        assert!(eliminate_self_tail_calls_verified(
            &JsName::new("tc_fn".to_owned()),
            &fwd_v,
            &interns
        )
        .is_some());
    }

    /// Builds `drop_in_place::<Box<Node>>`, `drop_in_place::<Node>`, and
    /// `drop_in_place::<Option<Box<Node>>>` matching rustc's exact drop-glue MIR structure.
    fn build_node_drop_cycle(
        interns: &mut Interns,
        include_node_own_drop: bool,
    ) -> ((JsName, Func), (JsName, Func), (JsName, Func)) {
        let s_box_glue = interns.intern_str("drop_box_node");
        let s_node_glue = interns.intern_str("drop_node");
        let s_opt_glue = interns.intern_str("drop_opt_box_node");
        let s_box_drop_impl = interns.intern_str("box_drop_impl");
        let s_node_drop_impl = interns.intern_str("node_drop_impl");

        let id_box_glue = item_id(50);
        let id_node_glue = item_id(51);
        let id_opt_glue = item_id(52);
        let id_box_drop = item_id(53);
        let id_node_drop = item_id(54);

        // `drop_box_node(_1: &mut Box<Node>)`
        let f_box = {
            let mut b = FuncBuilder::new(id_box_glue, sig(vec![REF_MUT_BOX_NODE], UNIT, false));
            let entry = FuncBuilder::ENTRY;
            let bb_norm = b.block();
            let bb_unw = b.block();
            let bb_ret = b.block();
            let bb_resume = b.block();
            let p0 = b.param(REF_MUT_BOX_NODE, O);

            let box_val = b.op(entry, OpKind::Deref(p0), BOX_NODE, O);
            let raw_ptr = b.op(
                entry,
                OpKind::Field {
                    base: box_val,
                    variant: None,
                    field: 0,
                },
                PTR_NODE,
                O,
            );
            b.terminate(
                entry,
                RTerm::Invoke {
                    op: Box::new(InvokeOp::effect(
                        O,
                        ThrowingOpKind::Drop {
                            root: Root::Value(raw_ptr),
                            path: vec![Proj::Deref],
                            glue: DropGlue::Direct(DirectItemRef {
                                item: id_node_glue,
                                link_name: s_node_glue,
                            }),
                        },
                    )),
                    normal: BlockTarget::bare(bb_norm),
                    unwind: BlockTarget::bare(bb_unw),
                },
            );

            // Normal post-drop: `<Box<Node> as Drop>::drop(&mut *p0)`
            let reborrow = b.op(
                bb_norm,
                OpKind::BorrowView {
                    root: Root::Value(p0),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                REF_MUT_BOX_NODE,
                O,
            );
            b.terminate(
                bb_norm,
                RTerm::Invoke {
                    op: Box::new(InvokeOp::effect(
                        O,
                        ThrowingOpKind::Call {
                            callee: RCallee::Direct {
                                item: id_box_drop,
                                link_name: s_box_drop_impl,
                            },
                            args: vec![reborrow],
                            track_caller: CallerLocation::NotTracked,
                            semantic: CallSemantic::Ordinary,
                        },
                    )),
                    normal: BlockTarget::bare(bb_ret),
                    unwind: BlockTarget::bare(bb_resume),
                },
            );
            b.terminate(bb_ret, RTerm::Return(None));

            // Unwind post-drop: `<Box<Node> as Drop>::drop(&mut *p0)` -> resume
            let reborrow_u = b.op(
                bb_unw,
                OpKind::BorrowView {
                    root: Root::Value(p0),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                REF_MUT_BOX_NODE,
                O,
            );
            b.effect(
                bb_unw,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_box_drop,
                        link_name: s_box_drop_impl,
                    },
                    args: vec![reborrow_u],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(bb_unw, RTerm::Goto(BlockTarget::bare(bb_resume)));
            b.terminate(bb_resume, RTerm::Throw(None));
            b.finish()
        };

        // `drop_node(_1: &mut Node)`
        let f_node = {
            let mut b = FuncBuilder::new(id_node_glue, sig(vec![REF_MUT_NODE], UNIT, false));
            let entry = FuncBuilder::ENTRY;
            let bb_next = b.block();
            let bb_ret = b.block();
            let bb_resume = b.block();
            let p0 = b.param(REF_MUT_NODE, O);

            if include_node_own_drop {
                let bb_unw = b.block();
                let self_ref = b.op(
                    entry,
                    OpKind::BorrowView {
                        root: Root::Value(p0),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    REF_MUT_NODE,
                    O,
                );
                b.terminate(
                    entry,
                    RTerm::Invoke {
                        op: Box::new(InvokeOp::effect(
                            O,
                            ThrowingOpKind::Call {
                                callee: RCallee::Direct {
                                    item: id_node_drop,
                                    link_name: s_node_drop_impl,
                                },
                                args: vec![self_ref],
                                track_caller: CallerLocation::NotTracked,
                                semantic: CallSemantic::Ordinary,
                            },
                        )),
                        normal: BlockTarget::bare(bb_next),
                        unwind: BlockTarget::bare(bb_unw),
                    },
                );
                // Cleanup on `<Node as Drop>::drop` panic: drop `(*p0).next` then resume.
                b.effect(
                    bb_unw,
                    OpKind::Drop {
                        root: Root::Value(p0),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: OPT_BOX_NODE,
                            },
                        ],
                        glue: DropGlue::Direct(DirectItemRef {
                            item: id_opt_glue,
                            link_name: s_opt_glue,
                        }),
                    },
                    O,
                );
                b.terminate(bb_unw, RTerm::Goto(BlockTarget::bare(bb_resume)));
            } else {
                b.terminate(entry, RTerm::Goto(BlockTarget::bare(bb_next)));
            }

            b.terminate(
                bb_next,
                RTerm::Invoke {
                    op: Box::new(InvokeOp::effect(
                        O,
                        ThrowingOpKind::Drop {
                            root: Root::Value(p0),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 1,
                                    ty: OPT_BOX_NODE,
                                },
                            ],
                            glue: DropGlue::Direct(DirectItemRef {
                                item: id_opt_glue,
                                link_name: s_opt_glue,
                            }),
                        },
                    )),
                    normal: BlockTarget::bare(bb_ret),
                    unwind: BlockTarget::bare(bb_resume),
                },
            );
            b.terminate(bb_ret, RTerm::Return(None));
            b.terminate(bb_resume, RTerm::Throw(None));
            b.finish()
        };

        // `drop_opt_box_node(_1: &mut Option<Box<Node>>)`
        let f_opt = {
            let mut b = FuncBuilder::new(id_opt_glue, sig(vec![REF_MUT_OPT_BOX_NODE], UNIT, false));
            let entry = FuncBuilder::ENTRY;
            let bb_none = b.block();
            let bb_some = b.block();
            let bb_ret = b.block();
            let bb_resume = b.block();
            let p0 = b.param(REF_MUT_OPT_BOX_NODE, O);

            let opt_val = b.op(entry, OpKind::Deref(p0), OPT_BOX_NODE, O);
            let disc = b.op(entry, OpKind::Discriminant(opt_val), I32, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: disc,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, bb_none)],
                    default: BlockTarget::bare(bb_some),
                },
            );
            b.terminate(bb_none, RTerm::Return(None));
            b.terminate(
                bb_some,
                RTerm::Invoke {
                    op: Box::new(InvokeOp::effect(
                        O,
                        ThrowingOpKind::Drop {
                            root: Root::Value(p0),
                            path: vec![
                                Proj::Deref,
                                Proj::Downcast { variant: 1 },
                                Proj::Field {
                                    field: 0,
                                    ty: BOX_NODE,
                                },
                            ],
                            glue: DropGlue::Direct(DirectItemRef {
                                item: id_box_glue,
                                link_name: s_box_glue,
                            }),
                        },
                    )),
                    normal: BlockTarget::bare(bb_ret),
                    unwind: BlockTarget::bare(bb_resume),
                },
            );
            b.terminate(bb_ret, RTerm::Return(None));
            b.terminate(bb_resume, RTerm::Throw(None));
            b.finish()
        };

        (
            (JsName::new("drop_box_node".to_owned()), f_box),
            (JsName::new("drop_node".to_owned()), f_node),
            (JsName::new("drop_opt_box_node".to_owned()), f_opt),
        )
    }

    #[test]
    fn recursive_box_node_drop_glue_loopifies_and_drops_20k_nodes_in_node() {
        let mut interns = node_and_list_interns();
        let ((n_box, f_box), (n_node, f_node), (n_opt, f_opt)) =
            build_node_drop_cycle(&mut interns, true);
        let interns_arc = Arc::new(interns);

        let mut table = BTreeMap::new();
        table.insert(
            n_box.clone(),
            make_link_item(
                n_box.as_str(),
                &f_box,
                BodySemantic::DropGlue {
                    ty: BOX_NODE,
                    loop_bound: DropGlueLoop::General,
                },
                Arc::clone(&interns_arc),
                AllocatorProvider::Default,
            ),
        );
        table.insert(
            n_node.clone(),
            make_link_item(
                n_node.as_str(),
                &f_node,
                BodySemantic::DropGlue {
                    ty: NODE,
                    loop_bound: DropGlueLoop::General,
                },
                Arc::clone(&interns_arc),
                AllocatorProvider::Default,
            ),
        );
        table.insert(
            n_opt.clone(),
            make_link_item(
                n_opt.as_str(),
                &f_opt,
                BodySemantic::DropGlue {
                    ty: OPT_BOX_NODE,
                    loop_bound: DropGlueLoop::General,
                },
                Arc::clone(&interns_arc),
                AllocatorProvider::Default,
            ),
        );

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
        funcs.insert(
            n_box.clone(),
            Ok(f_box.into_verified_with_interns(&interns_arc).unwrap()),
        );
        funcs.insert(
            n_node,
            Ok(f_node.into_verified_with_interns(&interns_arc).unwrap()),
        );
        funcs.insert(
            n_opt,
            Ok(f_opt.into_verified_with_interns(&interns_arc).unwrap()),
        );

        let mut repr_bodies = BTreeMap::new();
        let stats = eliminate_recursive_drop_glue(
            &mut table,
            &mut funcs,
            &mut repr_bodies,
            None,
            DropGlueTcoOptions {
                has_custom_allocator: false,
                allow_cross_universe: true,
            },
        );
        assert!(stats.funcs_transformed.contains(&n_box));
        let loopified = funcs[&n_box].as_ref().unwrap();
        assert!(Cfg::of(loopified.as_func()).has_cycle());

        let js = lower_to_js(n_box.as_str(), loopified, &interns_arc);
        // Execute against a 20,000-node linked list in Node.js, checking exact top-down drop order,
        // exact dealloc count, zero use-after-free, and zero RangeError!
        let script = format!(
            r#"
const __rt = {{
  is_abort: () => false,
  _track_elem: (b, o) => b[o],
}};
let dropped = 0;
let dealloced = 0;
let orderOk = true;
let expectedVal = 19999;
let freedNodes = new WeakSet();
function node_drop_impl(n) {{
  if (freedNodes.has(n)) throw new Error("use-after-free in node_drop_impl");
  if (n.val !== expectedVal) orderOk = false;
  expectedVal--;
  dropped++;
}}
function box_drop_impl(bref) {{
  const boxPtr = bref.$b[bref.$o];
  const node = boxPtr.$b[boxPtr.$o];
  if (freedNodes.has(node)) throw new Error("double-free in box_drop_impl");
  freedNodes.add(node);
  dealloced++;
}}
function drop_opt_box_node() {{ throw new Error("unexpected unwind drop call"); }}
{js}
let head = {{ TAG: "None" }};
for (let i = 0; i < 20000; i++) {{
  const node = {{ val: i, next: head }};
  const boxPtr = {{ $b: [node], $o: 0 }};
  head = {{ TAG: "Some", _0: boxPtr }};
}}
const rootBoxSlot = [head._0];
drop_box_node({{ $b: rootBoxSlot, $o: 0 }});
console.log(dropped + "," + dealloced + "," + orderOk);
"#
        );
        let output = std::process::Command::new("node")
            .args(["-e", &script])
            .output()
            .expect("node execution");
        assert!(
            output.status.success(),
            "node failed:\nstderr: {}\njs:\n{}",
            String::from_utf8_lossy(&output.stderr),
            js,
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "20000,20000,true"
        );
    }

    #[test]
    fn recursive_box_drop_replaces_native_box_body_and_elides_dealloc() {
        let mut interns = node_and_list_interns();
        let ((n_box, f_box), (n_node, f_node), (n_opt, f_opt)) =
            build_node_drop_cycle(&mut interns, true);
        let interns_arc = Arc::new(interns);

        let mut table = BTreeMap::new();
        for (name, f, ty) in [
            (&n_box, &f_box, BOX_NODE),
            (&n_node, &f_node, NODE),
            (&n_opt, &f_opt, OPT_BOX_NODE),
        ] {
            table.insert(
                name.clone(),
                make_link_item(
                    name.as_str(),
                    f,
                    BodySemantic::DropGlue {
                        ty,
                        loop_bound: DropGlueLoop::General,
                    },
                    Arc::clone(&interns_arc),
                    AllocatorProvider::Default,
                ),
            );
        }
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
        funcs.insert(
            n_box.clone(),
            Ok(f_box.into_verified_with_interns(&interns_arc).unwrap()),
        );
        funcs.insert(
            n_node,
            Ok(f_node.into_verified_with_interns(&interns_arc).unwrap()),
        );
        funcs.insert(
            n_opt,
            Ok(f_opt.into_verified_with_interns(&interns_arc).unwrap()),
        );

        let mut repr_bodies = BTreeMap::new();
        repr_bodies.insert(
            n_box.clone(),
            NativeBody {
                parameters: vec!["$native0".to_owned()],
                statements: vec![jsast::ret_void()],
            },
        );

        let stats = eliminate_recursive_drop_glue(
            &mut table,
            &mut funcs,
            &mut repr_bodies,
            None,
            DropGlueTcoOptions {
                has_custom_allocator: false,
                allow_cross_universe: true,
            },
        );
        assert!(stats.funcs_transformed.contains(&n_box));
        assert!(stats.repr_bodies_replaced.contains(&n_box));
        assert!(!repr_bodies.contains_key(&n_box));

        let js = lower_to_js(
            n_box.as_str(),
            funcs[&n_box].as_ref().unwrap(),
            &interns_arc,
        );
        assert!(
            !js.contains("box_drop_impl"),
            "NativeBox replacement must omit Box::drop dealloc, got:\n{js}"
        );
    }

    #[test]
    fn recursive_box_drop_fails_closed_under_custom_allocator_and_bad_field_order() {
        // 1. Custom allocator must NOT commute Box::drop before recursive drop.
        {
            let mut interns = node_and_list_interns();
            let ((n_box, f_box), (n_node, f_node), (n_opt, f_opt)) =
                build_node_drop_cycle(&mut interns, false);
            let interns_arc = Arc::new(interns);
            let mut table = BTreeMap::new();
            for (name, f, ty) in [
                (&n_box, &f_box, BOX_NODE),
                (&n_node, &f_node, NODE),
                (&n_opt, &f_opt, OPT_BOX_NODE),
            ] {
                table.insert(
                    name.clone(),
                    make_link_item(
                        name.as_str(),
                        f,
                        BodySemantic::DropGlue {
                            ty,
                            loop_bound: DropGlueLoop::General,
                        },
                        Arc::clone(&interns_arc),
                        AllocatorProvider::Custom,
                    ),
                );
            }
            let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
                BTreeMap::new();
            funcs.insert(
                n_box,
                Ok(f_box.into_verified_with_interns(&interns_arc).unwrap()),
            );
            funcs.insert(
                n_node,
                Ok(f_node.into_verified_with_interns(&interns_arc).unwrap()),
            );
            funcs.insert(
                n_opt,
                Ok(f_opt.into_verified_with_interns(&interns_arc).unwrap()),
            );
            let mut repr_bodies = BTreeMap::new();
            let stats = eliminate_recursive_drop_glue(
                &mut table,
                &mut funcs,
                &mut repr_bodies,
                None,
                DropGlueTcoOptions {
                    has_custom_allocator: true,
                    allow_cross_universe: true,
                },
            );
            assert!(stats.funcs_transformed.is_empty());
        }

        // 2. Non-tail field drop after recursive `Box` field (`BadNode { next, after }`).
        {
            let mut interns = node_and_list_interns();
            let s_box_bad = interns.intern_str("drop_box_bad");
            let s_bad = interns.intern_str("drop_bad");
            let s_after = interns.intern_str("drop_after_field");
            let id_box_bad = item_id(60);
            let id_bad = item_id(61);
            let id_after = item_id(62);

            let f_box_bad = {
                let mut b =
                    FuncBuilder::new(id_box_bad, sig(vec![REF_MUT_BOX_BAD_NODE], UNIT, false));
                let entry = FuncBuilder::ENTRY;
                let p0 = b.param(REF_MUT_BOX_BAD_NODE, O);
                let bv = b.op(entry, OpKind::Deref(p0), BOX_BAD_NODE, O);
                let ptr = b.op(
                    entry,
                    OpKind::Field {
                        base: bv,
                        variant: None,
                        field: 0,
                    },
                    PTR_BAD_NODE,
                    O,
                );
                b.effect(
                    entry,
                    OpKind::Drop {
                        root: Root::Value(ptr),
                        path: vec![Proj::Deref],
                        glue: DropGlue::Direct(DirectItemRef {
                            item: id_bad,
                            link_name: s_bad,
                        }),
                    },
                    O,
                );
                b.terminate(entry, RTerm::Return(None));
                b.finish()
            };
            let f_bad = {
                let mut b = FuncBuilder::new(id_bad, sig(vec![REF_MUT_BAD_NODE], UNIT, false));
                let entry = FuncBuilder::ENTRY;
                let p0 = b.param(REF_MUT_BAD_NODE, O);
                // Drops `next` FIRST, then `after` SECOND -> `next` is NOT in tail position!
                b.effect(
                    entry,
                    OpKind::Drop {
                        root: Root::Value(p0),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: BOX_BAD_NODE,
                            },
                        ],
                        glue: DropGlue::Direct(DirectItemRef {
                            item: id_box_bad,
                            link_name: s_box_bad,
                        }),
                    },
                    O,
                );
                b.effect(
                    entry,
                    OpKind::Drop {
                        root: Root::Value(p0),
                        path: vec![Proj::Deref, Proj::Field { field: 1, ty: I32 }],
                        glue: DropGlue::Direct(DirectItemRef {
                            item: id_after,
                            link_name: s_after,
                        }),
                    },
                    O,
                );
                b.terminate(entry, RTerm::Return(None));
                b.finish()
            };
            let interns_arc = Arc::new(interns);
            let n_box_bad = JsName::new("drop_box_bad".to_owned());
            let n_bad = JsName::new("drop_bad".to_owned());
            let mut table = BTreeMap::new();
            table.insert(
                n_box_bad.clone(),
                make_link_item(
                    n_box_bad.as_str(),
                    &f_box_bad,
                    BodySemantic::DropGlue {
                        ty: BOX_BAD_NODE,
                        loop_bound: DropGlueLoop::General,
                    },
                    Arc::clone(&interns_arc),
                    AllocatorProvider::Default,
                ),
            );
            table.insert(
                n_bad.clone(),
                make_link_item(
                    n_bad.as_str(),
                    &f_bad,
                    BodySemantic::DropGlue {
                        ty: BAD_NODE,
                        loop_bound: DropGlueLoop::General,
                    },
                    Arc::clone(&interns_arc),
                    AllocatorProvider::Default,
                ),
            );
            let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
                BTreeMap::new();
            funcs.insert(
                n_box_bad,
                Ok(f_box_bad.into_verified_with_interns(&interns_arc).unwrap()),
            );
            funcs.insert(
                n_bad,
                Ok(f_bad.into_verified_with_interns(&interns_arc).unwrap()),
            );
            let mut repr_bodies = BTreeMap::new();
            let stats = eliminate_recursive_drop_glue(
                &mut table,
                &mut funcs,
                &mut repr_bodies,
                None,
                DropGlueTcoOptions {
                    has_custom_allocator: false,
                    allow_cross_universe: true,
                },
            );
            assert!(stats.funcs_transformed.is_empty());
        }
    }

    #[test]
    fn recursive_box_list_one_hop_drop_glue_loopifies() {
        let mut interns = node_and_list_interns();
        let s_box_list = interns.intern_str("drop_box_list");
        let s_list = interns.intern_str("drop_list");
        let id_box_list = item_id(70);
        let id_list = item_id(71);

        let f_box_list = {
            let mut b = FuncBuilder::new(id_box_list, sig(vec![REF_MUT_BOX_LIST], UNIT, false));
            let entry = FuncBuilder::ENTRY;
            let p0 = b.param(REF_MUT_BOX_LIST, O);
            let bv = b.op(entry, OpKind::Deref(p0), BOX_LIST, O);
            let ptr = b.op(
                entry,
                OpKind::Field {
                    base: bv,
                    variant: None,
                    field: 0,
                },
                PTR_LIST,
                O,
            );
            b.effect(
                entry,
                OpKind::Drop {
                    root: Root::Value(ptr),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: id_list,
                        link_name: s_list,
                    }),
                },
                O,
            );
            b.terminate(entry, RTerm::Return(None));
            b.finish()
        };

        let f_list = {
            let mut b = FuncBuilder::new(id_list, sig(vec![REF_MUT_LIST], UNIT, false));
            let entry = FuncBuilder::ENTRY;
            let bb_nil = b.block();
            let bb_cons = b.block();
            let p0 = b.param(REF_MUT_LIST, O);
            let lv = b.op(entry, OpKind::Deref(p0), LIST, O);
            let disc = b.op(entry, OpKind::Discriminant(lv), I32, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: disc,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, bb_nil)],
                    default: BlockTarget::bare(bb_cons),
                },
            );
            b.terminate(bb_nil, RTerm::Return(None));
            b.effect(
                bb_cons,
                OpKind::Drop {
                    root: Root::Value(p0),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 1,
                            ty: BOX_LIST,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: id_box_list,
                        link_name: s_box_list,
                    }),
                },
                O,
            );
            b.terminate(bb_cons, RTerm::Return(None));
            b.finish()
        };

        let interns_arc = Arc::new(interns);
        let n_box_list = JsName::new("drop_box_list".to_owned());
        let n_list = JsName::new("drop_list".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            n_box_list.clone(),
            make_link_item(
                n_box_list.as_str(),
                &f_box_list,
                BodySemantic::DropGlue {
                    ty: BOX_LIST,
                    loop_bound: DropGlueLoop::General,
                },
                Arc::clone(&interns_arc),
                AllocatorProvider::Default,
            ),
        );
        table.insert(
            n_list.clone(),
            make_link_item(
                n_list.as_str(),
                &f_list,
                BodySemantic::DropGlue {
                    ty: LIST,
                    loop_bound: DropGlueLoop::General,
                },
                Arc::clone(&interns_arc),
                AllocatorProvider::Default,
            ),
        );
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
        funcs.insert(
            n_box_list.clone(),
            Ok(f_box_list.into_verified_with_interns(&interns_arc).unwrap()),
        );
        funcs.insert(
            n_list,
            Ok(f_list.into_verified_with_interns(&interns_arc).unwrap()),
        );
        let mut repr_bodies = BTreeMap::new();
        let stats = eliminate_recursive_drop_glue(
            &mut table,
            &mut funcs,
            &mut repr_bodies,
            None,
            DropGlueTcoOptions {
                has_custom_allocator: false,
                allow_cross_universe: true,
            },
        );
        assert!(stats.funcs_transformed.contains(&n_box_list));
        assert!(Cfg::of(funcs[&n_box_list].as_ref().unwrap().as_func()).has_cycle());
    }

    #[test]
    fn recursive_box_node_raw_ptr_param_and_mid_list_panic_unwind_in_node() {
        let mut interns = node_and_list_interns();
        insert_ref_or_ptr(
            &mut interns,
            PTR_BOX_NODE,
            BOX_NODE,
            true,
            PointerForm::Slot,
        );

        let ((n_box, _), (n_node, f_node), (n_opt, f_opt)) =
            build_node_drop_cycle(&mut interns, true);

        let s_node_glue = interns.intern_str("drop_node");
        let s_box_drop_impl = interns.intern_str("box_drop_impl");
        let id_box_glue = item_id(50);
        let id_node_glue = item_id(51);
        let id_box_drop = item_id(53);

        // Real rustc `drop_in_place::<Box<Node>>(_1: *mut Box<Node>)` passing `&mut (*_1)`
        // (`Reference`, distinct TypeId from `RawPointer` `_1`) to `<Box<Node> as Drop>::drop`.
        let f_box_raw = {
            let mut b = FuncBuilder::new(id_box_glue, sig(vec![PTR_BOX_NODE], UNIT, false));
            let entry = FuncBuilder::ENTRY;
            let bb_norm = b.block();
            let bb_ret = b.block();
            let bb_unw = b.block();
            let bb_resume = b.block();

            let p0 = b.param(PTR_BOX_NODE, O);
            let box_val = b.op(entry, OpKind::Deref(p0), BOX_NODE, O);
            let raw_ptr = b.op(
                entry,
                OpKind::Field {
                    base: box_val,
                    variant: None,
                    field: 0,
                },
                PTR_NODE,
                O,
            );
            b.terminate(
                entry,
                RTerm::Invoke {
                    op: Box::new(InvokeOp::effect(
                        O,
                        ThrowingOpKind::Drop {
                            root: Root::Value(raw_ptr),
                            path: vec![Proj::Deref],
                            glue: DropGlue::Direct(DirectItemRef {
                                item: id_node_glue,
                                link_name: s_node_glue,
                            }),
                        },
                    )),
                    normal: BlockTarget::bare(bb_norm),
                    unwind: BlockTarget::bare(bb_unw),
                },
            );

            let reborrow = b.op(
                bb_norm,
                OpKind::BorrowView {
                    root: Root::Value(p0),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                REF_MUT_BOX_NODE,
                O,
            );
            b.terminate(
                bb_norm,
                RTerm::Invoke {
                    op: Box::new(InvokeOp::effect(
                        O,
                        ThrowingOpKind::Call {
                            callee: RCallee::Direct {
                                item: id_box_drop,
                                link_name: s_box_drop_impl,
                            },
                            args: vec![reborrow],
                            track_caller: CallerLocation::NotTracked,
                            semantic: CallSemantic::Ordinary,
                        },
                    )),
                    normal: BlockTarget::bare(bb_ret),
                    unwind: BlockTarget::bare(bb_resume),
                },
            );
            b.terminate(bb_ret, RTerm::Return(None));

            let reborrow_u = b.op(
                bb_unw,
                OpKind::BorrowView {
                    root: Root::Value(p0),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                REF_MUT_BOX_NODE,
                O,
            );
            b.effect(
                bb_unw,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_box_drop,
                        link_name: s_box_drop_impl,
                    },
                    args: vec![reborrow_u],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(bb_unw, RTerm::Goto(BlockTarget::bare(bb_resume)));
            b.terminate(bb_resume, RTerm::Throw(None));
            b.finish()
        };

        let interns_arc = Arc::new(interns);
        let mut table = BTreeMap::new();
        for (name, f, ty) in [
            (&n_box, &f_box_raw, BOX_NODE),
            (&n_node, &f_node, NODE),
            (&n_opt, &f_opt, OPT_BOX_NODE),
        ] {
            table.insert(
                name.clone(),
                make_link_item(
                    name.as_str(),
                    f,
                    BodySemantic::DropGlue {
                        ty,
                        loop_bound: DropGlueLoop::General,
                    },
                    Arc::clone(&interns_arc),
                    AllocatorProvider::Default,
                ),
            );
        }
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
        funcs.insert(
            n_box.clone(),
            Ok(f_box_raw.into_verified_with_interns(&interns_arc).unwrap()),
        );
        funcs.insert(
            n_node,
            Ok(f_node.into_verified_with_interns(&interns_arc).unwrap()),
        );
        funcs.insert(
            n_opt.clone(),
            Ok(f_opt.into_verified_with_interns(&interns_arc).unwrap()),
        );
        let mut repr_bodies = BTreeMap::new();
        let stats = eliminate_recursive_drop_glue(
            &mut table,
            &mut funcs,
            &mut repr_bodies,
            None,
            DropGlueTcoOptions {
                has_custom_allocator: false,
                allow_cross_universe: true,
            },
        );
        assert!(stats.funcs_transformed.contains(&n_box));
        let loopified_box = funcs[&n_box].as_ref().unwrap();
        let opt_verified = funcs[&n_opt].as_ref().unwrap();
        assert!(Cfg::of(loopified_box.as_func()).has_cycle());

        let js_box = lower_to_js(n_box.as_str(), loopified_box, &interns_arc);
        let js_opt = lower_to_js(n_opt.as_str(), opt_verified, &interns_arc);
        let script = format!(
            r#"
const __rt = {{
  is_abort: () => false,
  _track_elem: (b, o) => b[o],
}};
let dropped = 0;
let dealloced = 0;
let orderOk = true;
let expectedVal = 19999;
let freedNodes = new WeakSet();
function node_drop_impl(n) {{
  if (freedNodes.has(n)) throw new Error("use-after-free");
  if (n.val !== expectedVal) orderOk = false;
  expectedVal--;
  dropped++;
  if (n.val === 10000) throw new Error("mid-list-panic");
}}
function box_drop_impl(bref) {{
  const boxPtr = bref.$b[bref.$o];
  const node = boxPtr.$b[boxPtr.$o];
  if (freedNodes.has(node)) throw new Error("double-free");
  freedNodes.add(node);
  dealloced++;
}}
{js_box}
{js_opt}
let head = {{ TAG: "None" }};
for (let i = 0; i < 20000; i++) {{
  const node = {{ val: i, next: head }};
  const boxPtr = {{ $b: [node], $o: 0 }};
  head = {{ TAG: "Some", _0: boxPtr }};
}}
let caught = "";
try {{
  const rootBoxSlot = [head._0];
  drop_box_node({{ $b: rootBoxSlot, $o: 0 }});
}} catch (e) {{
  caught = e.message;
}}
console.log(caught + "," + dropped + "," + dealloced + "," + orderOk);
"#
        );
        let output = std::process::Command::new("node")
            .args(["-e", &script])
            .output()
            .expect("node execution");
        assert!(
            output.status.success(),
            "node failed:\nstderr: {}\njs_box:\n{}\njs_opt:\n{}",
            String::from_utf8_lossy(&output.stderr),
            js_box,
            js_opt,
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "mid-list-panic,20000,20000,true"
        );
    }

    #[test]
    fn recursive_box_drop_already_inlined_right_spine_loopifies() {
        // Simulates a binary-tree-shaped `Box<Node>` drop glue where Phase O already inlined the
        // body: a non-tail self-drop (`left`) followed by a tail self-drop (`right`) and `Box::drop`.
        // The non-tail left drop must stay recursive while the tail right spine loopifies.
        let mut interns = node_and_list_interns();
        let s_box_glue = interns.intern_str("drop_box_tree");
        let s_box_drop_impl = interns.intern_str("box_drop_impl");
        let id_box_glue = item_id(80);
        let id_box_drop = item_id(81);

        let f_tree = {
            let mut b = FuncBuilder::new(id_box_glue, sig(vec![REF_MUT_BOX_NODE], UNIT, false));
            let entry = FuncBuilder::ENTRY;
            let bb_none = b.block();
            let bb_some = b.block();
            let bb_free = b.block();
            let bb_ret = b.block();

            let p0 = b.param(REF_MUT_BOX_NODE, O);
            let bv = b.op(entry, OpKind::Deref(p0), BOX_NODE, O);
            let raw_ptr = b.op(
                entry,
                OpKind::Field {
                    base: bv,
                    variant: None,
                    field: 0,
                },
                PTR_NODE,
                O,
            );
            let nv = b.op(entry, OpKind::Deref(raw_ptr), NODE, O);
            let next_opt = b.op(
                entry,
                OpKind::Field {
                    base: nv,
                    variant: None,
                    field: 1,
                },
                OPT_BOX_NODE,
                O,
            );
            let disc = b.op(entry, OpKind::Discriminant(next_opt), I32, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: disc,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, bb_none)],
                    default: BlockTarget::bare(bb_some),
                },
            );
            b.terminate(bb_none, RTerm::Goto(BlockTarget::bare(bb_free)));

            // Non-tail self-drop followed by tail self-drop (same path used as synthetic 2-child shape).
            b.effect(
                bb_some,
                OpKind::Drop {
                    root: Root::Value(raw_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: OPT_BOX_NODE,
                        },
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: BOX_NODE,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: id_box_glue,
                        link_name: s_box_glue,
                    }),
                },
                O,
            );
            b.effect(
                bb_some,
                OpKind::Drop {
                    root: Root::Value(raw_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: OPT_BOX_NODE,
                        },
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: BOX_NODE,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: id_box_glue,
                        link_name: s_box_glue,
                    }),
                },
                O,
            );
            b.terminate(bb_some, RTerm::Goto(BlockTarget::bare(bb_free)));

            let reborrow = b.op(
                bb_free,
                OpKind::BorrowView {
                    root: Root::Value(p0),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                REF_MUT_BOX_NODE,
                O,
            );
            b.effect(
                bb_free,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_box_drop,
                        link_name: s_box_drop_impl,
                    },
                    args: vec![reborrow],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(bb_free, RTerm::Goto(BlockTarget::bare(bb_ret)));
            b.terminate(bb_ret, RTerm::Return(None));
            b.finish()
        };

        let interns_arc = Arc::new(interns);
        let n_tree = JsName::new("drop_box_tree".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            n_tree.clone(),
            make_link_item(
                n_tree.as_str(),
                &f_tree,
                BodySemantic::DropGlue {
                    ty: BOX_NODE,
                    loop_bound: DropGlueLoop::General,
                },
                Arc::clone(&interns_arc),
                AllocatorProvider::Default,
            ),
        );
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
        funcs.insert(
            n_tree.clone(),
            Ok(f_tree.into_verified_with_interns(&interns_arc).unwrap()),
        );
        let mut repr_bodies = BTreeMap::new();
        let stats = eliminate_recursive_drop_glue(
            &mut table,
            &mut funcs,
            &mut repr_bodies,
            None,
            DropGlueTcoOptions {
                has_custom_allocator: false,
                allow_cross_universe: true,
            },
        );
        assert!(stats.funcs_transformed.contains(&n_tree));
        let loopified = funcs[&n_tree].as_ref().unwrap().as_func();
        assert!(Cfg::of(loopified).has_cycle());
        // Exactly one self-drop remains (the non-tail left child); the tail right spine became a loop.
        let remaining_self_drops = loopified
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Drop {
                        glue: DropGlue::Direct(d),
                        ..
                    } if interns_arc.str(d.link_name) == Some("drop_box_tree")
                )
            })
            .count();
        assert_eq!(remaining_self_drops, 1);
    }

    #[test]
    fn self_tco_rejects_cell_store_to_borrowed_cell_or_non_alias_value() {
        // Case 1: `aliases.contains(v)` is true, BUT `borrowed_cells.contains(cell)` is true.
        // Storing the recursive result into a borrowed local cell before returning cannot be
        // elided by TCO.
        {
            let mut interns = base_interns();
            let sym = interns.intern_str("tco_borrowed_cell");
            let id = item_id(901);
            let mut b = FuncBuilder::new(id, sig(vec![U32], U32, false));
            let entry = FuncBuilder::ENTRY;
            let n = b.param(U32, O);
            let c = b.cell(U32, true, O);
            b.effect(entry, OpKind::CellAlloc(c), O);
            let _borrow = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let r = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id,
                        link_name: sym,
                    },
                    args: vec![n],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.effect(entry, OpKind::CellStore { cell: c, v: r }, O);
            let loaded = b.op(entry, OpKind::CellLoad(c), U32, O);
            b.terminate(entry, RTerm::Return(Some(loaded)));

            let verified: VerifiedFunc<PreAbi> =
                b.finish().into_verified_with_interns(&interns).unwrap();
            assert!(
                eliminate_self_tail_calls_verified(
                    &JsName::new("tco_borrowed_cell".to_owned()),
                    &verified,
                    &interns,
                )
                .is_none(),
                "CellStore into a borrowed cell after self-call must refuse TCO"
            );
        }

        // Case 2: `!borrowed_cells.contains(cell)` is true, BUT `aliases.contains(v)` is false.
        // Storing a *different* value (`n`, not the recursive call result `r`) into an unborrowed
        // cell and returning that loaded value is NOT returning the recursive call result!
        {
            let mut interns = base_interns();
            let sym = interns.intern_str("tco_non_alias_cell");
            let id = item_id(902);
            let mut b = FuncBuilder::new(id, sig(vec![U32], U32, false));
            let entry = FuncBuilder::ENTRY;
            let n = b.param(U32, O);
            let c = b.cell(U32, false, O);
            b.effect(entry, OpKind::CellAlloc(c), O);
            let _r = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id,
                        link_name: sym,
                    },
                    args: vec![n],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.effect(entry, OpKind::CellStore { cell: c, v: n }, O);
            let loaded = b.op(entry, OpKind::CellLoad(c), U32, O);
            b.terminate(entry, RTerm::Return(Some(loaded)));

            let verified: VerifiedFunc<PreAbi> =
                b.finish().into_verified_with_interns(&interns).unwrap();
            assert!(
                eliminate_self_tail_calls_verified(
                    &JsName::new("tco_non_alias_cell".to_owned()),
                    &verified,
                    &interns,
                )
                .is_none(),
                "CellStore of non-alias value after self-call must refuse TCO"
            );
        }

        // Positive control: storing `r` into an unborrowed cell and returning `CellLoad(c)` DOES TCO.
        {
            let mut interns = base_interns();
            let sym = interns.intern_str("tco_unborrowed_alias_cell");
            let id = item_id(903);
            let mut b = FuncBuilder::new(id, sig(vec![U32], U32, false));
            let entry = FuncBuilder::ENTRY;
            let n = b.param(U32, O);
            let c = b.cell(U32, false, O);
            b.effect(entry, OpKind::CellAlloc(c), O);
            let r = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id,
                        link_name: sym,
                    },
                    args: vec![n],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.effect(entry, OpKind::CellStore { cell: c, v: r }, O);
            let loaded = b.op(entry, OpKind::CellLoad(c), U32, O);
            b.terminate(entry, RTerm::Return(Some(loaded)));

            let verified: VerifiedFunc<PreAbi> =
                b.finish().into_verified_with_interns(&interns).unwrap();
            let (out, stats) = eliminate_self_tail_calls_verified(
                &JsName::new("tco_unborrowed_alias_cell".to_owned()),
                &verified,
                &interns,
            )
            .expect("unborrowed alias cell return must optimize via TCO");
            assert_eq!(stats.sites_eliminated, 1);
            assert_eq!(
                count_direct_self_calls(
                    &JsName::new("tco_unborrowed_alias_cell".to_owned()),
                    out.as_func(),
                    &interns
                ),
                0
            );
        }
    }
}
