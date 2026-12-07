//! Shared copy-elision analysis and read-only / same-block fresh-owned copy forwarding used by
//! both `opt::dce` and `opt::partial_escape`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use crate::jir::repr::{Carrier, Func, Op, OpKind, RBlockId, RCallee, RTerm, ValueId};
use crate::jir::semantic::{CallSemantic, CastKind, DropGlue, TypeId};
use crate::jir::types::{AdtKind, PinnedBoundary, TypeKind};
use crate::jir::TypeTable;
use crate::lower::fuse::{op_purity, Purity};

use super::cfg::{Cfg, DefUse, UseLoc};
use super::dce::CfgCache;

/// Per-`partial_escape::run` memoization table for reference-reachability type queries, avoiding
/// repeated walks of huge recursive `'static` AST type graphs.
#[derive(Default)]
pub(crate) struct RefTypeCache {
    contains_ref: HashMap<TypeId, bool>,
}

impl RefTypeCache {
    /// Returns `true` if `ty` transitively contains any Rust reference or trait object (`dyn`).
    pub(crate) fn contains_reference(&mut self, table: &TypeTable, ty: TypeId) -> bool {
        if let Some(&cached) = self.contains_ref.get(&ty) {
            return cached;
        }
        let mut seen: HashSet<TypeId> = HashSet::new();
        let mut stack = vec![ty];
        let mut found = false;
        while let Some(current) = stack.pop() {
            if !seen.insert(current) {
                continue;
            }
            if let Some(&cached) = self.contains_ref.get(&current) {
                if cached {
                    found = true;
                    break;
                }
                continue;
            }
            let peeled = table.peeled(current);
            if let Some(desc) = table.get(peeled) {
                if matches!(
                    desc.kind,
                    TypeKind::Reference { .. } | TypeKind::Dynamic { .. }
                ) {
                    found = true;
                    break;
                }
            }
            let Some(descriptor) = table.get(current) else {
                continue;
            };
            match &descriptor.kind {
                TypeKind::Tuple(elements) => stack.extend(elements.iter().copied()),
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Pattern(element) => stack.push(*element),
                TypeKind::Reference { .. } | TypeKind::Dynamic { .. } => {
                    found = true;
                    break;
                }
                TypeKind::RawPointer { pointee, .. } => stack.push(*pointee),
                TypeKind::Adt { args, kind, .. } => {
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            for field in fields {
                                stack.push(field.ty);
                            }
                        }
                        AdtKind::Enum { variants, .. } => {
                            for variant in variants {
                                for field in &variant.fields {
                                    stack.push(field.ty);
                                }
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                    stack.extend(args.iter().copied());
                }
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    stack.extend(upvars.iter().copied());
                }
                TypeKind::Coroutine(coro) => {
                    for saved in &coro.saved_locals {
                        stack.push(saved.ty);
                    }
                    stack.extend(coro.upvars.iter().copied());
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
        if !found {
            // Every node visited in a full traversal that found no reference also reaches no
            // reference, so cache all of them at once.
            for visited_ty in seen {
                self.contains_ref.insert(visited_ty, false);
            }
        } else {
            self.contains_ref.insert(ty, true);
        }
        found
    }
}

/// Whether `ty` (after transparent peeling) is a reference, raw pointer, or function pointer.
pub(crate) fn is_ptr_or_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. })
    )
}

/// Whether `op` performs no memory write or mutable borrow.
pub(crate) fn is_pure_op_no_memory_write(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Unary { .. }
            | OpKind::Binary { .. }
            | OpKind::Cast { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::Aggregate { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::CellLoad(_)
            | OpKind::BorrowView { mutable: false, .. }
            | OpKind::RawView { mutable: false, .. }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
    )
}

/// Whether `ty` is not a union (directly or via transparent wrapper), so distinct fields do not
/// alias overlapping storage.
pub(crate) fn is_disjoint_field_aggregate_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    !table.crosses_transparent_union(ty)
        && !matches!(
            table.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            })
        )
}

/// Quick scan for whether `func` contains any baseline `OpKind::Copy` of a `needs_clone` type.
pub(crate) fn has_any_clone_copy(func: &Func, table: &TypeTable) -> bool {
    func.blocks.iter().any(|b| {
        b.plain_ops.iter().any(|op| {
            matches!(op.kind, OpKind::Copy(_))
                && op.result.is_some_and(|r| {
                    func.values[r].carrier == Carrier::Baseline
                        && table.needs_clone(func.values[r].ty)
                })
        })
    })
}

/// Whether a by-value Rust call result of type `ty` is guaranteed to be a freshly owned value with
/// no interior references, raw pointers, unions, or transparent cloning wrappers (`UnsafeCell<T>`).
pub(crate) fn is_fresh_owned_call_result_ty(table: &TypeTable, ty: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    is_fresh_owned_call_result_ty_inner(table, ty, 0, &mut seen)
}

fn is_fresh_owned_call_result_ty_inner(
    table: &TypeTable,
    ty: TypeId,
    depth: usize,
    seen: &mut BTreeSet<TypeId>,
) -> bool {
    if depth > 16 {
        return false;
    }
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if !desc.layout.is_sized()
        || desc.boundary() != PinnedBoundary::None
        || desc.js.crosses_transparent_union
    {
        return false;
    }
    if desc.layout.is_zst() {
        return true;
    }
    if let Some(inner) = desc.js.transparent {
        // Reject transparent wrappers over cloning aggregates (`UnsafeCell<Aggregate>`, etc.);
        // allow transparent scalar wrappers (`NonZeroU32`, `Wrapping<u32>`).
        if desc.js.needs_clone {
            return false;
        }
        return is_fresh_owned_call_result_ty_inner(table, inner.ty, depth + 1, seen);
    }
    if !seen.insert(ty) {
        return false;
    }
    let ok = match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. } => true,
        TypeKind::Pattern(base) => {
            is_fresh_owned_call_result_ty_inner(table, *base, depth + 1, seen)
        }
        TypeKind::Tuple(elems) => elems
            .iter()
            .all(|&e| is_fresh_owned_call_result_ty_inner(table, e, depth + 1, seen)),
        TypeKind::Array { element, .. } => {
            is_fresh_owned_call_result_ty_inner(table, *element, depth + 1, seen)
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields
            .iter()
            .all(|f| is_fresh_owned_call_result_ty_inner(table, f.ty, depth + 1, seen)),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => variants.iter().all(|v| {
            v.fields
                .iter()
                .all(|f| is_fresh_owned_call_result_ty_inner(table, f.ty, depth + 1, seen))
        }),
        TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Adt {
            kind: AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Opaque
        | TypeKind::Foreign(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Slice(_)
        | TypeKind::Str => false,
    };
    seen.remove(&ty);
    ok
}

/// Whether `kind` is an ordinary/stdlib Rust call whose result is freshly owned.
pub(crate) fn is_fresh_owned_call_kind(kind: &OpKind, res_ty: TypeId, table: &TypeTable) -> bool {
    let OpKind::Call {
        callee, semantic, ..
    } = kind
    else {
        return false;
    };
    matches!(
        callee,
        RCallee::Direct { .. } | RCallee::Indirect { .. } | RCallee::Virtual { .. }
    ) && matches!(semantic, CallSemantic::Ordinary | CallSemantic::Standard(_))
        && is_fresh_owned_call_result_ty(table, res_ty)
}

/// Computes which values are ONLY observed by `Discriminant` and disjoint `Field` ops (never
/// duplicated on any cloning `(variant, field)` pair and never used in terminators/Invoke ops),
/// allowing disjoint cloning fields of a fresh-owned aggregate to stay fresh-owned.
pub(crate) fn compute_disjoint_field_ok(
    func: &Func,
    table: &TypeTable,
    total_uses: &[usize],
) -> Vec<bool> {
    let n_values = func.values.len();
    let mut plain_use_count = vec![0usize; n_values];
    let mut field_only_ok = vec![true; n_values];
    let mut seen_cloning_fields: Vec<Vec<(Option<u32>, u32)>> = vec![Vec::new(); n_values];
    for block in &func.blocks {
        for op in &block.plain_ops {
            let mut handled = false;
            match &op.kind {
                OpKind::Discriminant(base) => {
                    let bi = base.0 as usize;
                    if bi < n_values {
                        plain_use_count[bi] += 1;
                    }
                    handled = true;
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    let bi = base.0 as usize;
                    if bi < n_values {
                        plain_use_count[bi] += 1;
                        let needs_clone = op
                            .result
                            .is_some_and(|r| table.needs_clone(func.values[r].ty));
                        if needs_clone {
                            let key = (*variant, *field);
                            if seen_cloning_fields[bi].contains(&key) {
                                field_only_ok[bi] = false;
                            } else {
                                seen_cloning_fields[bi].push(key);
                            }
                        }
                    }
                    handled = true;
                }
                _ => {}
            }
            if !handled {
                op.kind.for_each_use(|v| {
                    let vi = v.0 as usize;
                    if vi < n_values {
                        field_only_ok[vi] = false;
                    }
                });
            }
        }
    }
    (0..n_values)
        .map(|i| {
            if !field_only_ok[i] || plain_use_count[i] == 0 || plain_use_count[i] != total_uses[i] {
                return false;
            }
            is_disjoint_field_aggregate_ty(table, func.values[ValueId(i as u32)].ty)
        })
        .collect()
}

/// Traces a value upward through `Move` and `Field` to its local ownership root, also recording
/// the outermost field index directly projected off `root` (if any) for disjoint-field checks.
pub(crate) fn trace_ownership_root(
    func: &Func,
    du: &DefUse,
    fresh: &[bool],
    v: ValueId,
) -> (ValueId, Option<(Option<u32>, u32)>) {
    let mut cur = v;
    let mut top_field: Option<(Option<u32>, u32)> = None;
    for _ in 0..16 {
        match du.def_kind(func, cur) {
            Some(OpKind::Move(src)) if fresh[src.0 as usize] => {
                cur = *src;
            }
            Some(OpKind::Field {
                base,
                variant,
                field,
            }) if fresh[base.0 as usize] => {
                top_field = Some((*variant, *field));
                cur = *base;
            }
            _ => break,
        }
    }
    (cur, top_field)
}

/// Collects all members of `root`'s `Move`/`Field` family, tagged with the outermost field
/// `(variant, field)` projected directly from `root` (`None` means the whole `root`).
pub(crate) fn collect_family(
    func: &Func,
    sites: &[Vec<UseLoc>],
    root: ValueId,
) -> BTreeMap<ValueId, Option<(Option<u32>, u32)>> {
    let mut family: BTreeMap<ValueId, Option<(Option<u32>, u32)>> = BTreeMap::new();
    let mut queue = VecDeque::new();
    family.insert(root, None);
    queue.push_back((root, None));

    while let Some((val, top_field)) = queue.pop_front() {
        for &loc in &sites[val.0 as usize] {
            let UseLoc::Op(bb, oi) = loc else {
                continue;
            };
            let Some(op) = func.blocks[bb].op(oi) else {
                continue;
            };
            let Some(res) = op.result else {
                continue;
            };
            let next_tag = match &op.kind {
                OpKind::Move(src) if *src == val => Some(top_field),
                OpKind::Field {
                    base,
                    variant,
                    field,
                } if *base == val => Some(top_field.or(Some((*variant, *field)))),
                _ => None,
            };
            if let Some(tag) = next_tag {
                if let std::collections::btree_map::Entry::Vacant(slot) = family.entry(res) {
                    slot.insert(tag);
                    queue.push_back((res, tag));
                }
            }
        }
    }
    family
}

/// Whether two top-level field tags on the same `root` could overlap.
pub(crate) fn field_tags_overlap(
    a: Option<(Option<u32>, u32)>,
    b: Option<(Option<u32>, u32)>,
) -> bool {
    match (a, b) {
        (Some(fa), Some(fb)) => fa == fb,
        _ => true,
    }
}

/// Whether `op` could mutate memory or move `src`, acting as a barrier against forwarding a
/// read-only/copy-only `Copy(src)` past `op`.
pub(crate) fn is_copy_forward_barrier(op: &Op, src: ValueId) -> bool {
    if matches!(op.kind, OpKind::Move(v) if v == src) {
        return true;
    }
    matches!(op_purity(&op.kind), Purity::Effect)
        && !matches!(
            op.kind,
            OpKind::Assert { .. }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
        )
}

/// Verifies that every CFG path from `(def_block, def_idx)` to every site in `barrier_sites` is
/// dominated by `def_block` and free of [`is_copy_forward_barrier`] ops for `src`.
///
/// Returns `Some(None)` on the same-block fast path, `Some(Some(reach_end))` on the cross-block
/// path (where `reach_end[b]` marks blocks whose end can reach at least one barrier site without
/// passing through `def_block`), or `None` if any path hits a barrier or fails dominance.
pub(crate) fn check_barrier_free_from(
    func: &Func,
    cfg: &Cfg,
    def_block: RBlockId,
    def_idx: usize,
    src: ValueId,
    barrier_sites: &[(RBlockId, usize)],
) -> Option<Option<Vec<bool>>> {
    let is_barrier = |op: &Op| is_copy_forward_barrier(op, src);

    if barrier_sites.iter().all(|&(ub, _)| ub == def_block) {
        let plain_len = func.blocks[def_block].plain_ops.len();
        let mut max_ui = def_idx;
        for &(_, ui) in barrier_sites {
            if ui <= def_idx || ui >= plain_len {
                return None;
            }
            max_ui = max_ui.max(ui);
        }
        if func.blocks[def_block].plain_ops[def_idx + 1..max_ui]
            .iter()
            .any(is_barrier)
        {
            return None;
        }
        return Some(None);
    }

    let doms = &cfg.doms;
    if !doms.is_reachable(def_block) {
        return None;
    }

    let n_blocks = func.blocks.len();
    let mut reach_end = vec![false; n_blocks];
    let mut reach_start = vec![false; n_blocks];
    let mut worklist: Vec<RBlockId> = Vec::new();

    for &(ub, ui) in barrier_sites {
        if !doms.is_reachable(ub) || ui >= func.blocks[ub].plain_ops.len() {
            return None;
        }
        if ub == def_block {
            if ui <= def_idx {
                return None;
            }
            if func.blocks[def_block].plain_ops[def_idx + 1..ui]
                .iter()
                .any(is_barrier)
            {
                return None;
            }
        } else {
            if !doms.dominates(def_block, ub) {
                return None;
            }
            if func.blocks[ub].plain_ops[..ui].iter().any(is_barrier) {
                return None;
            }
            if !reach_start[ub.0 as usize] {
                reach_start[ub.0 as usize] = true;
                worklist.push(ub);
            }
        }
    }

    while let Some(b) = worklist.pop() {
        for pred in cfg.reachable_preds(b) {
            let p_idx = pred.0 as usize;
            if reach_end[p_idx] {
                continue;
            }
            reach_end[p_idx] = true;
            if pred == def_block {
                if func.blocks[def_block]
                    .all_ops()
                    .skip(def_idx + 1)
                    .any(is_barrier)
                {
                    return None;
                }
            } else {
                if func.blocks[pred].all_ops().any(is_barrier) {
                    return None;
                }
                if !reach_start[p_idx] {
                    reach_start[p_idx] = true;
                    worklist.push(pred);
                }
            }
        }
    }

    Some(Some(reach_end))
}

/// Rewrites redundant single-use same-block `OpKind::Copy(v1)` into `OpKind::Move(v1)` when `v1`
/// is a provably fresh, uniquely-owned value (including disjoint field projections and fresh-owned
/// merge phis), and forwards read-only / copy-only `Copy(src)` uses (both same-block and dominated
/// cross-block when `src` is provably unmodified and unmoved between the `Copy` and every use).
pub(crate) fn elide_same_block_fresh_and_readonly_copies(
    func: &mut Func,
    table: &TypeTable,
    cfg: &mut CfgCache,
) -> bool {
    if !has_any_clone_copy(func, table) {
        return false;
    }

    let cfg_ref = cfg.get(func);
    let n_values = func.values.len();
    let n_blocks = func.blocks.len();
    let mut total_uses = vec![0usize; n_values];
    for block in &func.blocks {
        block.for_each_use(|v| {
            if let Some(slot) = total_uses.get_mut(v.0 as usize) {
                *slot += 1;
            }
        });
    }

    // Precompute incoming `(pred_block, edge_args)` for reachable blocks so fresh-owned values can
    // propagate across non-loop block-parameter merges.
    let mut incoming_edges: Vec<Vec<(RBlockId, Vec<ValueId>)>> = vec![Vec::new(); n_blocks];
    for &bb in &cfg_ref.doms.rpo {
        for (target, args) in func.blocks[bb].term.edges() {
            let ti = target.0 as usize;
            if ti < n_blocks && !args.is_empty() {
                incoming_edges[ti].push((bb, args.to_vec()));
            }
        }
    }

    let disjoint_field_ok = compute_disjoint_field_ok(func, table, &total_uses);

    let mut changed = false;
    let mut fresh_owned = vec![false; n_values];
    // For every `fresh_owned[v]`, `origin_block[v] = Some(b_orig)` records the CFG block where `v`
    // is uniquely fresh-owned (same-block consumption).
    let mut origin_block: Vec<Option<RBlockId>> = vec![None; n_values];

    // Seed `RTerm::Invoke { op: Call(..), normal: (n_blk, _) }` results into `n_blk` when `n_blk`
    // is a private non-entry continuation (`preds == [b_id]` and `normal != unwind`), so a
    // single-use `Copy(call_res)` in the immediate normal continuation behaves like a same-block
    // `Call`.
    for (b_id, block) in func.blocks.iter_enumerated() {
        if let RTerm::Invoke { op, normal, unwind } = &block.term {
            let n_blk = normal.block;
            let u_blk = unwind.block;
            if n_blk.0 != 0
                && n_blk != b_id
                && n_blk != u_blk
                && cfg_ref.doms.preds.get(n_blk).map(Vec::as_slice) == Some(&[b_id])
            {
                if let Some(res) = op.result {
                    let res_def = func.values[res];
                    if res_def.carrier == Carrier::Baseline
                        && is_fresh_owned_call_kind(&op.kind, res_def.ty, table)
                    {
                        origin_block[res.0 as usize] = Some(n_blk);
                        fresh_owned[res.0 as usize] = true;
                    }
                }
            }
        }
    }

    let is_unique_fresh_in_block = |v: ValueId,
                                    b_use: RBlockId,
                                    total_uses: &[usize],
                                    fresh_owned: &[bool],
                                    origin_block: &[Option<RBlockId>]|
     -> bool {
        let vi = v.0 as usize;
        total_uses.get(vi).copied() == Some(1)
            && fresh_owned.get(vi).copied().unwrap_or(false)
            && origin_block.get(vi).copied().flatten() == Some(b_use)
    };

    for &bb in &cfg_ref.doms.rpo {
        let b_idx = bb.0 as usize;
        if b_idx > 0 && !incoming_edges[b_idx].is_empty() {
            let params: Vec<ValueId> = func.blocks[bb].params.clone();
            for (pos, param) in params.into_iter().enumerate() {
                if func.values[param].carrier != Carrier::Baseline {
                    continue;
                }
                let all_incoming_fresh = incoming_edges[b_idx].iter().all(|(pred_bb, args)| {
                    let Some(&arg) = args.get(pos) else {
                        return false;
                    };
                    arg != param
                        && is_unique_fresh_in_block(
                            arg,
                            *pred_bb,
                            &total_uses,
                            &fresh_owned,
                            &origin_block,
                        )
                });
                if all_incoming_fresh {
                    fresh_owned[param.0 as usize] = true;
                    origin_block[param.0 as usize] = Some(bb);
                }
            }
        }
        let block = &mut func.blocks[bb];
        for op in &mut block.plain_ops {
            let Some(res) = op.result else {
                continue;
            };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline {
                continue;
            }
            match &op.kind {
                OpKind::Copy(v1) => {
                    let v1_val = *v1;
                    let v1_def = func.values[v1_val];
                    let can_elide = table.needs_clone(res_def.ty)
                        && v1_def.ty == res_def.ty
                        && v1_def.carrier == Carrier::Baseline
                        && is_unique_fresh_in_block(
                            v1_val,
                            bb,
                            &total_uses,
                            &fresh_owned,
                            &origin_block,
                        );
                    if can_elide {
                        op.kind = OpKind::Move(v1_val);
                        changed = true;
                    }
                    // Either as a fresh `Copy` or a `Move` of an unaliased fresh value, `res` is fresh.
                    fresh_owned[res.0 as usize] = true;
                    origin_block[res.0 as usize] = Some(bb);
                }
                OpKind::Move(v1) => {
                    if is_unique_fresh_in_block(*v1, bb, &total_uses, &fresh_owned, &origin_block) {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(bb);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: v1,
                    ..
                } => {
                    if is_unique_fresh_in_block(*v1, bb, &total_uses, &fresh_owned, &origin_block) {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(bb);
                    }
                }
                OpKind::Field { base, .. } => {
                    let bi = base.0 as usize;
                    if disjoint_field_ok.get(bi).copied().unwrap_or(false)
                        && fresh_owned.get(bi).copied().unwrap_or(false)
                        && origin_block.get(bi).copied().flatten() == Some(bb)
                    {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(bb);
                    }
                }
                OpKind::Repeat { v: elem, .. } => {
                    let elem_ty = func.values[*elem].ty;
                    if !table.needs_clone(elem_ty) || table.is_zst(elem_ty) {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(bb);
                    }
                }
                OpKind::Aggregate {
                    active_field: None,
                    fields,
                    ..
                } => {
                    let all_fields_fresh = fields.iter().all(|f| {
                        let f_ty = func.values[*f].ty;
                        if !table.needs_clone(f_ty) || table.is_zst(f_ty) {
                            return true;
                        }
                        func.values[*f].carrier == Carrier::Baseline
                            && is_unique_fresh_in_block(
                                *f,
                                bb,
                                &total_uses,
                                &fresh_owned,
                                &origin_block,
                            )
                    });
                    if all_fields_fresh {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(bb);
                    }
                }
                OpKind::Call { .. } if is_fresh_owned_call_kind(&op.kind, res_def.ty, table) => {
                    fresh_owned[res.0 as usize] = true;
                    origin_block[res.0 as usize] = Some(bb);
                }
                _ => {}
            }
        }
    }

    if forward_readonly_copies(func, table, cfg_ref, &mut total_uses) {
        changed = true;
    }
    changed
}

/// Second pass of [`elide_same_block_fresh_and_readonly_copies`]: read-only & copy-forwarding
/// non-mutated `Copy(src)` forwarding (same-block and dominated cross-block).
fn forward_readonly_copies(
    func: &mut Func,
    table: &TypeTable,
    cfg: &Cfg,
    total_uses: &mut [usize],
) -> bool {
    let n_values = func.values.len();
    let n_blocks = func.blocks.len();
    let mut changed = false;

    // Collect exact plain-op use locations per value; any use in a terminator or `Invoke::op` is
    // excluded from `plain_uses` so `plain_uses[v].len() < total_uses[v]` immediately disqualifies
    // `v`. Because Pass 2 only mutates `op.kind` in place, `(RBlockId, usize)` coordinates stay
    // stable across all rewrites.
    let mut plain_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); n_values];
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            op.kind.for_each_use(|v| {
                if let Some(list) = plain_uses.get_mut(v.0 as usize) {
                    list.push((block_id, op_idx));
                }
            });
        }
    }

    for b_idx in 0..n_blocks {
        let def_block = RBlockId(b_idx as u32);
        let len = func.blocks[def_block].plain_ops.len();
        for def_idx in 0..len {
            let (res, src) = match (
                func.blocks[def_block].plain_ops[def_idx].result,
                &func.blocks[def_block].plain_ops[def_idx].kind,
            ) {
                (Some(res), OpKind::Copy(src)) => (res, *src),
                _ => continue,
            };
            let res_def = func.values[res];
            let src_def = func.values[src];
            if res_def.carrier != Carrier::Baseline
                || src_def.carrier != Carrier::Baseline
                || res_def.ty != src_def.ty
                || !table.needs_clone(res_def.ty)
            {
                continue;
            }
            let expected_uses = total_uses.get(res.0 as usize).copied().unwrap_or(0);
            if expected_uses == 0 || plain_uses[res.0 as usize].len() != expected_uses {
                continue;
            }

            let Some(plan) = analyze_copy_forward(
                func,
                table,
                cfg,
                def_block,
                def_idx,
                res,
                src,
                total_uses,
                &plain_uses,
            ) else {
                continue;
            };

            let direct_sites = plain_uses[res.0 as usize].clone();
            for &(ub, ui) in &direct_sites {
                let op = &mut func.blocks[ub].plain_ops[ui];
                match &mut op.kind {
                    OpKind::Discriminant(v) if *v == res => *v = src,
                    OpKind::Field { base, .. } if *base == res => *base = src,
                    OpKind::Copy(v) if *v == res => *v = src,
                    OpKind::Move(v) if *v == res && plan.rewrite_move => {
                        op.kind = OpKind::Copy(src);
                    }
                    _ => {}
                }
            }
            plain_uses[res.0 as usize].clear();
            plain_uses[src.0 as usize].extend(direct_sites);
            total_uses[res.0 as usize] = 0;
            total_uses[src.0 as usize] = total_uses[src.0 as usize].saturating_add(expected_uses);
            changed = true;
        }
    }
    changed
}

struct CopyForwardPlan {
    rewrite_move: bool,
}

#[expect(
    clippy::too_many_arguments,
    reason = "copy forwarding analysis takes precomputed use tables and CFG"
)]
fn analyze_copy_forward(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    def_block: RBlockId,
    def_idx: usize,
    res: ValueId,
    src: ValueId,
    total_uses: &[usize],
    plain_uses: &[Vec<(RBlockId, usize)>],
) -> Option<CopyForwardPlan> {
    let mut barrier_sites: Vec<(RBlockId, usize)> = Vec::new();
    let mut derived_fields: Vec<ValueId> = Vec::new();
    let mut seen_derived: BTreeSet<ValueId> = BTreeSet::new();
    let mut move_site: Option<(RBlockId, usize)> = None;

    for &(ub, ui) in &plain_uses[res.0 as usize] {
        let op = &func.blocks[ub].plain_ops[ui];
        match &op.kind {
            OpKind::Discriminant(v) if *v == res => {
                barrier_sites.push((ub, ui));
            }
            OpKind::Copy(v) if *v == res => {
                barrier_sites.push((ub, ui));
            }
            OpKind::Move(v) if *v == res => {
                if move_site.is_some() {
                    return None;
                }
                move_site = Some((ub, ui));
                barrier_sites.push((ub, ui));
            }
            OpKind::Field { base, .. } if *base == res => {
                barrier_sites.push((ub, ui));
                let r = op.result?;
                if table.needs_clone(func.values[r].ty) && seen_derived.insert(r) {
                    derived_fields.push(r);
                }
            }
            _ => return None,
        }
    }

    // Keep `Move(res) -> Copy(src)` mutually exclusive with derived cloning `Field(res)` chains.
    if move_site.is_some() && !derived_fields.is_empty() {
        return None;
    }

    // Case 2B: any cloning `Field(res)` (and transitive cloning `Field`s) must be strictly
    // read-only or `Copy`-only, and every use of those derived fields must also be barrier-free
    // from `(def_block, def_idx)` so `src` cannot be mutated before a derived field is inspected.
    let mut derived_idx = 0usize;
    while derived_idx < derived_fields.len() {
        let fv = derived_fields[derived_idx];
        derived_idx += 1;
        let expected = total_uses.get(fv.0 as usize).copied().unwrap_or(0);
        if plain_uses[fv.0 as usize].len() != expected {
            return None;
        }
        for &(ub, ui) in &plain_uses[fv.0 as usize] {
            let op = &func.blocks[ub].plain_ops[ui];
            match &op.kind {
                OpKind::Discriminant(v) if *v == fv => {
                    barrier_sites.push((ub, ui));
                }
                OpKind::Copy(v) if *v == fv => {
                    barrier_sites.push((ub, ui));
                }
                OpKind::Field { base, .. } if *base == fv => {
                    barrier_sites.push((ub, ui));
                    let r = op.result?;
                    if table.needs_clone(func.values[r].ty) && seen_derived.insert(r) {
                        derived_fields.push(r);
                    }
                }
                _ => return None,
            }
        }
    }

    let reach_end = check_barrier_free_from(func, cfg, def_block, def_idx, src, &barrier_sites)?;

    // Never sink `Move(res) -> Copy(src)` into a loop nested below `def_block`.
    if let (Some((move_block, _)), Some(reach_end)) = (move_site, reach_end) {
        if move_block != def_block && reach_end[move_block.0 as usize] {
            return None;
        }
    }

    Some(CopyForwardPlan {
        rewrite_move: move_site.is_some(),
    })
}
