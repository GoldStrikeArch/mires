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
            | OpKind::VtableEq { .. }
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

const MAX_FRESH_OWNED_DEPTH: u8 = 16;

/// Intrinsic fresh-owned height of a `TypeId` independent of starting query depth.
///
/// `Fresh { max_subdepth }` means the type's entire reachable subgraph is acyclic and valid, with
/// maximum root-to-node path length `max_subdepth <= 16`; it is fresh at recursion depth `d` iff
/// `d + max_subdepth <= 16`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FreshHeight {
    NotFresh,
    Fresh { max_subdepth: u8 },
}

impl FreshHeight {
    const fn is_fresh_at_depth(self, depth: u8) -> bool {
        match self {
            Self::NotFresh => false,
            Self::Fresh { max_subdepth } => {
                depth.saturating_add(max_subdepth) <= MAX_FRESH_OWNED_DEPTH
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FreshCacheEntry {
    Visiting,
    Cached(FreshHeight),
}

enum FreshChildCursor<'a> {
    Single(Option<TypeId>),
    Slice(&'a [TypeId]),
    StructFields(&'a [mires_object::jir::types::FieldDescriptor]),
    EnumVariants {
        variants: &'a [mires_object::jir::types::VariantDescriptor],
        variant_idx: usize,
        field_idx: usize,
    },
}

impl FreshChildCursor<'_> {
    fn next_child(&mut self) -> Option<TypeId> {
        match self {
            Self::Single(slot) => slot.take(),
            Self::Slice(slice) => {
                let (&first, rest) = slice.split_first()?;
                *slice = rest;
                Some(first)
            }
            Self::StructFields(fields) => {
                let (first, rest) = fields.split_first()?;
                *fields = rest;
                Some(first.ty)
            }
            Self::EnumVariants {
                variants,
                variant_idx,
                field_idx,
            } => {
                while let Some(variant) = variants.get(*variant_idx) {
                    if let Some(field) = variant.fields.as_slice().get(*field_idx) {
                        *field_idx += 1;
                        return Some(field.ty);
                    }
                    *variant_idx += 1;
                    *field_idx = 0;
                }
                None
            }
        }
    }
}

enum FreshNode<'a> {
    Immediate(FreshHeight),
    Children(FreshChildCursor<'a>),
}

fn classify_fresh_node(table: &TypeTable, ty: TypeId) -> FreshNode<'_> {
    let Some(desc) = table.get(ty) else {
        return FreshNode::Immediate(FreshHeight::NotFresh);
    };
    if !desc.layout.is_sized()
        || desc.boundary() != PinnedBoundary::None
        || desc.js.crosses_transparent_union
    {
        return FreshNode::Immediate(FreshHeight::NotFresh);
    }
    if desc.layout.is_zst() {
        return FreshNode::Immediate(FreshHeight::Fresh { max_subdepth: 0 });
    }
    if let Some(inner) = desc.js.transparent {
        // Reject transparent wrappers over cloning aggregates (`UnsafeCell<Aggregate>`, etc.);
        // allow transparent scalar wrappers (`NonZeroU32`, `Wrapping<u32>`).
        if desc.js.needs_clone {
            return FreshNode::Immediate(FreshHeight::NotFresh);
        }
        return FreshNode::Children(FreshChildCursor::Single(Some(inner.ty)));
    }
    match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. } => FreshNode::Immediate(FreshHeight::Fresh { max_subdepth: 0 }),
        TypeKind::Pattern(base) => FreshNode::Children(FreshChildCursor::Single(Some(*base))),
        TypeKind::Tuple(elems) => FreshNode::Children(FreshChildCursor::Slice(elems)),
        TypeKind::Array { element, .. } => {
            FreshNode::Children(FreshChildCursor::Single(Some(*element)))
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => FreshNode::Children(FreshChildCursor::StructFields(fields.as_slice())),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => FreshNode::Children(FreshChildCursor::EnumVariants {
            variants: variants.as_slice(),
            variant_idx: 0,
            field_idx: 0,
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
        | TypeKind::Str => FreshNode::Immediate(FreshHeight::NotFresh),
    }
}

/// Exact `O(|V| + |E|)` memoization cache for fresh-owned call-result type queries.
///
/// Computes each `TypeId`'s intrinsic [`FreshHeight`] once using an iterative 3-state
/// (`Visiting` / `Cached`) postorder walk without backtracking.
#[derive(Default)]
pub(crate) struct FreshOwnedTypeCache {
    entries: HashMap<TypeId, FreshCacheEntry>,
}

impl FreshOwnedTypeCache {
    fn height(&mut self, table: &TypeTable, root: TypeId) -> FreshHeight {
        if !self.entries.is_empty() {
            if let Some(entry) = self.entries.get(&root).copied() {
                return match entry {
                    FreshCacheEntry::Cached(h) => h,
                    FreshCacheEntry::Visiting => FreshHeight::NotFresh,
                };
            }
        }
        struct Frame<'a> {
            ty: TypeId,
            cursor: FreshChildCursor<'a>,
            max_subdepth: u8,
        }
        let cursor = match classify_fresh_node(table, root) {
            FreshNode::Immediate(h) => {
                return h;
            }
            FreshNode::Children(cursor) => cursor,
        };
        self.entries.insert(root, FreshCacheEntry::Visiting);
        let mut stack = vec![Frame {
            ty: root,
            cursor,
            max_subdepth: 0,
        }];

        while let Some(top) = stack.last_mut() {
            if let Some(child) = top.cursor.next_child() {
                match self.entries.get(&child).copied() {
                    Some(FreshCacheEntry::Cached(FreshHeight::Fresh { max_subdepth: ch }))
                        if ch < MAX_FRESH_OWNED_DEPTH =>
                    {
                        top.max_subdepth = top.max_subdepth.max(ch + 1);
                    }
                    Some(FreshCacheEntry::Cached(_)) | Some(FreshCacheEntry::Visiting) => {
                        // Any `NotFresh`, height-16 child, or active cycle disqualifies every
                        // conjunctive ancestor currently on the stack.
                        for frame in stack.drain(..) {
                            self.entries
                                .insert(frame.ty, FreshCacheEntry::Cached(FreshHeight::NotFresh));
                        }
                        return FreshHeight::NotFresh;
                    }
                    None => match classify_fresh_node(table, child) {
                        FreshNode::Immediate(FreshHeight::Fresh { max_subdepth: ch }) => {
                            self.entries.insert(
                                child,
                                FreshCacheEntry::Cached(FreshHeight::Fresh { max_subdepth: ch }),
                            );
                            if ch < MAX_FRESH_OWNED_DEPTH {
                                top.max_subdepth = top.max_subdepth.max(ch + 1);
                            } else {
                                for frame in stack.drain(..) {
                                    self.entries.insert(
                                        frame.ty,
                                        FreshCacheEntry::Cached(FreshHeight::NotFresh),
                                    );
                                }
                                return FreshHeight::NotFresh;
                            }
                        }
                        FreshNode::Immediate(FreshHeight::NotFresh) => {
                            self.entries
                                .insert(child, FreshCacheEntry::Cached(FreshHeight::NotFresh));
                            for frame in stack.drain(..) {
                                self.entries.insert(
                                    frame.ty,
                                    FreshCacheEntry::Cached(FreshHeight::NotFresh),
                                );
                            }
                            return FreshHeight::NotFresh;
                        }
                        FreshNode::Children(child_cursor) => {
                            self.entries.insert(child, FreshCacheEntry::Visiting);
                            stack.push(Frame {
                                ty: child,
                                cursor: child_cursor,
                                max_subdepth: 0,
                            });
                        }
                    },
                }
            } else {
                let done = stack.pop().expect("invariant: stack non-empty");
                let h = FreshHeight::Fresh {
                    max_subdepth: done.max_subdepth,
                };
                self.entries.insert(done.ty, FreshCacheEntry::Cached(h));
                if let Some(parent) = stack.last_mut() {
                    if done.max_subdepth < MAX_FRESH_OWNED_DEPTH {
                        parent.max_subdepth = parent.max_subdepth.max(done.max_subdepth + 1);
                    } else {
                        for frame in stack.drain(..) {
                            self.entries
                                .insert(frame.ty, FreshCacheEntry::Cached(FreshHeight::NotFresh));
                        }
                        return FreshHeight::NotFresh;
                    }
                } else {
                    return h;
                }
            }
        }
        FreshHeight::NotFresh
    }

    pub(crate) fn is_fresh_at_depth(&mut self, table: &TypeTable, ty: TypeId, depth: u8) -> bool {
        self.height(table, ty).is_fresh_at_depth(depth)
    }

    pub(crate) fn is_fresh_owned_call_result_ty(&mut self, table: &TypeTable, ty: TypeId) -> bool {
        self.is_fresh_at_depth(table, ty, 0)
    }

    pub(crate) fn is_fresh_owned_call_kind(
        &mut self,
        kind: &OpKind,
        res_ty: TypeId,
        table: &TypeTable,
    ) -> bool {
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
            && self.is_fresh_owned_call_result_ty(table, res_ty)
    }
}

/// Whether a by-value Rust call result of type `ty` is guaranteed to be a freshly owned value with
/// no interior references, raw pointers, unions, or transparent cloning wrappers (`UnsafeCell<T>`).
#[cfg(test)]
pub(crate) fn is_fresh_owned_call_result_ty(table: &TypeTable, ty: TypeId) -> bool {
    FreshOwnedTypeCache::default().is_fresh_owned_call_result_ty(table, ty)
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

/// Variant of [`elide_same_block_fresh_and_readonly_copies`] reusing a caller-supplied
/// [`FreshOwnedTypeCache`] across optimizer rounds.
pub(crate) fn elide_same_block_fresh_and_readonly_copies_with_cache(
    func: &mut Func,
    table: &TypeTable,
    cfg: &mut CfgCache,
    fresh_types: &mut FreshOwnedTypeCache,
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
                    let ri = res.0 as usize;
                    let res_def = func.values[res];
                    if res_def.carrier == Carrier::Baseline
                        && (total_uses.get(ri).copied() == Some(1)
                            || disjoint_field_ok.get(ri).copied().unwrap_or(false))
                        && fresh_types.is_fresh_owned_call_kind(&op.kind, res_def.ty, table)
                    {
                        origin_block[ri] = Some(n_blk);
                        fresh_owned[ri] = true;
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
                OpKind::Call { .. }
                    if (total_uses.get(res.0 as usize).copied() == Some(1)
                        || disjoint_field_ok
                            .get(res.0 as usize)
                            .copied()
                            .unwrap_or(false))
                        && fresh_types.is_fresh_owned_call_kind(&op.kind, res_def.ty, table) =>
                {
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
                CopyForwardSite {
                    def_block,
                    def_idx,
                    res,
                    src,
                },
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

#[derive(Clone, Copy)]
struct CopyForwardSite {
    def_block: RBlockId,
    def_idx: usize,
    res: ValueId,
    src: ValueId,
}

fn analyze_copy_forward(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    site: CopyForwardSite,
    total_uses: &[usize],
    plain_uses: &[Vec<(RBlockId, usize)>],
) -> Option<CopyForwardPlan> {
    let CopyForwardSite {
        def_block,
        def_idx,
        res,
        src,
    } = site;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::StrId;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, StructMeta, TransparentField, TypeDescriptor, VariantDescriptor,
    };

    fn ref_unmemoized_dfs(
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
            if desc.js.needs_clone {
                return false;
            }
            return ref_unmemoized_dfs(table, inner.ty, depth + 1, seen);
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
            TypeKind::Pattern(base) => ref_unmemoized_dfs(table, *base, depth + 1, seen),
            TypeKind::Tuple(elems) => elems
                .iter()
                .all(|&e| ref_unmemoized_dfs(table, e, depth + 1, seen)),
            TypeKind::Array { element, .. } => ref_unmemoized_dfs(table, *element, depth + 1, seen),
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => fields
                .iter()
                .all(|f| ref_unmemoized_dfs(table, f.ty, depth + 1, seen)),
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => variants.iter().all(|v| {
                v.fields
                    .iter()
                    .all(|f| ref_unmemoized_dfs(table, f.ty, depth + 1, seen))
            }),
            _ => false,
        };
        seen.remove(&ty);
        ok
    }

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts::plain(id)
    }

    fn sized(bytes: u64) -> LayoutFacts {
        LayoutFacts::sized(bytes, NonZeroU64::MIN)
    }

    fn field(ty: TypeId) -> FieldDescriptor {
        FieldDescriptor {
            key: FieldKey::Index(0),
            ty,
            offset: 0,
        }
    }

    fn def_id(h: u64) -> DefinitionId {
        DefinitionId {
            crate_id: 0,
            local_hash: h,
        }
    }

    fn struct_desc(id: TypeId, fields: Vec<TypeId>, size: u64) -> TypeDescriptor {
        let mut js = base_js(id);
        js.needs_clone = size > 0;
        js.is_indirect = size > 0;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(id.0 as u64),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: fields.into_iter().map(field).collect(),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(size),
            js,
        }
    }

    fn enum_desc(id: TypeId, variants: Vec<Vec<TypeId>>) -> TypeDescriptor {
        let mut js = base_js(id);
        js.needs_clone = true;
        js.is_indirect = true;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(id.0 as u64),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: variants
                        .into_iter()
                        .enumerate()
                        .map(|(i, fs)| VariantDescriptor {
                            name: StrId(i as u32),
                            fields: fs.into_iter().map(field).collect(),
                            logical_discr: i as i128,
                        })
                        .collect(),
                    tag_layout: EnumTagLayout::default(),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: sized(8),
            js,
        }
    }

    #[test]
    fn fresh_owned_cache_matches_unmemoized_dfs_on_recursive_and_deep_enums() {
        let mut table = TypeTable::new();
        let mut all_ids = Vec::new();
        let mut add = |desc: TypeDescriptor| -> TypeId {
            let id = desc.id;
            table.insert(desc);
            all_ids.push(id);
            id
        };

        // 1. Primitives & ZST
        let u32_ty = add(TypeDescriptor {
            id: TypeId(1),
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: base_js(TypeId(1)),
        });
        let ref_u32 = add(TypeDescriptor {
            id: TypeId(2),
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: false,
            },
            layout: sized(8),
            js: base_js(TypeId(2)),
        });
        let raw_u32 = add(TypeDescriptor {
            id: TypeId(3),
            name: None,
            kind: TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: true,
            },
            layout: sized(8),
            js: base_js(TypeId(3)),
        });
        let zst_holding_ref = add(struct_desc(TypeId(4), vec![ref_u32], 0));

        // 2. Transparent wrappers: NonZeroU32 (fresh) vs UnsafeCell<Struct> (not fresh) vs transparent union
        let mut nz_js = base_js(TypeId(5));
        nz_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: u32_ty,
        });
        let nonzero_u32 = add(TypeDescriptor {
            id: TypeId(5),
            name: None,
            kind: TypeKind::Adt {
                def: def_id(5),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![field(u32_ty)]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4),
            js: nz_js,
        });
        let pair_u32 = add(struct_desc(TypeId(6), vec![u32_ty, nonzero_u32], 8));
        let mut unsafe_cell_js = base_js(TypeId(7));
        unsafe_cell_js.needs_clone = true;
        unsafe_cell_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: pair_u32,
        });
        let unsafe_cell_pair = add(TypeDescriptor {
            id: TypeId(7),
            name: None,
            kind: TypeKind::Adt {
                def: def_id(7),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![field(pair_u32)]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8),
            js: unsafe_cell_js,
        });
        let union_ty = add(TypeDescriptor {
            id: TypeId(8),
            name: None,
            kind: TypeKind::Adt {
                def: def_id(8),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: StrId(0),
                    fields: IndexVec::from(vec![field(u32_ty)]),
                    opaque: false,
                },
            },
            layout: sized(4),
            js: base_js(TypeId(8)),
        });
        let mut cross_union_js = base_js(TypeId(9));
        cross_union_js.crosses_transparent_union = true;
        let cross_union_ty = add(TypeDescriptor {
            id: TypeId(9),
            name: None,
            kind: TypeKind::Tuple(vec![u32_ty]),
            layout: sized(4),
            js: cross_union_js,
        });
        let fieldless_enum = add(enum_desc(TypeId(10), vec![vec![], vec![]]));

        // 3. Deep nesting chain of length 19 (depths 15, 16, 17, 18, 19 from u32_ty).
        let mut chain = vec![u32_ty];
        for step in 1..=19u128 {
            let id = TypeId(100 + step);
            let prev = *chain.last().unwrap();
            let desc = if step % 3 == 0 {
                enum_desc(id, vec![vec![], vec![prev]])
            } else {
                struct_desc(id, vec![prev], 8)
            };
            chain.push(add(desc));
        }

        // 4. Diamond DAGs combining shallow + deep arms (`depth 15`, `depth 16`, `depth 17`).
        let diamond_15 = add(struct_desc(TypeId(200), vec![u32_ty, chain[14]], 16));
        let diamond_16 = add(struct_desc(TypeId(201), vec![u32_ty, chain[15]], 16));
        let diamond_17 = add(struct_desc(TypeId(202), vec![u32_ty, chain[16]], 16));

        // 5. Recursive / cyclic types:
        //    - Direct self-cycle `Node -> Node`
        //    - Mutual cycle `Expr -> Stmt -> Expr` (with fresh sibling arms)
        //    - Box/Vec-like enum holding a raw pointer alongside recursive enum
        //    - Transparent cycle `TransCycleA -> TransCycleB -> TransCycleA`
        let self_cycle = TypeId(300);
        add(enum_desc(self_cycle, vec![vec![u32_ty], vec![self_cycle]]));
        let expr_ty = TypeId(301);
        let stmt_ty = TypeId(302);
        add(enum_desc(
            expr_ty,
            vec![vec![u32_ty], vec![pair_u32, stmt_ty]],
        ));
        add(enum_desc(stmt_ty, vec![vec![nonzero_u32], vec![expr_ty]]));
        let box_vec_enum = add(enum_desc(
            TypeId(303),
            vec![vec![u32_ty], vec![raw_u32, u32_ty]],
        ));
        let trans_a = TypeId(304);
        let trans_b = TypeId(305);
        let mut trans_a_js = base_js(trans_a);
        trans_a_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: trans_b,
        });
        add(TypeDescriptor {
            id: trans_a,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(304),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![field(trans_b)]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4),
            js: trans_a_js,
        });
        add(struct_desc(trans_b, vec![trans_a], 4));

        // Spot-check key semantic expectations directly.
        assert!(is_fresh_owned_call_result_ty(&table, zst_holding_ref));
        assert!(is_fresh_owned_call_result_ty(&table, nonzero_u32));
        assert!(is_fresh_owned_call_result_ty(&table, pair_u32));
        assert!(is_fresh_owned_call_result_ty(&table, fieldless_enum));
        assert!(!is_fresh_owned_call_result_ty(&table, unsafe_cell_pair));
        assert!(!is_fresh_owned_call_result_ty(&table, union_ty));
        assert!(!is_fresh_owned_call_result_ty(&table, cross_union_ty));
        assert!(is_fresh_owned_call_result_ty(&table, chain[15]));
        assert!(is_fresh_owned_call_result_ty(&table, chain[16]));
        assert!(!is_fresh_owned_call_result_ty(&table, chain[17]));
        assert!(is_fresh_owned_call_result_ty(&table, diamond_15));
        assert!(is_fresh_owned_call_result_ty(&table, diamond_16));
        assert!(!is_fresh_owned_call_result_ty(&table, diamond_17));
        assert!(!is_fresh_owned_call_result_ty(&table, self_cycle));
        assert!(!is_fresh_owned_call_result_ty(&table, expr_ty));
        assert!(!is_fresh_owned_call_result_ty(&table, stmt_ty));
        assert!(!is_fresh_owned_call_result_ty(&table, box_vec_enum));
        assert!(!is_fresh_owned_call_result_ty(&table, trans_a));
        assert!(!is_fresh_owned_call_result_ty(&table, trans_b));

        // Exhaustively compare warm cache (in BOTH forward and reverse TypeId orders) and cold
        // caches against the reference unmemoized DFS at every starting depth `0..=17`.
        let mut forward_cache = FreshOwnedTypeCache::default();
        let mut reverse_cache = FreshOwnedTypeCache::default();
        for &ty in &all_ids {
            for depth in 0..=17u8 {
                let expected =
                    ref_unmemoized_dfs(&table, ty, usize::from(depth), &mut BTreeSet::new());
                assert_eq!(
                    forward_cache.is_fresh_at_depth(&table, ty, depth),
                    expected,
                    "forward warm cache mismatch on {ty:?} at depth {depth}"
                );
                let mut cold_cache = FreshOwnedTypeCache::default();
                assert_eq!(
                    cold_cache.is_fresh_at_depth(&table, ty, depth),
                    expected,
                    "cold cache mismatch on {ty:?} at depth {depth}"
                );
            }
        }
        for &ty in all_ids.iter().rev() {
            for depth in 0..=17u8 {
                let expected =
                    ref_unmemoized_dfs(&table, ty, usize::from(depth), &mut BTreeSet::new());
                assert_eq!(
                    reverse_cache.is_fresh_at_depth(&table, ty, depth),
                    expected,
                    "reverse warm cache mismatch on {ty:?} at depth {depth}"
                );
            }
        }
    }

    #[test]
    fn check_barrier_free_from_rejects_out_of_bounds_plain_op_index_across_blocks() {
        use crate::jir::origin::OriginId;
        use crate::jir::repr::{BlockTarget, FuncBuilder};
        use crate::jir::semantic::{AbiSignature, ItemId, Signature};

        const O: OriginId = OriginId(0);
        const U32: TypeId = TypeId(1);
        const PAIR: TypeId = TypeId(2);

        let mut b = FuncBuilder::new(
            ItemId {
                definition: def_id(400),
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![PAIR],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let next = b.block();
        let src = b.param(PAIR, O);
        let _copy = b.op(entry, OpKind::Copy(src), PAIR, O);
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(next)));
        let f = b.op(
            next,
            OpKind::Field {
                base: src,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        b.terminate(next, RTerm::Return(Some(f)));
        let func = b.finish();
        let cfg = Cfg::of(&func);

        // `ui == plain_ops.len()` (an Invoke/terminator slot, not a plain op) MUST be rejected.
        let invoke_slot = func.blocks[next].plain_ops.len();
        assert!(
            check_barrier_free_from(&func, &cfg, entry, 0, src, &[(next, invoke_slot)]).is_none(),
            "barrier site at ui == plain_ops.len() must fail closed"
        );
        // Valid in-range plain op index `0` in `next` succeeds.
        assert!(
            check_barrier_free_from(&func, &cfg, entry, 0, src, &[(next, 0)]).is_some(),
            "valid in-range barrier site must succeed"
        );
    }

    #[test]
    fn readonly_copy_forwarding_skips_scalar_fields_at_depth_one_and_depth_two() {
        use crate::jir::origin::OriginId;
        use crate::jir::repr::FuncBuilder;
        use crate::jir::semantic::{AbiSignature, ItemId, Signature};
        use mires_object::jir::types::IntFacts;

        const O: OriginId = OriginId(0);
        const U32: TypeId = TypeId(1);
        const INNER: TypeId = TypeId(2);
        const OUTER: TypeId = TypeId(3);

        let mut table = TypeTable::new();
        let mut u32_js = base_js(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: u32_js,
        });
        table.insert(struct_desc(INNER, vec![U32], 4));
        table.insert(struct_desc(OUTER, vec![INNER], 4));

        // 1. Depth-1 scalar field: `c = Copy(src_inner); x = Field(c, 0): u32; return x`.
        //    `needs_clone(U32) == false`, so `x` must NOT be added to `derived_fields` (whose
        //    terminator use in `Return(Some(x))` would reject copy forwarding!).
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(401),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![INNER],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let src = b.param(INNER, O);
            let copy = b.op(entry, OpKind::Copy(src), INNER, O);
            let x = b.op(
                entry,
                OpKind::Field {
                    base: copy,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(x)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(
                elide_same_block_fresh_and_readonly_copies_with_cache(
                    &mut func, &table, &mut cfg, &mut cache
                ),
                "readonly Copy with scalar Field(copy, 0) returned must forward to src"
            );
            assert!(
                func.blocks[entry].plain_ops.iter().any(|op| matches!(
                    op.kind,
                    OpKind::Field { base, field: 0, .. } if base == src
                )),
                "Field must read directly from src"
            );
        }

        // 2. Depth-2 scalar field via derived cloning field:
        //    `c = Copy(src_outer); inner = Field(c, 0): INNER; x = Field(inner, 0): u32; return x`.
        //    `inner` has `needs_clone == true` (tracked in `derived_fields`), while `x` has
        //    `needs_clone == false` and must NOT be tracked in `derived_fields`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(402),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![OUTER],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let src = b.param(OUTER, O);
            let copy = b.op(entry, OpKind::Copy(src), OUTER, O);
            let inner = b.op(
                entry,
                OpKind::Field {
                    base: copy,
                    variant: None,
                    field: 0,
                },
                INNER,
                O,
            );
            let x = b.op(
                entry,
                OpKind::Field {
                    base: inner,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(x)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(
                elide_same_block_fresh_and_readonly_copies_with_cache(
                    &mut func, &table, &mut cfg, &mut cache
                ),
                "readonly Copy with nested cloning Field -> scalar Field returned must forward"
            );
            assert!(
                func.blocks[entry].plain_ops.iter().any(|op| matches!(
                    op.kind,
                    OpKind::Field { base, field: 0, .. } if base == src
                )),
                "outer Field must read directly from src"
            );
        }
    }
}
