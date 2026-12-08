//! Partial escape analysis: the `sroa` pass on the JIR lane.
//!
//! An *object node* is one aggregate value the SSA builder made: the result of an `Aggregate`, of
//! a `Const` aggregate tree, of a `Copy` (a fresh node over the same field values) or a `Move` (the
//! same node), and every block parameter of a scalarizable type ([`super::candidates`]). A node
//! either **escapes** — some use needs a real JavaScript object — or it does not, and then it is
//! replaced by its fields and never built at all.
//!
//! # Whole-object escape, with one exception at merges
//!
//! The decision is per object, not per program point: one monotone fixpoint over "escapes", then
//! one rewrite. An escaping object is left exactly as the builder made it, and the output is
//! plain JIR-R — a scalarized aggregate simply disappears. The one exception is a merge edge: a
//! virtual node passed as a block argument into a parameter that is real — escaped for its own
//! reasons, of another shape or variant, or not a node at all — no longer escapes with it. The
//! edge *materializes* the node instead: an `Aggregate` over its current field values, built in
//! the predecessor, a by-value snapshot exactly like the scalar edge arguments a virtual merge
//! already passes.
//!
//! Everything the analysis does not recognise escapes. Correctness never depends on the escape
//! set: escaping is the baseline, so a rule that is too coarse costs size and nothing else.
//!
//! # What is tracked
//!
//! A node's field may hold *another* node — `Some((a, b))` is an `Option` node over a tuple node —
//! and then reading that field is an alias rather than a value. Nesting is deliberately shallow:
//! the nested node escapes as soon as its slot is written, borrowed, or crosses a block parameter,
//! so a slot that holds a node holds the same one everywhere.
//!
//! Beside the nodes themselves, a *tracked view* is a `BorrowView` rooted at a node with an empty
//! path (a reference to the whole object) or a one-`Field` path (a reference to one field, behind
//! the node's `Downcast` when it is an enum), and a
//! `BorrowView` through such a view (`[Deref, Field]`, which is how `(*r).f = v` is spelled).
//! `Deref` of a view reads what it names, `StoreThrough` writes it, and `Copy`/`Move` alias it. A
//! `RawView` root is never tracked, and a view used as a block argument escapes its node.
//!
//! # The rewrite
//!
//! Blocks are walked in reverse postorder with a per-block state mapping each live node to its
//! field values. A merge takes the field value all predecessors agree on, or a new block parameter;
//! a loop header optimistically takes a parameter per field of every live node, and `opt::dce`'s
//! trivial-parameter removal deletes the invariant ones. The result is built with a `FuncBuilder`
//! rather than edited in place, and the pipeline verifies it afterwards.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use rcgjs_object::index_vec::IndexVec;

use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Func, FuncBuilder, InvokeOp, Op, OpKind, Proj, RBlockId, RTerm,
    Root, SwitchCase, ValueId,
};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue, TypeId};
use crate::jir::types::{AdtKind, EnumRepr, IntWidth, TypeKind, TypeTable};

use super::candidates;
use super::cfg::{mask, Cfg, CfgReach};
use super::copy_elide::RefTypeCache;

/// What the pass saw in one function.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PeaStats {
    /// Candidate object nodes found.
    pub objects: u32,
    /// Nodes that were replaced by their fields.
    pub scalarized: u32,
    /// Nodes the escape fixpoint proved escaping, which stay exactly as they were.
    pub escaped: u32,
    /// Block parameters the rewrite introduced for per-field merges.
    pub params_added: u32,
    /// Whether an auxiliary rewrite (copy elision, slice-view forwarding, or pure-op sinking)
    /// modified the function even when zero object nodes were scalarized.
    pub aux_changed: bool,
}

impl PeaStats {
    /// Whether any part of the partial-escape pass modified the function.
    #[inline]
    pub const fn changed(&self) -> bool {
        self.scalarized > 0 || self.aux_changed
    }
}

mod copy_elide;
mod slice_sink;

/// Whether [`run_with_options`] runs dominator-tree pure-op sinking (`sink_pure_ops`) at the end
/// of the partial-escape pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SinkPureMode {
    Disabled,
    Enabled,
}

#[inline]
fn could_be_pea_type(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    desc.js.transparent.is_none()
        && desc.layout.is_sized()
        && !desc.layout.is_zst()
        && !desc.layout.needs_drop()
        && matches!(
            desc.kind,
            TypeKind::Tuple(_)
                | TypeKind::Array { .. }
                | TypeKind::Closure { .. }
                | TypeKind::Adt {
                    kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                    ..
                }
        )
}

/// Single-pass presence summary over `func` computed before building [`Cfg`] so scalar functions
/// fast-exit in O(Ops) and inapplicable auxiliary sub-passes skip in O(1).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct PeaPresence(u16);

impl PeaPresence {
    pub(super) const PEA_SEED: u16 = 1 << 0;
    pub(super) const NON_ENTRY_PARAM: u16 = 1 << 1;
    pub(super) const CLONE_COPY: u16 = 1 << 2;
    pub(super) const STORE_THROUGH: u16 = 1 << 3;
    pub(super) const PREFIX_CAST_ARRAY: u16 = 1 << 4;
    pub(super) const LOCAL_RAW_PTR: u16 = 1 << 5;
    pub(super) const SLICE_VIEW: u16 = 1 << 6;
    pub(super) const BYTE_ARRAY_DEREF: u16 = 1 << 7;
    pub(super) const FIELD: u16 = 1 << 8;
    pub(super) const AGGREGATE: u16 = 1 << 9;

    #[inline]
    pub(super) const fn has(self, flag: u16) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    const fn needs_pre_slice_views(self) -> bool {
        (self.0
            & (Self::STORE_THROUGH
                | Self::PREFIX_CAST_ARRAY
                | Self::LOCAL_RAW_PTR
                | Self::SLICE_VIEW
                | Self::BYTE_ARRAY_DEREF))
            != 0
    }

    #[inline]
    const fn needs_post_slice_views(self) -> bool {
        (self.0
            & (Self::PREFIX_CAST_ARRAY
                | Self::LOCAL_RAW_PTR
                | Self::SLICE_VIEW
                | Self::BYTE_ARRAY_DEREF))
            != 0
            || (self.has(Self::FIELD) && self.has(Self::AGGREGATE))
    }

    #[inline]
    const fn needs_copy_elide(self) -> bool {
        (self.0 & (Self::NON_ENTRY_PARAM | Self::CLONE_COPY)) != 0
    }

    #[inline]
    const fn needs_analysis(self) -> bool {
        self.has(Self::PEA_SEED)
    }

    #[inline]
    const fn any_non_sink_work(self) -> bool {
        self.needs_pre_slice_views()
            || self.needs_copy_elide()
            || self.needs_analysis()
            || (self.has(Self::FIELD) && self.has(Self::AGGREGATE))
    }

    pub(super) fn scan(func: &Func, table: &TypeTable) -> Self {
        let mut bits = 0u16;
        for (bb, block) in func.blocks.iter_enumerated() {
            if bb.0 > 0 && !block.params.is_empty() {
                bits |= Self::NON_ENTRY_PARAM;
                if (bits & Self::PEA_SEED) == 0 {
                    for &param in &block.params {
                        let def = func.values[param];
                        if def.carrier == Carrier::Baseline && could_be_pea_type(table, def.ty) {
                            bits |= Self::PEA_SEED;
                            break;
                        }
                    }
                }
            }
            for op in &block.plain_ops {
                match &op.kind {
                    OpKind::Aggregate {
                        ty, active_field, ..
                    } => {
                        bits |= Self::AGGREGATE;
                        if (bits & Self::PEA_SEED) == 0
                            && active_field.is_none()
                            && op
                                .result
                                .is_some_and(|r| func.values[r].carrier == Carrier::Baseline)
                            && could_be_pea_type(table, *ty)
                        {
                            bits |= Self::PEA_SEED;
                        }
                    }
                    OpKind::Const(ConstTree::Aggregate(_) | ConstTree::Variant { .. })
                        if (bits & Self::PEA_SEED) == 0 =>
                    {
                        if let Some(res) = op.result {
                            let def = func.values[res];
                            if def.carrier == Carrier::Baseline && could_be_pea_type(table, def.ty)
                            {
                                bits |= Self::PEA_SEED;
                            }
                        }
                    }
                    OpKind::Copy(_) => {
                        if let Some(res) = op.result {
                            let def = func.values[res];
                            if def.carrier == Carrier::Baseline {
                                if (bits & Self::CLONE_COPY) == 0 && table.needs_clone(def.ty) {
                                    bits |= Self::CLONE_COPY;
                                }
                                if (bits & Self::PEA_SEED) == 0 && could_be_pea_type(table, def.ty)
                                {
                                    bits |= Self::PEA_SEED;
                                }
                            }
                        }
                    }
                    OpKind::Field { .. } => {
                        bits |= Self::FIELD;
                    }
                    OpKind::StoreThrough { ptr, v } if (bits & Self::STORE_THROUGH) == 0 => {
                        if func.values[*ptr].carrier == Carrier::Baseline
                            && func.values[*v].carrier == Carrier::Baseline
                        {
                            bits |= Self::STORE_THROUGH;
                        }
                    }
                    OpKind::SliceView { .. } => {
                        bits |= Self::SLICE_VIEW;
                    }
                    OpKind::Deref(_) if (bits & Self::BYTE_ARRAY_DEREF) == 0 => {
                        if let Some(res) = op.result {
                            let def = func.values[res];
                            if def.carrier == Carrier::Baseline {
                                if let Some(TypeKind::Array { element, length }) =
                                    table.get(table.peeled(def.ty)).map(|d| &d.kind)
                                {
                                    if (1..=8).contains(length)
                                        && table.int_info(*element) == Some((false, 8))
                                    {
                                        bits |= Self::BYTE_ARRAY_DEREF;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Cast {
                        kind:
                            kind @ (CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion),
                        to,
                        ..
                    } => {
                        if let Some(res) = op.result {
                            if (bits & Self::PREFIX_CAST_ARRAY) == 0 {
                                if let Some(to_desc) = table.get(table.peeled(*to)) {
                                    if let TypeKind::RawPointer { pointee, .. }
                                    | TypeKind::Reference { pointee, .. } = to_desc.kind
                                    {
                                        if let Some(TypeKind::Array { element, length }) =
                                            table.get(pointee).map(|d| &d.kind)
                                        {
                                            if *length > 0
                                                && table.int_info(table.peeled(*element))
                                                    == Some((false, 8))
                                            {
                                                bits |= Self::PREFIX_CAST_ARRAY;
                                            }
                                        }
                                    }
                                }
                            }
                            if (bits & Self::LOCAL_RAW_PTR) == 0
                                && matches!(kind, CastKind::PtrToPtr | CastKind::Subtype)
                            {
                                let def = func.values[res];
                                if def.carrier == Carrier::Baseline {
                                    if let Some(res_desc) = table.get(def.ty) {
                                        if res_desc.js.transparent.is_none()
                                            && matches!(
                                                res_desc.kind,
                                                TypeKind::RawPointer { pointee, .. }
                                                    if table.is_indirect(pointee)
                                            )
                                        {
                                            bits |= Self::LOCAL_RAW_PTR;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    OpKind::RawView {
                        root: Root::Value(_),
                        ..
                    } if (bits & Self::LOCAL_RAW_PTR) == 0 => {
                        if let Some(res) = op.result {
                            let def = func.values[res];
                            if def.carrier == Carrier::Baseline {
                                if let Some(res_desc) = table.get(def.ty) {
                                    if res_desc.js.transparent.is_none()
                                        && matches!(
                                            res_desc.kind,
                                            TypeKind::RawPointer { pointee, .. }
                                                if table.is_indirect(pointee)
                                        )
                                    {
                                        bits |= Self::LOCAL_RAW_PTR;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Self(bits)
    }
}

/// Scalarizes every non-escaping aggregate of `func`, in place.
#[cfg(test)]
pub fn run(func: &mut Func, table: &TypeTable) -> PeaStats {
    run_with_options(func, table, None, SinkPureMode::Enabled)
}

/// Standalone dominator-tree pure-op sinking pass (invoked once at the end of full pipelines).
pub(crate) fn sink_pure_ops(func: &mut Func, table: &TypeTable) -> bool {
    slice_sink::sink_pure_ops_standalone(func, table)
}

/// Interns- and mode-aware entry point for partial escape analysis.
pub(crate) fn run_with_options(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    sink_pure: SinkPureMode,
) -> PeaStats {
    let presence = PeaPresence::scan(func, table);
    if !presence.any_non_sink_work() {
        return match sink_pure {
            SinkPureMode::Disabled => PeaStats::default(),
            SinkPureMode::Enabled => PeaStats {
                aux_changed: slice_sink::sink_pure_ops_standalone(func, table),
                ..PeaStats::default()
            },
        };
    }

    let mut ref_cache = RefTypeCache::default();
    let cfg = Cfg::of(func);
    let mut reach_cache: Option<CfgReach<'_>> = None;
    let pre_slice_changed = if presence.needs_pre_slice_views() {
        slice_sink::forward_slice_views_with_presence(
            func,
            table,
            interns,
            &cfg,
            slice_sink::SliceForwardPhase::PrePea,
            presence,
        )
    } else {
        false
    };
    let pre_copy_changed = if pre_slice_changed || presence.needs_copy_elide() {
        copy_elide::elide_non_scalarizable_copies(
            func,
            table,
            &cfg,
            &mut reach_cache,
            &mut ref_cache,
            (!pre_slice_changed).then_some(presence),
        )
    } else {
        false
    };
    let mut aux_changed = pre_slice_changed || pre_copy_changed;

    let mut stats = PeaStats::default();
    let mut rebuilt_cfg: Option<Cfg> = None;
    let (has_clone_copy, has_field, has_aggregate) =
        if pre_slice_changed || pre_copy_changed || presence.needs_analysis() {
            let analysis = Analysis::of(func, table, &cfg);
            let objects = analysis.nodes.len() as u32;
            let escaped = analysis.escaped_count as u32;
            stats.objects = objects;
            stats.scalarized = objects - escaped;
            stats.escaped = escaped;
            if stats.scalarized > 0 {
                match rewrite(func, table, &analysis, &cfg) {
                    Some((built, params_added)) => {
                        *func = built;
                        stats.params_added = params_added;
                        unbox_cells(func, table);
                        reach_cache = None;
                        rebuilt_cfg = Some(Cfg::of(func));
                    }
                    // The rewrite found the function in a shape it does not model. Doing nothing is
                    // always correct here, so the function is left exactly as the builder made it.
                    None => {
                        stats.scalarized = 0;
                        stats.escaped = objects;
                    }
                }
            }
            (
                analysis.has_clone_copy,
                analysis.has_field,
                analysis.has_aggregate,
            )
        } else {
            (
                presence.has(PeaPresence::CLONE_COPY),
                presence.has(PeaPresence::FIELD),
                presence.has(PeaPresence::AGGREGATE),
            )
        };
    let (final_cfg, post_copy_changed) = match &rebuilt_cfg {
        Some(new_cfg) => {
            let mut new_reach: Option<CfgReach<'_>> = None;
            let changed = copy_elide::elide_cross_block_copies(
                func,
                table,
                new_cfg,
                &mut new_reach,
                &mut ref_cache,
                None,
            );
            (new_cfg, changed)
        }
        None => {
            // If PEA made no scalarization, `elide_non_scalarizable_copies` made no changes, and
            // there is no `needs_clone` `Copy` in the function, `elide_cross_block_copies` is
            // guaranteed to be a no-op (`dedup_block_params` already reached fixpoint and
            // `has_any_clone_copy` is false).
            let changed = if pre_copy_changed || has_clone_copy {
                let post_presence = if pre_slice_changed || pre_copy_changed {
                    None
                } else {
                    Some(presence)
                };
                copy_elide::elide_cross_block_copies(
                    func,
                    table,
                    &cfg,
                    &mut reach_cache,
                    &mut ref_cache,
                    post_presence,
                )
            } else {
                false
            };
            (&cfg, changed)
        }
    };
    aux_changed |= post_copy_changed;
    // Skip the second `forward_slice_views` pass when nothing changed since the first call
    // returned false and `fold_immutable_aggregate_fields` cannot match (missing `Field` or
    // `Aggregate`).
    if rebuilt_cfg.is_some()
        || pre_slice_changed
        || pre_copy_changed
        || post_copy_changed
        || (has_field && has_aggregate)
    {
        let post_presence = if rebuilt_cfg.is_some()
            || pre_slice_changed
            || pre_copy_changed
            || post_copy_changed
        {
            PeaPresence::scan(func, table)
        } else {
            presence
        };
        if post_presence.needs_post_slice_views() {
            aux_changed |= slice_sink::forward_slice_views_with_presence(
                func,
                table,
                interns,
                final_cfg,
                slice_sink::SliceForwardPhase::PostPea,
                post_presence,
            );
        }
    }
    if sink_pure == SinkPureMode::Enabled {
        aux_changed |= slice_sink::sink_pure_ops(func, table, final_cfg);
    }
    stats.aux_changed = aux_changed;
    debug_assert_eq!(stats.scalarized + stats.escaped, stats.objects);
    stats
}

type CellProjStep = (Option<u32>, u32, TypeId);

/// Extends a cell projection chain (`(downcast_variant, field_index, field_ty)`) with pure
/// `Downcast`/`Field` steps over direct, non-cloned values.
fn extend_cell_proj(
    table: &TypeTable,
    start_ty: TypeId,
    start_steps: &[CellProjStep],
    proj: &[Proj],
) -> Option<(Vec<CellProjStep>, TypeId)> {
    let mut steps = start_steps.to_vec();
    let mut cur_ty = start_ty;
    let mut pending_variant: Option<u32> = None;
    for step in proj {
        match *step {
            Proj::Downcast { variant } => {
                if pending_variant.is_some() {
                    return None;
                }
                let peeled = table.peeled(cur_ty);
                if !matches!(
                    table.get(peeled).map(|d| &d.kind),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    })
                ) {
                    return None;
                }
                pending_variant = Some(variant);
            }
            Proj::Field { field, ty } => {
                let peeled = table.peeled(cur_ty);
                match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                        ..
                    })
                    | Some(TypeKind::Tuple(_)) => {}
                    _ => return None,
                }
                let desc = table.field(cur_ty, pending_variant, field)?;
                if desc.ty != ty || table.is_indirect(ty) || table.needs_clone(ty) {
                    return None;
                }
                steps.push((pending_variant.take(), field, ty));
                cur_ty = ty;
            }
            _ => return None,
        }
    }
    if pending_variant.is_some() {
        return None;
    }
    Some((steps, cur_ty))
}

fn record_cell_alias(
    func: &Func,
    table: &TypeTable,
    res: Option<ValueId>,
    target: (Vec<CellProjStep>, TypeId),
    aliases: &mut BTreeMap<ValueId, (Vec<CellProjStep>, TypeId)>,
    queue: &mut Vec<ValueId>,
) -> bool {
    let Some(res) = res else {
        return true;
    };
    let res_def = func.values[res];
    if res_def.carrier != Carrier::Baseline || table.pointee(res_def.ty) != Some(target.1) {
        return false;
    }
    if let std::collections::btree_map::Entry::Vacant(slot) = aliases.entry(res) {
        slot.insert(target);
        queue.push(res);
    }
    true
}

struct NonEmptyProj {
    first: CellProjStep,
    rest: Vec<CellProjStep>,
}

enum CellRewrite {
    Load(CellId),
    ProjectedLoad {
        cell: CellId,
        cell_ty: TypeId,
        steps: NonEmptyProj,
    },
    Store {
        cell: CellId,
        v: ValueId,
    },
}

/// Promotes `BorrowView { root: Root::Cell(c), path }` (empty path or pure `Downcast`/`Field`
/// projections) whose only uses (including `Copy`/`Move` aliases and `[Proj::Deref, ...]`
/// reborrows/projections) are `Deref`/`StoreThrough` into direct `CellLoad(c)` (+ `Field` chain)
/// or `CellStore { cell: c, v }` ops for direct, non-cloned cell types (including `NullNiche`
/// enums such as `Option<Ordering>`).
///
/// Dead `BorrowView` / alias ops are left unused for `dce` to sweep so `Func::verify` stays valid.
pub(crate) fn promote_cell_borrows(func: &mut Func, table: &TypeTable) -> bool {
    if func.cells.is_empty() {
        return false;
    }
    let has_cell_borrow = func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::BorrowView {
                    root: Root::Cell(_),
                    ..
                }
            )
        })
    });
    if !has_cell_borrow {
        return false;
    }

    let n_values = func.values.len();
    let mut term_uses: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    let mut value_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_values);
    for (block_id, block) in func.blocks.iter_enumerated() {
        block.term.for_each_use(|v| {
            if let Some(slot) = term_uses.get_mut(v) {
                *slot = true;
            }
        });
        for (op_idx, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                if let Some(list) = value_uses.get_mut(v) {
                    if list.last().copied() != Some((block_id, op_idx)) {
                        list.push((block_id, op_idx));
                    }
                }
            });
        }
    }

    let mut rewrites: BTreeMap<(RBlockId, usize), CellRewrite> = BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            let OpKind::BorrowView {
                root: Root::Cell(cell),
                path,
                ..
            } = &op.kind
            else {
                continue;
            };
            let Some(root_val) = op.result else {
                continue;
            };
            let Some(cell_def) = func.cells.get(*cell) else {
                continue;
            };
            let cell_ty = cell_def.ty;
            if table.is_indirect(cell_ty) || table.needs_clone(cell_ty) {
                continue;
            }
            let Some((root_steps, root_ty)) = (if path.is_empty() {
                Some((Vec::new(), cell_ty))
            } else {
                extend_cell_proj(table, cell_ty, &[], path)
            }) else {
                continue;
            };
            let root_def = func.values[root_val];
            if root_def.carrier != Carrier::Baseline || table.pointee(root_def.ty) != Some(root_ty)
            {
                continue;
            }

            let mut aliases: BTreeMap<ValueId, (Vec<CellProjStep>, TypeId)> = BTreeMap::new();
            let mut queue: Vec<ValueId> = Vec::new();
            aliases.insert(root_val, (root_steps, root_ty));
            queue.push(root_val);
            let mut derefs: Vec<(RBlockId, usize, Vec<CellProjStep>)> = Vec::new();
            let mut stores: Vec<(RBlockId, usize, ValueId)> = Vec::new();
            let mut ok = true;

            while let Some(ptr) = queue.pop() {
                if term_uses.get(ptr).copied().unwrap_or(false) {
                    ok = false;
                    break;
                }
                let Some((ptr_steps, ptr_ty)) = aliases.get(&ptr).cloned() else {
                    continue;
                };
                let Some(uses) = value_uses.get(ptr) else {
                    continue;
                };
                if uses.is_empty() {
                    continue;
                }
                for &(b_id, o_idx) in uses {
                    let Some(use_op) = func.blocks[b_id].op(o_idx) else {
                        ok = false;
                        break;
                    };
                    match &use_op.kind {
                        OpKind::Copy(src)
                        | OpKind::Move(src)
                        | OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Subtype,
                            v: src,
                            ..
                        } if *src == ptr => {
                            if !record_cell_alias(
                                func,
                                table,
                                use_op.result,
                                (ptr_steps.clone(), ptr_ty),
                                &mut aliases,
                                &mut queue,
                            ) {
                                ok = false;
                                break;
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(src),
                            path,
                            ..
                        } if *src == ptr => {
                            let [Proj::Deref, rest @ ..] = path.as_slice() else {
                                ok = false;
                                break;
                            };
                            let Some(next) = (if rest.is_empty() {
                                Some((ptr_steps.clone(), ptr_ty))
                            } else {
                                extend_cell_proj(table, ptr_ty, &ptr_steps, rest)
                            }) else {
                                ok = false;
                                break;
                            };
                            if !record_cell_alias(
                                func,
                                table,
                                use_op.result,
                                next,
                                &mut aliases,
                                &mut queue,
                            ) {
                                ok = false;
                                break;
                            }
                        }
                        OpKind::Deref(p) if *p == ptr => {
                            if let Some(res) = use_op.result {
                                let res_def = func.values[res];
                                if res_def.ty != ptr_ty || res_def.carrier != Carrier::Baseline {
                                    ok = false;
                                    break;
                                }
                            } else if !ptr_steps.is_empty() {
                                ok = false;
                                break;
                            }
                            derefs.push((b_id, o_idx, ptr_steps.clone()));
                        }
                        OpKind::StoreThrough { ptr: p, v }
                            if *p == ptr && *v != ptr && ptr_steps.is_empty() =>
                        {
                            let val_def = func.values[*v];
                            if val_def.ty != cell_ty || val_def.carrier != Carrier::Baseline {
                                ok = false;
                                break;
                            }
                            stores.push((b_id, o_idx, *v));
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }

            if !ok || (derefs.is_empty() && stores.is_empty()) {
                continue;
            }
            for (b_id, o_idx, steps) in derefs {
                let mut iter = steps.into_iter();
                let rw = match iter.next() {
                    None => CellRewrite::Load(*cell),
                    Some(first) => CellRewrite::ProjectedLoad {
                        cell: *cell,
                        cell_ty,
                        steps: NonEmptyProj {
                            first,
                            rest: iter.collect(),
                        },
                    },
                };
                rewrites.insert((b_id, o_idx), rw);
            }
            for (b_id, o_idx, v) in stores {
                rewrites.insert((b_id, o_idx), CellRewrite::Store { cell: *cell, v });
            }
        }
    }

    if rewrites.is_empty() {
        return false;
    }
    apply_cell_borrow_rewrites(func, rewrites);
    guard_mutated_param_cells(func, table);
    true
}

fn apply_cell_borrow_rewrites(func: &mut Func, rewrites: BTreeMap<(RBlockId, usize), CellRewrite>) {
    let mut by_block: BTreeMap<RBlockId, BTreeMap<usize, CellRewrite>> = BTreeMap::new();
    for ((b_id, o_idx), rw) in rewrites {
        by_block.entry(b_id).or_default().insert(o_idx, rw);
    }
    for (b_id, block_rws) in by_block {
        let old_ops = std::mem::take(&mut func.blocks[b_id].plain_ops);
        let mut new_ops = Vec::with_capacity(old_ops.len() + block_rws.len() * 2);
        for (o_idx, mut op) in old_ops.into_iter().enumerate() {
            match block_rws.get(&o_idx) {
                None => new_ops.push(op),
                Some(CellRewrite::Load(cell)) => {
                    op.kind = OpKind::CellLoad(*cell);
                    new_ops.push(op);
                }
                Some(CellRewrite::Store { cell, v }) => {
                    op.kind = OpKind::CellStore { cell: *cell, v: *v };
                    new_ops.push(op);
                }
                Some(CellRewrite::ProjectedLoad {
                    cell,
                    cell_ty,
                    steps,
                }) => {
                    let origin = op.origin;
                    let load_id = func.push_value(*cell_ty, Carrier::Baseline, origin);
                    new_ops.push(Op {
                        result: Some(load_id),
                        origin,
                        kind: OpKind::CellLoad(*cell),
                    });
                    let mut cur = load_id;
                    let (last_variant, last_field) = match steps.rest.split_last() {
                        None => (steps.first.0, steps.first.1),
                        Some((&(last_variant, last_field, _), middle)) => {
                            for &(variant, field, step_ty) in
                                std::iter::once(&steps.first).chain(middle.iter())
                            {
                                let mid = func.push_value(step_ty, Carrier::Baseline, origin);
                                new_ops.push(Op {
                                    result: Some(mid),
                                    origin,
                                    kind: OpKind::Field {
                                        base: cur,
                                        variant,
                                        field,
                                    },
                                });
                                cur = mid;
                            }
                            (last_variant, last_field)
                        }
                    };
                    op.kind = OpKind::Field {
                        base: cur,
                        variant: last_variant,
                        field: last_field,
                    };
                    new_ops.push(op);
                }
            }
        }
        func.blocks[b_id].plain_ops = new_ops;
    }
}

/// Computes the set of strictly acyclic diverging cold blocks (panic/throw/unreachable regions):
/// every path starting at a marked block terminates in finitely many steps at `RTerm::Unreachable`
/// or `RTerm::Throw(_)` without ever reaching `RTerm::Return(_)` or any loop cycle.
fn cold_diverging_blocks(func: &Func) -> Vec<bool> {
    let n = func.blocks.len();
    let mut cold = vec![false; n];
    if n <= 1 {
        return cold;
    }
    for (id, block) in func.blocks.iter_enumerated() {
        if id != FuncBuilder::ENTRY && matches!(block.term, RTerm::Unreachable | RTerm::Throw(_)) {
            cold[id.0 as usize] = true;
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (id, block) in func.blocks.iter_enumerated() {
            if id == FuncBuilder::ENTRY || cold[id.0 as usize] {
                continue;
            }
            let mut has_succ = false;
            let mut all_cold = true;
            block.term.for_each_succ(|succ| {
                has_succ = true;
                if !cold[succ.0 as usize] {
                    all_cold = false;
                }
            });
            if has_succ && all_cold {
                cold[id.0 as usize] = true;
                changed = true;
            }
        }
    }
    cold
}

/// Returns true if any block in `targets` can reach another distinct block in `targets`.
fn targets_can_reach_each_other(func: &Func, targets: &BTreeMap<RBlockId, usize>) -> bool {
    if targets.len() <= 1 {
        return false;
    }
    let mut visited = vec![false; func.blocks.len()];
    let mut stack = Vec::new();
    for &start in targets.keys() {
        visited.fill(false);
        stack.clear();
        func.blocks[start].term.for_each_succ(|succ| {
            if !visited[succ.0 as usize] {
                visited[succ.0 as usize] = true;
                stack.push(succ);
            }
        });
        while let Some(bb) = stack.pop() {
            if targets.contains_key(&bb) {
                return true;
            }
            func.blocks[bb].term.for_each_succ(|succ| {
                if !visited[succ.0 as usize] {
                    visited[succ.0 as usize] = true;
                    stack.push(succ);
                }
            });
        }
    }
    false
}

/// Splits boxed cells that are accessed on hot paths but ONLY immutably borrowed inside acyclic
/// cold diverging (panic/throw/unreachable) blocks.
///
/// For each cold borrow block, materializes a fresh boxed snapshot cell (`cold_cell`) right before
/// the first borrow of the hot cell and rewrites all `BorrowView`/`RawView` roots in that cold
/// block to `cold_cell`. The hot cell then has zero `Root::Cell` borrows left and is immediately
/// unboxed by [`unbox_cells`], while the cold snapshot box is sunk into the cold panic block.
fn sink_cold_cell_borrows(func: &mut Func, table: &TypeTable) -> bool {
    let cold = cold_diverging_blocks(func);
    if !cold.iter().any(|&is_cold| is_cold) {
        return false;
    }

    let num_cells = func.cells.len();
    let mut has_hot_access = vec![false; num_cells];
    let mut disqualified = vec![false; num_cells];
    let mut cold_borrows: Vec<BTreeMap<RBlockId, usize>> = vec![BTreeMap::new(); num_cells];

    for (id, cell) in func.cells.iter_enumerated() {
        if !cell.boxed || table.is_indirect(cell.ty) || table.needs_clone(cell.ty) {
            disqualified[id.0 as usize] = true;
        }
    }

    for (bb_id, block) in func.blocks.iter_enumerated() {
        let is_cold = cold[bb_id.0 as usize];
        let plain_len = block.plain_ops.len();
        for (op_idx, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellLoad(cell) => {
                    if !is_cold {
                        has_hot_access[cell.0 as usize] = true;
                    }
                }
                OpKind::CellStore { cell, .. } => {
                    if is_cold {
                        disqualified[cell.0 as usize] = true;
                    } else {
                        has_hot_access[cell.0 as usize] = true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    mutable,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    mutable,
                    ..
                } => {
                    let ci = cell.0 as usize;
                    if !is_cold || *mutable || op_idx >= plain_len {
                        disqualified[ci] = true;
                    } else {
                        cold_borrows[ci].entry(bb_id).or_insert(op_idx);
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(cell),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    disqualified[cell.0 as usize] = true;
                }
                _ => {}
            }
        }
    }

    // Group eligible `(first_borrow_idx, hot_cell, cold_cell)` splices per cold block.
    let mut per_block_remap: BTreeMap<RBlockId, BTreeMap<CellId, CellId>> = BTreeMap::new();
    let mut per_block_splices: BTreeMap<RBlockId, Vec<(usize, CellId, CellId)>> = BTreeMap::new();
    let mut sunk_any = false;

    for ci in 0..num_cells {
        if disqualified[ci] || !has_hot_access[ci] || cold_borrows[ci].is_empty() {
            continue;
        }
        if targets_can_reach_each_other(func, &cold_borrows[ci]) {
            continue;
        }
        let hot_cell = CellId(ci as u32);
        let cell_def = func.cells[hot_cell];
        for (&bb_id, &first_idx) in &cold_borrows[ci] {
            let cold_cell = func.cells.push(crate::jir::repr::CellDef {
                ty: cell_def.ty,
                boxed: true,
                origin: cell_def.origin,
            });
            per_block_remap
                .entry(bb_id)
                .or_default()
                .insert(hot_cell, cold_cell);
            per_block_splices
                .entry(bb_id)
                .or_default()
                .push((first_idx, hot_cell, cold_cell));
            sunk_any = true;
        }
    }

    if !sunk_any {
        return false;
    }

    for (bb_id, remap) in per_block_remap {
        for op in &mut func.blocks[bb_id].plain_ops {
            match &mut op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    if let Some(&cold_cell) = remap.get(cell) {
                        *cell = cold_cell;
                    }
                }
                _ => {}
            }
        }
        if let Some(mut splices) = per_block_splices.remove(&bb_id) {
            // Splice back-to-front so earlier `first_idx` offsets stay exact.
            splices.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            for (first_idx, hot_cell, cold_cell) in splices {
                let origin = func.blocks[bb_id].plain_ops[first_idx].origin;
                let ty = func.cells[hot_cell].ty;
                let loaded = func.push_value(ty, Carrier::Baseline, origin);
                func.blocks[bb_id].plain_ops.splice(
                    first_idx..first_idx,
                    [
                        Op {
                            result: Some(loaded),
                            origin,
                            kind: OpKind::CellLoad(hot_cell),
                        },
                        Op {
                            result: None,
                            origin,
                            kind: OpKind::CellAlloc(cold_cell),
                        },
                        Op {
                            result: None,
                            origin,
                            kind: OpKind::CellStore {
                                cell: cold_cell,
                                v: loaded,
                            },
                        },
                    ],
                );
            }
        }
    }

    true
}

/// Demotes `CellDef { boxed: true }` to `boxed: false` when zero ops in `func` mention
/// `Root::Cell(c)` (no `BorrowView`, `RawView`, or `Drop` references the cell), first splitting
/// any cells that are only immutably borrowed inside acyclic cold diverging (panic) blocks.
pub(crate) fn unbox_cells(func: &mut Func, table: &TypeTable) -> bool {
    if !func.cells.iter().any(|c| c.boxed) {
        return false;
    }
    let sunk = sink_cold_cell_borrows(func, table);
    let mut cell_rooted: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    if let Some(slot) = cell_rooted.get_mut(*cell) {
                        *slot = true;
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(cell),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    if let Some(slot) = cell_rooted.get_mut(*cell) {
                        *slot = true;
                    }
                }
                _ => {}
            }
        }
    }
    let mut changed = false;
    for (id, cell) in func.cells.iter_enumerated_mut() {
        if cell.boxed
            && !table.is_indirect(cell.ty)
            && !table.needs_clone(cell.ty)
            && !cell_rooted[id]
        {
            cell.boxed = false;
            changed = true;
        }
    }
    if changed {
        guard_mutated_param_cells(func, table);
    }
    sunk || changed
}

fn count_value_uses(func: &Func, target: ValueId) -> usize {
    let mut count = 0usize;
    for block in &func.blocks {
        block.for_each_use(|v| {
            if v == target {
                count += 1;
            }
        });
    }
    count
}

/// Prevents `fuse.rs` / `emit.rs` from treating a mutated cell as a read-only `param_cells`
/// alias, because `emit.rs` drops `CellStore` writes on unboxed `param_cells`.
fn guard_mutated_param_cells(func: &mut Func, table: &TypeTable) {
    if func.blocks.is_empty() {
        return;
    }
    let mut store_counts = vec![0usize; func.cells.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::CellStore { cell, .. } = op.kind {
                if let Some(slot) = store_counts.get_mut(cell.0 as usize) {
                    *slot += 1;
                }
            }
        }
    }

    let mut insertions: Vec<(usize, CellId, ValueId, bool)> = Vec::new();
    let mut touched = BTreeSet::new();
    for (op_idx, op) in func.blocks[FuncBuilder::ENTRY].all_ops().enumerate() {
        match &op.kind {
            OpKind::CellAlloc(_) => {}
            OpKind::CellStore { cell, v } if touched.insert(*cell) => {
                let count = store_counts.get(cell.0 as usize).copied().unwrap_or(0);
                let cell_ty = func.cells[*cell].ty;
                if count > 1 && func.params().contains(v) {
                    if !table.needs_clone(cell_ty) {
                        insertions.push((op_idx, *cell, *v, false));
                    } else if !func.cells[*cell].boxed && count_value_uses(func, *v) == 1 {
                        insertions.push((op_idx, *cell, *v, true));
                    }
                }
            }
            other => match other {
                OpKind::CellLoad(cell) | OpKind::CellStore { cell, .. } => {
                    touched.insert(*cell);
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(cell),
                    ..
                } => {
                    touched.insert(*cell);
                }
                _ => {}
            },
        }
    }

    // Apply back-to-front so earlier indices stay valid.
    for (op_idx, _cell, param, needs_move) in insertions.into_iter().rev() {
        let param_def = func.values[param];
        let copy_id = func.push_value(param_def.ty, param_def.carrier, param_def.origin);
        let origin = func.blocks[FuncBuilder::ENTRY].plain_ops[op_idx].origin;
        if let OpKind::CellStore { v, .. } =
            &mut func.blocks[FuncBuilder::ENTRY].plain_ops[op_idx].kind
        {
            *v = copy_id;
        }
        let kind = if needs_move {
            OpKind::Move(param)
        } else {
            OpKind::Copy(param)
        };
        func.blocks[FuncBuilder::ENTRY].plain_ops.insert(
            op_idx,
            Op {
                result: Some(copy_id),
                origin,
                kind,
            },
        );
    }
}

/// A node index into `Analysis::nodes`.
type NodeId = usize;

/// What a tracked view names: either a whole node or one field/slot of it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ViewTarget {
    Whole(NodeId),
    Field { node: NodeId, field: u32 },
}

impl ViewTarget {
    const fn node(self) -> NodeId {
        match self {
            Self::Whole(node) | Self::Field { node, .. } => node,
        }
    }
}

/// The semantic type and physical carrier required by a value or virtual field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Shape {
    ty: TypeId,
    carrier: Carrier,
}

impl Shape {
    fn baseline(ty: TypeId) -> Self {
        Self {
            ty,
            carrier: Carrier::Baseline,
        }
    }

    fn of(func: &Func, value: ValueId) -> Self {
        let def = func.values[value];
        Self {
            ty: def.ty,
            carrier: def.carrier,
        }
    }
}

/// One variant's virtual slot layout within a scalarized multi-variant enum node.
#[derive(Clone, Debug, Eq, PartialEq)]
struct EnumVariantSlots {
    logical_discr: i128,
    slot_offset: usize,
    fields: Vec<TypeId>,
}

/// Slot layout for a multi-variant `EnumRepr::Tag { fieldless: false }` enum node:
/// slot `0` holds the virtual `tag` (`discr_ty`), followed by each variant's payload slots.
#[derive(Clone, Debug, Eq, PartialEq)]
struct EnumInfo {
    discr_ty: TypeId,
    discr_bytes: u8,
    variants: Vec<EnumVariantSlots>,
    slots: Vec<Shape>,
}

/// Virtual slot layout of a tracked object node.
#[derive(Clone, Debug, Eq, PartialEq)]
enum NodeLayout {
    Single { variant: u32, fields: Vec<Shape> },
    MultiEnum(EnumInfo),
}

/// Provenance of a tracked object node (mutually exclusive: direct aggregate/param, copy of a
/// value, or snapshot deref of a whole-object view).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NodeOrigin {
    Direct,
    CopyOf(ValueId),
    DerefEnum(NodeId),
}

/// One object node: the shape it would have if it never escaped.
#[derive(Clone, Debug)]
struct Node {
    shape: Shape,
    layout: NodeLayout,
    /// The value the node came into existence as.
    def: ValueId,
    /// The block that value is defined in.
    block: RBlockId,
    /// How this node was constructed relative to another value or node.
    origin: NodeOrigin,
}

impl Node {
    fn slots(&self) -> &[Shape] {
        match &self.layout {
            NodeLayout::Single { fields, .. } => fields,
            NodeLayout::MultiEnum(info) => &info.slots,
        }
    }

    fn enum_info(&self) -> Option<&EnumInfo> {
        match &self.layout {
            NodeLayout::Single { .. } => None,
            NodeLayout::MultiEnum(info) => Some(info),
        }
    }

    fn single_variant(&self) -> Option<u32> {
        match &self.layout {
            NodeLayout::Single { variant, .. } => Some(*variant),
            NodeLayout::MultiEnum(_) => None,
        }
    }

    /// The `variant` a `Field`/`SetField` on a single-variant node has to name, as an op spells it.
    fn downcast(&self) -> Option<u32> {
        self.single_variant().filter(|&v| v != 0)
    }

    fn slot_of(&self, variant: Option<u32>, field: u32) -> Option<usize> {
        match &self.layout {
            NodeLayout::MultiEnum(info) => {
                let v = variant.unwrap_or(0) as usize;
                let vinfo = info.variants.get(v)?;
                (field as usize)
                    .checked_add(vinfo.slot_offset)
                    .filter(|_| (field as usize) < vinfo.fields.len())
            }
            NodeLayout::Single {
                variant: own,
                fields,
            } => (variant.unwrap_or(*own) == *own && (field as usize) < fields.len())
                .then_some(field as usize),
        }
    }

    fn variant_arity(&self, variant: Option<u32>) -> usize {
        match &self.layout {
            NodeLayout::MultiEnum(info) => info
                .variants
                .get(variant.unwrap_or(0) as usize)
                .map_or(0, |v| v.fields.len()),
            NodeLayout::Single { fields, .. } => fields.len(),
        }
    }
}

fn fits_int(value: i128, signed: bool, bits: u32) -> bool {
    if bits == 0 {
        return false;
    }
    if signed {
        bits >= 128 || {
            let bound = 1i128 << (bits - 1);
            value >= -bound && value < bound
        }
    } else {
        value >= 0 && (bits >= 128 || (value as u128) < (1u128 << bits))
    }
}

fn default_const_tree(table: &TypeTable, ty: TypeId) -> Option<ConstTree> {
    let descriptor = table.get(ty)?;
    if descriptor.layout.is_zst() {
        return Some(ConstTree::Unit);
    }
    if let Some(inner) = descriptor.js.transparent {
        return default_const_tree(table, inner.ty);
    }
    match &descriptor.kind {
        TypeKind::Pattern(base) => default_const_tree(table, *base),
        TypeKind::Bool => Some(ConstTree::Scalar { bits: 0, bytes: 1 }),
        TypeKind::Char => Some(ConstTree::Scalar { bits: 0, bytes: 4 }),
        TypeKind::Integer { width, .. } => Some(ConstTree::Scalar {
            bits: 0,
            bytes: width.bytes(),
        }),
        TypeKind::Float(width) => Some(ConstTree::Scalar {
            bits: 0,
            bytes: width.bytes(),
        }),
        TypeKind::RawPointer { pointee, .. }
            if table.get(*pointee).is_some_and(|d| d.layout.is_sized()) =>
        {
            Some(ConstTree::Address(0))
        }
        TypeKind::Tuple(elems) => elems
            .iter()
            .map(|elem| default_const_tree(table, *elem))
            .collect::<Option<Vec<_>>>()
            .map(ConstTree::Aggregate),
        TypeKind::Array { element, length } if *length <= 16 => {
            let elem = default_const_tree(table, *element)?;
            Some(ConstTree::Aggregate(vec![elem; *length as usize]))
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields
            .iter()
            .map(|field| default_const_tree(table, field.ty))
            .collect::<Option<Vec<_>>>()
            .map(ConstTree::Aggregate),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if matches!(
            table.enum_repr(ty),
            Some(
                EnumRepr::Number { .. }
                    | EnumRepr::Tag { fieldless: true }
                    | EnumRepr::IntTag { fieldless: true }
            )
        ) && !variants.is_empty() =>
        {
            let fields = variants
                .first()?
                .fields
                .iter()
                .map(|field| default_const_tree(table, field.ty))
                .collect::<Option<Vec<_>>>()?;
            Some(ConstTree::Variant { variant: 0, fields })
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if matches!(
            table.enum_repr(ty),
            Some(EnumRepr::NullNiche { .. } | EnumRepr::SentinelNiche { .. })
        ) =>
        {
            let Some(
                EnumRepr::NullNiche { none_variant, .. }
                | EnumRepr::SentinelNiche { none_variant, .. },
            ) = table.enum_repr(ty)
            else {
                unreachable!()
            };
            let fields = variants
                .get(none_variant as usize)?
                .fields
                .iter()
                .map(|field| default_const_tree(table, field.ty))
                .collect::<Option<Vec<_>>>()?;
            Some(ConstTree::Variant {
                variant: none_variant,
                fields,
            })
        }
        _ => None,
    }
}

/// Cached integer descriptors from `TypeTable::descriptors()`, built at most once per
/// [`Analysis`] to avoid repeated `O(|TypeTable|)` scans in [`DiscoverCx::enum_discr_type`].
struct IntTypeTableCache {
    /// First `TypeKind::Integer { signed: true, width: IntWidth::W32 }` with valid `int_info`.
    first_i32: Option<(TypeId, bool, u32, u8)>,
    /// First descriptor for each distinct `(signed, IntWidth)` pair in exact `descriptors()` order.
    first_by_int_kind: Vec<(TypeId, bool, u32, u8)>,
}

impl IntTypeTableCache {
    fn build(table: &TypeTable) -> Self {
        let mut first_i32 = None;
        let mut seen = [[false; 5]; 2];
        let mut seen_count = 0u8;
        let mut first_by_int_kind = Vec::with_capacity(10);
        for d in table.descriptors() {
            let Some(int) = d.js.int else {
                continue;
            };
            let signed = int.signed;
            let bits = int.bits();
            let bytes = int.width.bytes();
            if first_i32.is_none()
                && matches!(
                    d.kind,
                    TypeKind::Integer {
                        signed: true,
                        width: IntWidth::W32,
                    }
                )
            {
                first_i32 = Some((d.id, signed, bits, bytes));
            }
            let width_idx = match int.width {
                IntWidth::W8 => 0,
                IntWidth::W16 => 1,
                IntWidth::W32 => 2,
                IntWidth::W64 => 3,
                IntWidth::W128 => 4,
            };
            let sign_idx = usize::from(signed);
            if !seen[sign_idx][width_idx] {
                seen[sign_idx][width_idx] = true;
                seen_count += 1;
                first_by_int_kind.push((d.id, signed, bits, bytes));
            }
            if seen_count == 10 && first_i32.is_some() {
                break;
            }
        }
        Self {
            first_i32,
            first_by_int_kind,
        }
    }
}

/// Precomputed single-pass function indices and caches used during [`Analysis::discover`].
struct DiscoverCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    built_variant: IndexVec<ValueId, Option<u32>>,
    is_call_result: IndexVec<ValueId, bool>,
    store_through_tys: BTreeSet<TypeId>,
    discriminant_tys: HashMap<TypeId, Vec<TypeId>>,
    int_types: Option<IntTypeTableCache>,
    enum_info_cache: HashMap<TypeId, Option<EnumInfo>>,
    agg_nodes: Vec<(NodeId, RBlockId, usize)>,
    has_clone_copy: bool,
    has_field: bool,
    has_aggregate: bool,
}

impl<'a> DiscoverCx<'a> {
    fn new(func: &'a Func, table: &'a TypeTable) -> Self {
        let n_values = func.values.len();
        let mut built_variant: IndexVec<ValueId, Option<u32>> = IndexVec::from_elem(None, n_values);
        let mut is_call_result: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
        let mut store_through_tys: BTreeSet<TypeId> = BTreeSet::new();
        let mut discriminant_tys: HashMap<TypeId, Vec<TypeId>> = HashMap::new();
        let mut has_clone_copy = false;
        let mut has_field = false;
        let mut has_aggregate = false;

        for block in &func.blocks {
            for op in &block.plain_ops {
                match &op.kind {
                    OpKind::StoreThrough { v, .. } => {
                        store_through_tys.insert(func.values[*v].ty);
                    }
                    OpKind::Copy(_)
                        if !has_clone_copy
                            && op.result.is_some_and(|r| {
                                func.values[r].carrier == Carrier::Baseline
                                    && table.needs_clone(func.values[r].ty)
                            }) =>
                    {
                        has_clone_copy = true;
                    }
                    _ => {}
                }
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Field { .. } => has_field = true,
                    OpKind::Aggregate { .. } => has_aggregate = true,
                    _ => {}
                }
                let Some(result) = op.result else {
                    continue;
                };
                match &op.kind {
                    OpKind::Aggregate {
                        variant,
                        active_field: None,
                        ..
                    } => {
                        built_variant[result] = Some(*variant);
                    }
                    OpKind::Const(ConstTree::Aggregate(_)) => {
                        built_variant[result] = Some(0);
                    }
                    OpKind::Const(ConstTree::Variant { variant, .. }) => {
                        built_variant[result] = Some(*variant);
                    }
                    OpKind::Call { .. } => {
                        is_call_result[result] = true;
                    }
                    OpKind::Discriminant(v) => {
                        if let Some(def) = func.values.get(*v) {
                            let res_ty = func.values[result].ty;
                            let entry = discriminant_tys.entry(def.ty).or_default();
                            if !entry.contains(&res_ty) {
                                entry.push(res_ty);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Self {
            func,
            table,
            built_variant,
            is_call_result,
            store_through_tys,
            discriminant_tys,
            int_types: None,
            enum_info_cache: HashMap::new(),
            agg_nodes: Vec::new(),
            has_clone_copy,
            has_field,
            has_aggregate,
        }
    }

    fn enum_discr_type(
        &mut self,
        enum_ty: TypeId,
        shape: &candidates::EnumShape,
    ) -> Option<(TypeId, u8)> {
        let table = self.table;
        let fits_all_int = |signed: bool, bits: u32| -> bool {
            shape
                .variants
                .iter()
                .all(|v| fits_int(v.logical_discr, signed, bits))
        };
        if let Some(res_tys) = self.discriminant_tys.get(&enum_ty) {
            for &res_ty in res_tys {
                if let Some((signed, bits)) = table.int_info(res_ty) {
                    if let Ok(bytes) = u8::try_from((bits / 8).max(1)) {
                        if fits_all_int(signed, bits) {
                            return Some((res_ty, bytes));
                        }
                    }
                }
            }
        }
        let int_cache = self
            .int_types
            .get_or_insert_with(|| IntTypeTableCache::build(table));
        if let Some((ty, signed, bits, bytes)) = int_cache.first_i32 {
            if fits_all_int(signed, bits) {
                return Some((ty, bytes));
            }
        }
        for &(ty, signed, bits, bytes) in &int_cache.first_by_int_kind {
            if fits_all_int(signed, bits) {
                return Some((ty, bytes));
            }
        }
        None
    }

    fn enum_info(&mut self, ty: TypeId) -> Option<&EnumInfo> {
        if !self.enum_info_cache.contains_key(&ty) {
            let built = self.compute_enum_info(ty);
            self.enum_info_cache.insert(ty, built);
        }
        self.enum_info_cache.get(&ty).and_then(Option::as_ref)
    }

    fn compute_enum_info(&mut self, ty: TypeId) -> Option<EnumInfo> {
        let table = self.table;
        let shape = candidates::enum_shape(table, ty)?;
        for variant in &shape.variants {
            for &field_ty in &variant.fields {
                default_const_tree(table, field_ty)?;
            }
        }
        let (discr_ty, discr_bytes) = self.enum_discr_type(ty, &shape)?;
        let mut offset = 1usize;
        let mut variants = Vec::with_capacity(shape.variants.len());
        let mut slots =
            Vec::with_capacity(1 + shape.variants.iter().map(|v| v.fields.len()).sum::<usize>());
        slots.push(Shape::baseline(discr_ty));
        for variant in shape.variants {
            let len = variant.fields.len();
            slots.extend(variant.fields.iter().copied().map(Shape::baseline));
            variants.push(EnumVariantSlots {
                logical_discr: variant.logical_discr,
                slot_offset: offset,
                fields: variant.fields,
            });
            offset += len;
        }
        Some(EnumInfo {
            discr_ty,
            discr_bytes,
            variants,
            slots,
        })
    }
}

/// Compact flat `[blocks × words]` bitset matrix over [`NodeId`]s (`0..n_nodes`).
struct NodeBitMatrix {
    words: usize,
    bits: Vec<u64>,
}

impl NodeBitMatrix {
    fn new(blocks: usize, n_nodes: usize) -> Self {
        let words = n_nodes.div_ceil(64);
        Self {
            words,
            bits: vec![0u64; blocks * words],
        }
    }

    #[inline]
    fn insert(&mut self, block: usize, node: NodeId) -> bool {
        let idx = block * self.words + (node / 64);
        let mask = 1u64 << (node % 64);
        let slot = &mut self.bits[idx];
        let fresh = (*slot & mask) == 0;
        *slot |= mask;
        fresh
    }

    fn iter_block(&self, block: usize) -> impl Iterator<Item = NodeId> + '_ {
        let start = block * self.words;
        let row = &self.bits[start..start + self.words];
        row.iter().enumerate().flat_map(|(w_idx, &word)| {
            let base = w_idx * 64;
            let mut rem = word;
            std::iter::from_fn(move || {
                if rem == 0 {
                    None
                } else {
                    let tz = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    Some(base + tz)
                }
            })
        })
    }
}

/// Stack-allocated multiset of operand values allowed to use a node/view without escaping.
enum AllowedUses {
    None,
    One(ValueId),
    Two(ValueId, ValueId),
    Many(Vec<ValueId>),
}

impl AllowedUses {
    #[inline]
    fn single(value: ValueId, ok: bool) -> Self {
        if ok {
            Self::One(value)
        } else {
            Self::None
        }
    }

    #[inline]
    fn take(&mut self, target: ValueId) -> bool {
        match self {
            Self::None => false,
            Self::One(a) if *a == target => {
                *self = Self::None;
                true
            }
            Self::Two(a, b) if *a == target => {
                *self = Self::One(*b);
                true
            }
            Self::Two(a, b) if *b == target => {
                *self = Self::One(*a);
                true
            }
            Self::Many(values) => {
                if let Some(pos) = values.iter().position(|v| *v == target) {
                    values.remove(pos);
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }
}

/// The escape fixpoint's result.
struct Analysis {
    nodes: Vec<Node>,
    /// Every value that is an alias of a node.
    node_of: IndexVec<ValueId, Option<NodeId>>,
    /// Every value that is a tracked view.
    view_of: IndexVec<ValueId, Option<ViewTarget>>,
    /// Whether any value was recorded in `view_of`.
    has_views: bool,
    /// The node a node's field holds, for the fields that hold one.
    nested: BTreeMap<(NodeId, u32), NodeId>,
    /// `(child, parent)` links where a `BorrowView` rooted at `parent` stepped through `nested`
    /// into `child`; `child` and `parent` must agree on escape.
    view_parent_links: Vec<(NodeId, NodeId)>,
    /// Nodes mutated via `SetField`/`SetDiscriminant` or `StoreThrough` through a tracked view.
    mutated_nodes: Vec<bool>,
    escaped: Vec<bool>,
    escaped_count: usize,
    /// Cached all-node backward liveness computed when `func.has_invoke()`, reusable by
    /// `live_nodes` whenever no escaped parent owns a virtual nested child.
    invoke_bwd_live: Option<NodeBitMatrix>,
    /// Pre-scanned presence flags for post-PEA auxiliary-pass skipping.
    has_clone_copy: bool,
    has_field: bool,
    has_aggregate: bool,
}

/// Escape seeds, implications, and unpinned-slot constraints accumulated by [`Analysis::decide`].
struct EscapeConstraints {
    escaped: Vec<bool>,
    escaped_count: usize,
    worklist: Vec<NodeId>,
    implications: Vec<(NodeId, NodeId)>,
    /// Slots whose contents the analysis cannot pin to one node: a `Field` read of one is a
    /// value, so a node that lives there has to be a real object.
    unpinned: BTreeSet<(NodeId, u32)>,
    deferred_unpinned: Vec<(NodeId, NodeId)>,
}

impl EscapeConstraints {
    fn new(n_nodes: usize) -> Self {
        Self {
            escaped: vec![false; n_nodes],
            escaped_count: 0,
            worklist: Vec::new(),
            implications: Vec::new(),
            unpinned: BTreeSet::new(),
            deferred_unpinned: Vec::new(),
        }
    }

    #[inline]
    fn seed_node(&mut self, node: NodeId) {
        if !self.escaped[node] {
            self.escaped[node] = true;
            self.escaped_count += 1;
            self.worklist.push(node);
        }
    }

    fn unpin_all(&mut self, node: NodeId, arity: usize) {
        self.unpinned
            .extend((0..arity as u32).map(|field| (node, field)));
    }

    fn build_edges(&self, n_nodes: usize) -> Vec<Vec<NodeId>> {
        let mut edges = vec![Vec::new(); n_nodes];
        for &(from, to) in &self.implications {
            edges[from].push(to);
        }
        edges
    }

    fn close_worklist(&mut self, edges: &[Vec<NodeId>]) {
        while let Some(node) = self.worklist.pop() {
            for &next in &edges[node] {
                if !self.escaped[next] {
                    self.escaped[next] = true;
                    self.escaped_count += 1;
                    self.worklist.push(next);
                }
            }
        }
    }
}

impl Analysis {
    fn of(func: &Func, table: &TypeTable, cfg: &Cfg) -> Self {
        let n_values = func.values.len();
        let mut analysis = Self {
            nodes: Vec::new(),
            node_of: IndexVec::from_elem(None, n_values),
            view_of: IndexVec::from_elem(None, n_values),
            has_views: false,
            nested: BTreeMap::new(),
            view_parent_links: Vec::new(),
            mutated_nodes: Vec::new(),
            escaped: Vec::new(),
            escaped_count: 0,
            invoke_bwd_live: None,
            has_clone_copy: false,
            has_field: false,
            has_aggregate: false,
        };
        let incoming = cfg.reachable_incoming_args(func);
        analysis.discover(func, table, &incoming);
        if !analysis.nodes.is_empty() {
            analysis.decide(func, table, &incoming, cfg);
        }
        analysis
    }

    #[inline]
    fn node_of(&self, v: ValueId) -> Option<NodeId> {
        self.node_of.get(v).copied().flatten()
    }

    #[inline]
    fn view_of(&self, v: ValueId) -> Option<ViewTarget> {
        self.view_of.get(v).copied().flatten()
    }

    #[inline]
    fn is_escaped(&self, node: NodeId) -> bool {
        self.escaped.get(node).copied().unwrap_or(false)
    }

    #[inline]
    fn record_view(&mut self, value: ValueId, view: ViewTarget) {
        self.view_of[value] = Some(view);
        self.has_views = true;
    }

    /// Whether `node` is an immutable baseline single-variant aggregate of plain non-cloning
    /// fields (`Copy` scalar struct/tuple like `{ hi: u32, lo: u32 }`) that can be materialized
    /// lazily at an escaping `OpKind::Aggregate` or `RTerm::Return` without escaping its defining
    /// loop. Read-only `BorrowView`s are allowed because they stay virtual and never mutate `node`.
    fn can_late_materialize(&self, node: NodeId, table: &TypeTable) -> bool {
        if self.mutated_nodes[node] {
            return false;
        }
        let info = &self.nodes[node];
        let NodeLayout::Single { variant, fields } = &info.layout else {
            return false;
        };
        info.shape.carrier == Carrier::Baseline
            && !fields.is_empty()
            && fields
                .iter()
                .all(|f| f.carrier == Carrier::Baseline && !table.needs_clone(f.ty))
            && candidates::field_reads_resolve(table, info.shape.ty, *variant, fields.len())
    }

    /// The node `v` is an alias of, if the fixpoint kept it virtual.
    #[inline]
    fn live_node(&self, v: ValueId) -> Option<NodeId> {
        self.node_of(v).filter(|&node| !self.is_escaped(node))
    }

    /// The view `v` is, if its node stayed virtual.
    #[inline]
    fn live_view(&self, v: ValueId) -> Option<ViewTarget> {
        self.view_of(v).filter(|view| !self.is_escaped(view.node()))
    }

    fn arity(&self, node: NodeId) -> usize {
        self.nodes[node].slots().len()
    }

    /// Assigns nodes and views to values, to a fixpoint. Monotone and independent of escapes: a
    /// `Copy`, a `Move`, a `Deref` or a nested `BorrowView` is classified once its operand is.
    fn discover(&mut self, func: &Func, table: &TypeTable, incoming: &[Vec<&[ValueId]>]) {
        let mut cx = DiscoverCx::new(func, table);
        self.has_clone_copy = cx.has_clone_copy;
        self.has_field = cx.has_field;
        self.has_aggregate = cx.has_aggregate;

        // A block parameter is a node by its type alone — but only where it really is bound from
        // an incoming edge. The entry parameters come from the caller, and an unreachable block's
        // come from nowhere.
        for (block_id, block) in func.blocks.iter_enumerated() {
            if block_id.0 == 0 || incoming[block_id.0 as usize].is_empty() {
                continue;
            }
            for (position, param) in block.params.iter().enumerate() {
                // A value carrying a committed non-baseline representation is a pre-escaped root —
                // never a node.
                if func.values[*param].carrier != Carrier::Baseline {
                    continue;
                }
                let ty = func.values[*param].ty;
                if let Some(shape) = candidates::scalar_shape(table, ty) {
                    self.add_node(*param, block_id, ty, 0, shape.fields, NodeOrigin::Direct);
                    continue;
                }
                if let Some(info) = cx.enum_info(ty).cloned() {
                    self.add_enum_node(*param, block_id, ty, info, NodeOrigin::Direct);
                    continue;
                }
                // A multi-variant enum parameter, which `shape` refuses for its unknown variant,
                // is still a candidate when every incoming edge passes the same statically built
                // variant — the shape discriminant jump-threading leaves at each arm.
                let mut agreed: Option<u32> = None;
                let mut all_known = true;
                for args in &incoming[block_id.0 as usize] {
                    let Some(arg) = args.get(position) else {
                        all_known = false;
                        break;
                    };
                    if arg == param {
                        continue;
                    }
                    match (agreed, cx.built_variant.get(*arg).copied().flatten()) {
                        (None, Some(variant)) => agreed = Some(variant),
                        (Some(seen), Some(variant)) if seen == variant => {}
                        _ => {
                            all_known = false;
                            break;
                        }
                    }
                }
                let (true, Some(variant)) = (all_known, agreed) else {
                    continue;
                };
                if let Some(fields) = candidates::variant_shape(table, ty, variant) {
                    self.add_node(*param, block_id, ty, variant, fields, NodeOrigin::Direct);
                }
            }
        }
        loop {
            let mut outer_changed = false;
            // Phase 1: discover non-BorrowView nodes and populate `self.nested` to a fixpoint so
            // depth-2 `BorrowView` classification always sees complete nested parent->child edges.
            loop {
                let mut changed = false;
                for &(parent, blk, op_idx) in &cx.agg_nodes {
                    if let OpKind::Aggregate { fields, .. } =
                        &func.blocks[blk].plain_ops[op_idx].kind
                    {
                        for (index, field) in fields.iter().enumerate() {
                            if let Some(child) = self.node_of(*field) {
                                changed |=
                                    self.nested.insert((parent, index as u32), child).is_none();
                            }
                        }
                    }
                }
                for (block_id, block) in func.blocks.iter_enumerated() {
                    for (op_idx, op) in block.plain_ops.iter().enumerate() {
                        if matches!(op.kind, OpKind::BorrowView { .. } | OpKind::Cast { .. }) {
                            continue;
                        }
                        let Some(result) = op.result else {
                            continue;
                        };
                        if self.node_of[result].is_some() || self.view_of[result].is_some() {
                            continue;
                        }
                        changed |= self.discover_op(result, block_id, op_idx, &op.kind, &mut cx);
                    }
                }
                if !changed {
                    break;
                }
                outer_changed = true;
            }
            if self.nodes.is_empty() {
                return;
            }
            // Phase 2: discover `BorrowView` and pointer `Cast` views now that `self.nested` is
            // settled for all currently discovered nodes.
            for (block_id, block) in func.blocks.iter_enumerated() {
                for (op_idx, op) in block.plain_ops.iter().enumerate() {
                    if !matches!(op.kind, OpKind::BorrowView { .. } | OpKind::Cast { .. }) {
                        continue;
                    }
                    let Some(result) = op.result else {
                        continue;
                    };
                    if self.node_of[result].is_some() || self.view_of[result].is_some() {
                        continue;
                    }
                    outer_changed |= self.discover_op(result, block_id, op_idx, &op.kind, &mut cx);
                }
            }
            if !outer_changed {
                return;
            }
        }
    }

    /// One definition site. Returns whether it classified the result.
    fn discover_op(
        &mut self,
        result: ValueId,
        block: RBlockId,
        op_idx: usize,
        kind: &OpKind,
        cx: &mut DiscoverCx<'_>,
    ) -> bool {
        let func = cx.func;
        let table = cx.table;
        // A committed non-baseline value is a pre-escaped root, never a node or a view.
        if func.values[result].carrier != Carrier::Baseline {
            return false;
        }
        let ty = func.values[result].ty;
        match kind {
            OpKind::Aggregate {
                ty: aggregate_ty,
                variant,
                active_field: None,
                fields,
            } => {
                if let Some(info) = cx.enum_info(*aggregate_ty) {
                    let Some(vinfo) = info.variants.get(*variant as usize) else {
                        return false;
                    };
                    if vinfo.fields.len() != fields.len()
                        || !vinfo.fields.iter().zip(fields).all(|(declared, field)| {
                            Shape::of(func, *field) == Shape::baseline(*declared)
                        })
                    {
                        return false;
                    }
                    let info = info.clone();
                    self.add_enum_node(result, block, *aggregate_ty, info, NodeOrigin::Direct);
                    return true;
                }
                let Some(shape) = candidates::variant_shape(table, *aggregate_ty, *variant) else {
                    return false;
                };
                if shape.len() != fields.len()
                    || !shape.iter().zip(fields).all(|(declared, field)| {
                        Shape::of(func, *field) == Shape::baseline(*declared)
                    })
                {
                    return false;
                }
                let node_id = self.add_node(
                    result,
                    block,
                    *aggregate_ty,
                    *variant,
                    shape,
                    NodeOrigin::Direct,
                );
                cx.agg_nodes.push((node_id, block, op_idx));
                true
            }
            OpKind::Const(tree) => {
                if table.transparent_field(ty).is_some() {
                    return false;
                }
                let (variant, arity) = match tree {
                    ConstTree::Aggregate(trees) => (0, trees.len()),
                    ConstTree::Variant { variant, fields } => (*variant, fields.len()),
                    _ => return false,
                };
                if matches!(tree, ConstTree::Variant { .. }) {
                    if let Some(info) = cx.enum_info(ty) {
                        let Some(vinfo) = info.variants.get(variant as usize) else {
                            return false;
                        };
                        if vinfo.fields.len() != arity {
                            return false;
                        }
                        let info = info.clone();
                        self.add_enum_node(result, block, ty, info, NodeOrigin::Direct);
                        return true;
                    }
                }
                let Some(shape) = candidates::variant_shape(table, ty, variant) else {
                    return false;
                };
                if shape.len() != arity {
                    return false;
                }
                self.add_node(result, block, ty, variant, shape, NodeOrigin::Direct);
                true
            }
            // A copy is a *fresh* node over the same field values: mutating it must not touch the
            // original. A move renames, so it stays the same node.
            OpKind::Copy(v) if Shape::of(func, *v) == Shape::of(func, result) => {
                self.discover_copy(result, block, *v, ty, cx)
            }
            OpKind::Move(v) if Shape::of(func, *v) == Shape::of(func, result) => {
                match (self.node_of(*v), self.view_of(*v)) {
                    (Some(node), _) => {
                        self.node_of[result] = Some(node);
                        true
                    }
                    (None, Some(view)) => {
                        self.record_view(result, view);
                        true
                    }
                    (None, None) => false,
                }
            }
            // A field that holds another node reads as that node, not as a value.
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let Some(parent) = self.node_of(*base) else {
                    return false;
                };
                let NodeLayout::Single {
                    variant: parent_variant,
                    ..
                } = self.nodes[parent].layout
                else {
                    return false;
                };
                if variant.unwrap_or(parent_variant) != parent_variant {
                    return false;
                }
                match self.nested.get(&(parent, *field)) {
                    Some(&child) if self.nodes[child].shape == Shape::of(func, result) => {
                        self.node_of[result] = Some(child);
                        true
                    }
                    _ => false,
                }
            }
            // Reading through a view of the whole object is the object itself (or a snapshot
            // node for a multi-variant enum or non-cloning Copy aggregate so later whole-object
            // `StoreThrough` writes do not alias the dereferenced snapshot).
            OpKind::Deref(pointer) => match self.view_of(*pointer) {
                Some(ViewTarget::Whole(node))
                    if self.nodes[node].shape == Shape::of(func, result) =>
                {
                    match self.nodes[node].layout.clone() {
                        NodeLayout::MultiEnum(info) => {
                            self.add_enum_node(
                                result,
                                block,
                                ty,
                                info,
                                NodeOrigin::DerefEnum(node),
                            );
                        }
                        NodeLayout::Single { variant, fields }
                            if !fields.iter().any(|f| table.needs_clone(f.ty))
                                && cx.store_through_tys.contains(&ty) =>
                        {
                            self.add_node(
                                result,
                                block,
                                self.nodes[node].shape.ty,
                                variant,
                                fields.iter().map(|f| f.ty).collect(),
                                NodeOrigin::DerefEnum(node),
                            );
                        }
                        NodeLayout::Single { .. } => {
                            self.node_of[result] = Some(node);
                        }
                    }
                    true
                }
                _ => false,
            },
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                v,
                from,
                to,
            } => {
                if let Some(view) = self.view_of(*v) {
                    if table.pointee(*from).is_some() && table.pointee(*from) == table.pointee(*to)
                    {
                        self.record_view(result, view);
                        return true;
                    }
                }
                false
            }
            OpKind::BorrowView {
                root: Root::Value(root),
                path,
                ..
            } => {
                let (view, parent_link) = if let Some(node) = self.node_of(*root) {
                    match self.resolve_view_path(node, path) {
                        Some(found) => found,
                        None => return false,
                    }
                } else if let Some(target) = self.view_of(*root) {
                    match (target, path.split_first()) {
                        // Through a view of the whole object, the path names the field (depth 1 or 2).
                        (ViewTarget::Whole(node), Some((Proj::Deref, rest))) => {
                            match self.resolve_view_path(node, rest) {
                                Some(found) => found,
                                None => return false,
                            }
                        }
                        // A reborrow of a view of one field names the same field.
                        (ViewTarget::Field { .. }, Some((Proj::Deref, []))) => (target, None),
                        _ => return false,
                    }
                } else {
                    return false;
                };
                if let ViewTarget::Field { node, field } = view {
                    if field as usize >= self.arity(node) {
                        return false;
                    }
                }
                if let Some(parent) = parent_link {
                    self.view_parent_links.push((view.node(), parent));
                }
                self.record_view(result, view);
                true
            }
            _ => false,
        }
    }

    fn discover_copy(
        &mut self,
        result: ValueId,
        block: RBlockId,
        src: ValueId,
        ty: TypeId,
        cx: &DiscoverCx<'_>,
    ) -> bool {
        let table = cx.table;
        match (self.node_of(src), self.view_of(src)) {
            (Some(node), _) => {
                let source = self.nodes[node].clone();
                match source.layout {
                    NodeLayout::MultiEnum(info) => {
                        self.add_enum_node(
                            result,
                            block,
                            source.shape.ty,
                            info,
                            NodeOrigin::CopyOf(src),
                        );
                    }
                    NodeLayout::Single { variant, fields } => {
                        self.add_node(
                            result,
                            block,
                            source.shape.ty,
                            variant,
                            fields.iter().map(|field| field.ty).collect(),
                            NodeOrigin::CopyOf(src),
                        );
                    }
                }
                true
            }
            (None, Some(view)) => {
                self.record_view(result, view);
                true
            }
            (None, None) => {
                // A call result is necessarily a real value, but a local copy of its
                // single-variant product can still be virtual. Read and copy its fields
                // once at the copy site; later field mutation then changes only the virtual
                // copy. This is the common `let mut chunks = slice.chunks_exact(n)` shape.
                if !cx.is_call_result.get(src).copied().unwrap_or(false) {
                    return false;
                }
                let Some(fields) = candidates::scalar_shape(table, ty)
                    .map(|s| s.fields)
                    .filter(|fields| candidates::field_reads_resolve(table, ty, 0, fields.len()))
                else {
                    return false;
                };
                self.add_node(result, block, ty, 0, fields, NodeOrigin::CopyOf(src));
                true
            }
        }
    }

    /// Resolves a `BorrowView` projection path rooted at `start_node`, supporting depth-0 (`[]`),
    /// depth-1 (`[Field]` / `[Downcast, Field]`), and depth-2 paths stepping through a single
    /// `self.nested` edge into a child node.
    fn resolve_view_path(
        &self,
        start_node: NodeId,
        path: &[Proj],
    ) -> Option<(ViewTarget, Option<NodeId>)> {
        if let Some(target) = tracked_view(start_node, path, &self.nodes[start_node]) {
            if let ViewTarget::Field { field: f, .. } = target {
                if self.nodes[start_node].enum_info().is_none() {
                    if let Some(&child) = self.nested.get(&(start_node, f)) {
                        return Some((ViewTarget::Whole(child), Some(start_node)));
                    }
                }
            }
            return Some((target, None));
        }
        let NodeLayout::Single { variant, .. } = self.nodes[start_node].layout else {
            return None;
        };
        let (first_field, rest) = match path {
            [Proj::Field { field, .. }, rest @ ..] if variant == 0 && !rest.is_empty() => {
                (*field, rest)
            }
            [Proj::Downcast { variant: k }, Proj::Field { field, .. }, rest @ ..]
                if *k == variant && !rest.is_empty() =>
            {
                (*field, rest)
            }
            _ => return None,
        };
        let &child = self.nested.get(&(start_node, first_field))?;
        let child_view = tracked_view(child, rest, &self.nodes[child])?;
        Some((child_view, Some(start_node)))
    }

    fn add_node(
        &mut self,
        value: ValueId,
        block: RBlockId,
        ty: TypeId,
        variant: u32,
        fields: Vec<TypeId>,
        origin: NodeOrigin,
    ) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node {
            shape: Shape::baseline(ty),
            layout: NodeLayout::Single {
                variant,
                fields: fields.into_iter().map(Shape::baseline).collect(),
            },
            def: value,
            block,
            origin,
        });
        self.node_of[value] = Some(id);
        id
    }

    fn add_enum_node(
        &mut self,
        value: ValueId,
        block: RBlockId,
        ty: TypeId,
        info: EnumInfo,
        origin: NodeOrigin,
    ) {
        let id = self.nodes.len();
        self.nodes.push(Node {
            shape: Shape::baseline(ty),
            layout: NodeLayout::MultiEnum(info),
            def: value,
            block,
            origin,
        });
        self.node_of[value] = Some(id);
    }

    /// Walks every use, seeds the nodes that need a real object, and closes the implications over
    /// block parameters and copies.
    fn decide(&mut self, func: &Func, table: &TypeTable, incoming: &[Vec<&[ValueId]>], cfg: &Cfg) {
        let n_nodes = self.nodes.len();
        self.mutated_nodes = vec![false; n_nodes];
        self.collect_mutated_nodes(func);
        let mut constraints = EscapeConstraints::new(n_nodes);
        let invoke_bwd_live = self.seed_op_and_term_escapes(func, table, cfg, &mut constraints);
        self.unpin_merges_and_loops(func, table, cfg, &mut constraints);
        self.add_param_and_copy_implications(func, table, incoming, &mut constraints);
        let edges = constraints.build_edges(n_nodes);
        constraints.close_worklist(&edges);
        self.refine_late_materializable_parents(func, &edges, &mut constraints);
        self.escaped = constraints.escaped;
        self.escaped_count = constraints.escaped_count;
        self.invoke_bwd_live = invoke_bwd_live;
    }

    fn collect_mutated_nodes(&mut self, func: &Func) {
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                        if let Some(node) = self.node_of(*base) {
                            self.mutated_nodes[node] = true;
                        }
                    }
                    OpKind::StoreThrough { ptr, .. } => {
                        if let Some(view) = self.view_of(*ptr) {
                            self.mutated_nodes[view.node()] = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Whether `child` is exclusively owned by `parent`'s defining `Aggregate` (with optional
    /// `Move` chain) and has no direct reads/borrows outside `parent`. Required before allowing
    /// in-place mutations on `child` through a depth-2 `BorrowView` rooted at `parent` so value
    /// semantics (`rcgjs-interp`) and JS object semantics agree.
    fn child_exclusively_owned_by_parent(
        &self,
        func: &Func,
        child: NodeId,
        parent: NodeId,
    ) -> bool {
        let mut nest_count = 0usize;
        for (&(p, _), &c) in &self.nested {
            if c == child {
                if p != parent {
                    return false;
                }
                nest_count += 1;
            }
        }
        if nest_count != 1 {
            return false;
        }
        let parent_def = self.nodes[parent].def;
        for block in &func.blocks {
            let mut bad = false;
            block.term.for_each_use(|v| {
                if self.node_of(v) == Some(child) {
                    bad = true;
                }
            });
            if bad {
                return false;
            }
            for op in block.all_ops() {
                let mut uses_child = 0usize;
                op.kind.for_each_use(|v| {
                    if self.node_of(v) == Some(child) {
                        uses_child += 1;
                    }
                });
                if uses_child == 0 {
                    continue;
                }
                let allowed = match &op.kind {
                    OpKind::Move(_) if uses_child == 1 => {
                        op.result.and_then(|r| self.node_of(r)) == Some(child)
                    }
                    OpKind::Aggregate { .. } if uses_child == 1 => op.result == Some(parent_def),
                    _ => false,
                };
                if !allowed {
                    return false;
                }
            }
        }
        true
    }

    fn can_store_whole_value(
        &self,
        target_node: NodeId,
        v: ValueId,
        func: &Func,
        table: &TypeTable,
    ) -> bool {
        if self.node_of(v).is_some() || self.view_of(v).is_some() {
            return false;
        }
        let target = &self.nodes[target_node];
        let NodeLayout::Single { variant, fields } = &target.layout else {
            return false;
        };
        target.shape == Shape::of(func, v)
            && table.variant_count(target.shape.ty) <= 1
            && !fields.iter().any(|f| table.needs_clone(f.ty))
            && candidates::field_reads_resolve(table, target.shape.ty, *variant, fields.len())
    }

    fn seed_op_and_term_escapes(
        &self,
        func: &Func,
        table: &TypeTable,
        cfg: &Cfg,
        constraints: &mut EscapeConstraints,
    ) -> Option<NodeBitMatrix> {
        if self.has_views {
            for view in self.view_of.iter().flatten() {
                if let ViewTarget::Field { node, field } = *view {
                    constraints.unpinned.insert((node, field));
                }
            }
        }
        for &(child, parent) in &self.view_parent_links {
            constraints.implications.push((child, parent));
            constraints.implications.push((parent, child));
            if self.mutated_nodes[child]
                && !self.child_exclusively_owned_by_parent(func, child, parent)
            {
                constraints.seed_node(child);
                constraints.seed_node(parent);
            }
        }
        for node in &self.nodes {
            if let NodeOrigin::DerefEnum(src) = node.origin {
                constraints.unpin_all(src, self.arity(src));
            }
        }
        let invoke_bwd_live = if func.has_invoke() {
            let all_active = vec![true; self.nodes.len()];
            let bwd_live = backward_node_liveness(func, self, cfg, &all_active);
            for &id in &cfg.doms.rpo {
                if let RTerm::Invoke { unwind, .. } = &func.blocks[id].term {
                    for &arg in &unwind.args {
                        self.seed(constraints, arg);
                    }
                    let ubi = unwind.block.0 as usize;
                    if ubi < func.blocks.len() {
                        for node in bwd_live.iter_block(ubi) {
                            constraints.seed_node(node);
                        }
                    }
                }
            }
            Some(bwd_live)
        } else {
            None
        };
        for block in &func.blocks {
            for op in block.all_ops() {
                let mut has_tracked_use = false;
                op.kind.for_each_use(|used| {
                    if self.node_of(used).is_some() || self.view_of(used).is_some() {
                        has_tracked_use = true;
                    }
                });
                if !has_tracked_use {
                    continue;
                }
                if let OpKind::SetField {
                    base,
                    variant,
                    field,
                    ..
                } = &op.kind
                {
                    if let Some(node) = self.node_of(*base) {
                        if let Some(slot) = self.nodes[node].slot_of(*variant, *field) {
                            constraints.unpinned.insert((node, slot as u32));
                        }
                    }
                }
                if let OpKind::StoreThrough { ptr, v } = &op.kind {
                    if let Some(ViewTarget::Whole(target_node)) = self.view_of(*ptr) {
                        if let Some(src_node) = self.node_of(*v) {
                            if self.same_shape(target_node, src_node) {
                                if self.nodes[src_node]
                                    .slots()
                                    .iter()
                                    .any(|field| table.needs_clone(field.ty))
                                {
                                    constraints.seed_node(target_node);
                                    constraints.seed_node(src_node);
                                } else {
                                    constraints.unpin_all(target_node, self.arity(target_node));
                                    constraints.unpin_all(src_node, self.arity(src_node));
                                    constraints.implications.push((target_node, src_node));
                                    constraints.implications.push((src_node, target_node));
                                }
                            }
                        } else if self.can_store_whole_value(target_node, *v, func, table) {
                            constraints.unpin_all(target_node, self.arity(target_node));
                        }
                    }
                }
                let mut allowed = self.allowed_uses(op, func, table);
                if let OpKind::Aggregate { fields, .. } = &op.kind {
                    if op.result.and_then(|r| self.node_of(r)).is_none() {
                        for v in fields {
                            if let Some(child) = self.node_of(*v) {
                                if self.can_late_materialize(child, table) {
                                    constraints.unpin_all(child, self.arity(child));
                                }
                            }
                        }
                    }
                }
                op.kind.for_each_use(|used| {
                    if !allowed.take(used) {
                        self.seed(constraints, used);
                    }
                });
            }
            // Block arguments are fine for a node (the parameter links them below) and never for
            // a view; everything else a terminator reads needs a real object.
            if self.has_views {
                for (_, args) in block.term.edges() {
                    for arg in args {
                        if let Some(view) = self.view_of(*arg) {
                            constraints.seed_node(view.node());
                        }
                    }
                }
            }
            match &block.term {
                RTerm::Switch { scrut, .. } => self.seed(constraints, *scrut),
                RTerm::Return(Some(v)) => {
                    if let Some(node) = self.node_of(*v) {
                        if self.can_late_materialize(node, table) {
                            constraints.unpin_all(node, self.arity(node));
                        } else {
                            self.seed(constraints, *v);
                        }
                    } else {
                        self.seed(constraints, *v);
                    }
                }
                RTerm::Throw(Some(v)) => self.seed(constraints, *v),
                _ => {}
            }
        }
        invoke_bwd_live
    }

    fn unpin_merges_and_loops(
        &self,
        func: &Func,
        table: &TypeTable,
        cfg: &Cfg,
        constraints: &mut EscapeConstraints,
    ) {
        let doms = &cfg.doms;
        // Nesting is not followed through a merge: a block parameter's fields are values, so a
        // node that would sit in one becomes a real object instead.
        for block in &func.blocks {
            for param in &block.params {
                if let Some(node) = self.node_of(*param) {
                    constraints.unpin_all(node, self.arity(node));
                }
            }
            for (_, args) in block.term.edges() {
                for arg in args {
                    if let Some(node) = self.node_of(*arg) {
                        constraints.unpin_all(node, self.arity(node));
                    }
                }
            }
        }

        // A merge cannot carry a nested node, and a loop header merges everything live at it, so
        // a node whose block dominates a header — and so is live there — unpins its fields.
        let mut is_header: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, func.blocks.len());
        let mut headers: Vec<RBlockId> = Vec::new();
        for (block_id, succs) in doms.succs.iter_enumerated() {
            for &target in succs {
                if doms.dominates(target, block_id) && !is_header[target] {
                    is_header[target] = true;
                    headers.push(target);
                }
            }
        }
        if !headers.is_empty() {
            for (index, node) in self.nodes.iter().enumerate() {
                if self.mutated_nodes[index]
                    && headers
                        .iter()
                        .any(|&header| node.block != header && doms.dominates(node.block, header))
                {
                    constraints.unpin_all(index, node.slots().len());
                }
            }
        }

        // A node in another node's field lives exactly as long as the object holding it — unless
        // `child` is an immutable scalar `Copy` struct (`can_late_materialize`) that can be
        // materialized right at an escaping outer `OpKind::Aggregate` (e.g. `[Word; 8]` after
        // SHA-512's 80-round loop) without propagating escape back into the loop.
        // Note: if `parent` itself ends up escaping (e.g. `c6 = [p, E, ...]` dominating a later
        // loop), `unpinned` on `parent` is irrelevant because `ops()` materializes `child`
        // directly into `parent`'s `Aggregate`. We only seed `child` for `unpinned` after the
        // initial fixpoint if `parent` stayed virtual.
        for (&(parent, field), &child) in &self.nested {
            if self.can_late_materialize(child, table) {
                if constraints.unpinned.contains(&(parent, field)) {
                    constraints.deferred_unpinned.push((parent, child));
                }
            } else {
                constraints.implications.push((parent, child));
                if constraints.unpinned.contains(&(parent, field)) {
                    constraints.seed_node(child);
                }
            }
        }
    }

    fn add_param_and_copy_implications(
        &self,
        func: &Func,
        table: &TypeTable,
        incoming: &[Vec<&[ValueId]>],
        constraints: &mut EscapeConstraints,
    ) {
        // A parameter follows its incoming arguments into escape, never the reverse: an escaped
        // argument has no field state for an edge to pass on, but a virtual argument reaching a
        // parameter that is real — escaped for reasons of its own, of another shape, or not a
        // node at all — is *materialized on that edge* by the rewrite instead of escaping
        // everywhere. A parameter whose incoming values disagree in shape can only be a real
        // object, so it is seeded; its virtual arguments stay virtual.
        for (block_id, block) in func.blocks.iter_enumerated() {
            for (position, param) in block.params.iter().enumerate() {
                let param_node = self.node_of(*param);
                for args in &incoming[block_id.0 as usize] {
                    let arg_node = args.get(position).and_then(|arg| self.node_of(*arg));
                    match (param_node, arg_node) {
                        (Some(p), Some(a)) if self.same_shape(p, a) => {
                            constraints.implications.push((a, p));
                            if self.nodes[a].enum_info().is_some() {
                                constraints.implications.push((p, a));
                            }
                        }
                        (Some(p), _) => {
                            constraints.seed_node(p);
                        }
                        (None, Some(a)) if self.nodes[a].enum_info().is_some() => {
                            constraints.seed_node(a);
                        }
                        (None, _) => {}
                    }
                }
            }
        }

        // A copy of an object that escaped reads its fields back out, which needs `Field` to name
        // them; a copy that escapes itself needs the original to still exist.
        for (id, node) in self.nodes.iter().enumerate() {
            match node.origin {
                NodeOrigin::Direct => {}
                NodeOrigin::DerefEnum(src) => {
                    if node.slots().iter().any(|field| table.needs_clone(field.ty)) {
                        constraints.seed_node(id);
                        constraints.seed_node(src);
                    } else {
                        constraints.implications.push((id, src));
                        constraints.implications.push((src, id));
                    }
                }
                NodeOrigin::CopyOf(source) => {
                    // Sharing the field values is a duplicate only when no field is an object of its own.
                    let Some(from) = self.node_of(source) else {
                        continue;
                    };
                    if node.slots().iter().any(|field| table.needs_clone(field.ty)) {
                        constraints.seed_node(id);
                        constraints.seed_node(from);
                        continue;
                    }
                    constraints.implications.push((id, from));
                    // A copy fixes its variant at the copy site. An object the copy reads its fields back
                    // out of can be *given another variant* behind its back — `*r = None`, a `&mut` call,
                    // `mem::replace` — and the copy would then read the old variant's fields off the new
                    // object. Only a shape with one variant is safe to copy out of a real object.
                    let can_read_from_real = match &node.layout {
                        NodeLayout::Single { variant, fields } => {
                            candidates::field_reads_resolve(
                                table,
                                node.shape.ty,
                                *variant,
                                fields.len(),
                            ) && table.variant_count(node.shape.ty) <= 1
                        }
                        NodeLayout::MultiEnum(_) => false,
                    };
                    if !can_read_from_real {
                        constraints.implications.push((from, id));
                    }
                }
            }
        }
    }

    fn refine_late_materializable_parents(
        &self,
        func: &Func,
        edges: &[Vec<NodeId>],
        constraints: &mut EscapeConstraints,
    ) {
        // If a virtual `parent` holding late-materializable children is itself a pure packaging
        // `Aggregate` passed into an escaped/real block parameter (e.g. `[a, b, c, d, e, f, g, h]`
        // handed to `IntoIter` right after SHA-512's 80-round loop), it is going to be
        // materialized on that edge anyway. Escaping `parent` directly keeps all its
        // `can_late_materialize` children virtual (materialized once at `parent`'s `Aggregate` in
        // `ops()`) instead of escaping them back into their defining loop.
        if !constraints.deferred_unpinned.is_empty() {
            let n_nodes = self.nodes.len();
            let mut is_candidate = vec![false; n_nodes];
            let mut any_candidate = false;
            for &(parent, _) in &constraints.deferred_unpinned {
                if !constraints.escaped[parent] {
                    is_candidate[parent] = true;
                    any_candidate = true;
                }
            }
            if any_candidate {
                let mut aggregate_defined = vec![false; n_nodes];
                let mut has_virtual_access = vec![false; n_nodes];
                for block in &func.blocks {
                    for op in block.all_ops() {
                        if let (Some(res), OpKind::Aggregate { .. }) = (op.result, &op.kind) {
                            if let Some(node) = self.node_of(res) {
                                if is_candidate[node] {
                                    aggregate_defined[node] = true;
                                }
                            }
                        }
                        match &op.kind {
                            OpKind::Field { base, .. }
                            | OpKind::SetField { base, .. }
                            | OpKind::Discriminant(base)
                            | OpKind::SetDiscriminant { base, .. }
                            | OpKind::Copy(base) => {
                                if let Some(node) = self.node_of(*base) {
                                    has_virtual_access[node] = true;
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(base),
                                ..
                            } => {
                                if let Some(node) = self.node_of(*base) {
                                    has_virtual_access[node] = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let mut edge_materialized = vec![false; n_nodes];
                for block in &func.blocks {
                    for (target, args) in block.term.edges() {
                        let target_params = &func.blocks[target].params;
                        for (pos, arg) in args.iter().enumerate() {
                            let Some(arg_node) = self.node_of(*arg) else {
                                continue;
                            };
                            if !is_candidate[arg_node] {
                                continue;
                            }
                            let param_virtual_same = target_params
                                .get(pos)
                                .and_then(|p| self.node_of(*p))
                                .is_some_and(|p| {
                                    !constraints.escaped[p] && self.same_shape(arg_node, p)
                                });
                            if !param_virtual_same {
                                edge_materialized[arg_node] = true;
                            }
                        }
                    }
                }
                for parent in 0..n_nodes {
                    if is_candidate[parent]
                        && aggregate_defined[parent]
                        && edge_materialized[parent]
                        && !has_virtual_access[parent]
                    {
                        constraints.seed_node(parent);
                    }
                }
                constraints.close_worklist(edges);
            }
        }
        // Any late-materializable child nested inside an unpinned field of a *virtual* parent must
        // still escape so the parent's merge/loop-header state carries a plain value rather than
        // `FieldVal::Node`. Escaped parents materialize the child directly in `ops()`.
        let deferred = std::mem::take(&mut constraints.deferred_unpinned);
        for (parent, child) in deferred {
            if !constraints.escaped[parent] {
                constraints.seed_node(child);
            }
        }
        constraints.close_worklist(edges);
    }

    /// Marks whatever `v` names — a node or a view's node — as needing a real object.
    #[inline]
    fn seed(&self, constraints: &mut EscapeConstraints, v: ValueId) {
        if let Some(node) = self.node_of(v) {
            constraints.seed_node(node);
        }
        if let Some(view) = self.view_of(v) {
            constraints.seed_node(view.node());
        }
    }

    fn same_shape(&self, a: NodeId, b: NodeId) -> bool {
        let (a, b) = (&self.nodes[a], &self.nodes[b]);
        a.shape == b.shape && a.layout == b.layout
    }

    /// The operands of `kind` a node or a view may sit in without escaping.
    ///
    /// Anything not listed here escapes, which is the point: a use this pass has never heard of
    /// falls through to the default arm and the object stays an object.
    fn allowed_uses(&self, op: &Op, func: &Func, table: &TypeTable) -> AllowedUses {
        let shape_of = |v| Shape::of(func, v);
        // A virtual field has one physical shape. Unsupported reads or writes leave the object
        // materialized; they cannot relabel its saved field values or introduce an implicit
        // conversion when a merge or copy reconstructs it.
        let field_ok = |base: ValueId, variant: &Option<u32>, field: u32, shape: Shape| -> bool {
            let Some(id) = self.node_of(base) else {
                return false;
            };
            let node = &self.nodes[id];
            let Some(slot) = node.slot_of(*variant, field) else {
                return false;
            };
            let v = match &node.layout {
                NodeLayout::MultiEnum(_) => variant.unwrap_or(0),
                NodeLayout::Single { variant: own, .. } => *own,
            };
            node.slots().get(slot) == Some(&shape)
                && candidates::field_reads_resolve(
                    table,
                    node.shape.ty,
                    v,
                    node.variant_arity(*variant),
                )
        };
        match &op.kind {
            OpKind::Copy(v) | OpKind::Move(v) => AllowedUses::single(
                *v,
                op.result
                    .is_some_and(|result| shape_of(result) == shape_of(*v)),
            ),
            OpKind::Discriminant(v) => AllowedUses::single(
                *v,
                self.node_of(*v).is_some_and(|id| {
                    op.result.is_some_and(|result| {
                        let shape = shape_of(result);
                        shape.carrier == Carrier::Baseline
                            && (self.nodes[id].enum_info().is_none()
                                || table.int_info(shape.ty).is_some())
                    })
                }),
            ),
            OpKind::SetDiscriminant { base, variant } => AllowedUses::single(
                *base,
                op.result.is_none()
                    && self.node_of(*base).is_some_and(|id| {
                        self.nodes[id]
                            .enum_info()
                            .is_some_and(|info| (*variant as usize) < info.variants.len())
                    }),
            ),
            OpKind::Field {
                base,
                variant,
                field,
            } => AllowedUses::single(
                *base,
                op.result
                    .is_some_and(|result| field_ok(*base, variant, *field, shape_of(result))),
            ),
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => AllowedUses::single(*base, field_ok(*base, variant, *field, shape_of(*v))),
            // A view was recorded during discovery exactly when its shape is one this pass
            // follows, so a recorded result is the whole condition.
            OpKind::BorrowView {
                root: Root::Value(root),
                ..
            } => AllowedUses::single(
                *root,
                op.result
                    .is_some_and(|result| self.view_of(result).is_some()),
            ),
            OpKind::Deref(pointer) => AllowedUses::single(
                *pointer,
                match (self.view_of(*pointer), op.result) {
                    // Through a whole-object view the result is the object itself.
                    (Some(ViewTarget::Whole(node)), Some(result)) => {
                        self.nodes[node].shape == shape_of(result)
                    }
                    (Some(ViewTarget::Field { node, field }), Some(result)) => {
                        self.nodes[node].slots().get(field as usize) == Some(&shape_of(result))
                    }
                    _ => false,
                },
            ),
            OpKind::StoreThrough { ptr, v } => match self.view_of(*ptr) {
                Some(ViewTarget::Field { node, field }) => {
                    let field_shape = self.nodes[node].slots().get(field as usize);
                    let ok = field_shape == Some(&shape_of(*v))
                        && field_shape.is_some_and(|s| !table.is_indirect(s.ty));
                    AllowedUses::single(*ptr, ok)
                }
                Some(ViewTarget::Whole(target_node)) => {
                    if let Some(src_node) = self.node_of(*v) {
                        if self.same_shape(target_node, src_node)
                            && !self.nodes[src_node]
                                .slots()
                                .iter()
                                .any(|field| table.needs_clone(field.ty))
                        {
                            AllowedUses::Two(*ptr, *v)
                        } else {
                            AllowedUses::None
                        }
                    } else if self.can_store_whole_value(target_node, *v, func, table) {
                        AllowedUses::One(*ptr)
                    } else {
                        AllowedUses::None
                    }
                }
                None => AllowedUses::None,
            },
            // A node in another node's field: the outer object holding it is what decides.
            // If the outer `Aggregate` is not a tracked node (e.g. a `[Word; 8]` array built
            // after an 80-round loop), an immutable scalar `Copy` struct can be materialized
            // right at this aggregate site without escaping its defining loop.
            OpKind::Aggregate { fields, .. } => {
                let mut out = AllowedUses::None;
                let push_allowed = |out: &mut AllowedUses, v: ValueId| match out {
                    AllowedUses::None => *out = AllowedUses::One(v),
                    AllowedUses::One(a) => *out = AllowedUses::Two(*a, v),
                    AllowedUses::Two(a, b) => *out = AllowedUses::Many(vec![*a, *b, v]),
                    AllowedUses::Many(list) => list.push(v),
                };
                match op.result.and_then(|r| self.node_of(r)) {
                    Some(parent) => {
                        for (index, v) in fields.iter().enumerate() {
                            // `None == None` would let a *view* sit here unnoticed, and the
                            // rewrite has no value to put in its place.
                            if matches!(
                                self.nested.get(&(parent, index as u32)),
                                Some(&child) if self.node_of(*v) == Some(child)
                            ) {
                                push_allowed(&mut out, *v);
                            }
                        }
                    }
                    None => {
                        for &v in fields {
                            if self
                                .node_of(v)
                                .is_some_and(|child| self.can_late_materialize(child, table))
                            {
                                push_allowed(&mut out, v);
                            }
                        }
                    }
                }
                out
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                v,
                ..
            } => AllowedUses::single(
                *v,
                op.result
                    .is_some_and(|result| self.view_of(result).is_some()),
            ),
            // `[u8; N]` to `uN`: the bytes are consumed one at a time, so the array never exists.
            OpKind::Cast {
                kind: CastKind::Transmute,
                v,
                to,
                ..
            } => AllowedUses::single(
                *v,
                self.node_of(*v).is_some_and(|node| {
                    op.result
                        .is_some_and(|result| shape_of(result) == Shape::baseline(*to))
                        && candidates::byte_array_transmute(table, self.nodes[node].shape.ty, *to)
                            .is_some()
                }),
            ),
            _ => AllowedUses::None,
        }
    }
}

/// The target a tracked view's path names: `[]` is the whole object, `[Field]` is one field
/// (behind the node's `Downcast` when it has one), and anything else is not tracked.
fn tracked_view(node_id: NodeId, path: &[Proj], node: &Node) -> Option<ViewTarget> {
    match path {
        [] => Some(ViewTarget::Whole(node_id)),
        [Proj::Field { field, .. }] => match &node.layout {
            NodeLayout::MultiEnum(_) => node.slot_of(None, *field).map(|slot| ViewTarget::Field {
                node: node_id,
                field: slot as u32,
            }),
            NodeLayout::Single { variant: 0, .. } => Some(ViewTarget::Field {
                node: node_id,
                field: *field,
            }),
            NodeLayout::Single { .. } => None,
        },
        [Proj::Downcast { variant: k }, Proj::Field { field, .. }] => match &node.layout {
            NodeLayout::MultiEnum(_) => {
                node.slot_of(Some(*k), *field)
                    .map(|slot| ViewTarget::Field {
                        node: node_id,
                        field: slot as u32,
                    })
            }
            NodeLayout::Single { variant, .. } if *k == *variant => Some(ViewTarget::Field {
                node: node_id,
                field: *field,
            }),
            NodeLayout::Single { .. } => None,
        },
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// The rewrite
// ---------------------------------------------------------------------------------------------

/// The whole rewrite. `None` means the function was in a shape the rewrite does not model, and the
/// caller keeps the original.
fn rewrite(func: &Func, table: &TypeTable, analysis: &Analysis, cfg: &Cfg) -> Option<(Func, u32)> {
    let mut rewriter = Rewriter {
        old: func,
        table,
        analysis,
        cfg,
        builder: FuncBuilder::new(func.item, func.sig.clone()),
        map: IndexVec::from_elem(None, func.values.len()),
        carriers: BTreeMap::new(),
        exit: vec![BTreeMap::new(); func.blocks.len()],
        merged: vec![Vec::new(); func.blocks.len()],
        live_in: live_nodes(func, analysis, cfg),
        constants: BTreeMap::new(),
        materialized: BTreeMap::new(),
        invoke_ops: BTreeMap::new(),
        params_added: 0,
    };
    rewriter.run()?;
    let mut built = rewriter.builder.finish();
    for (value, carrier) in rewriter.carriers {
        built.values[value].carrier = carrier;
    }
    // Eliminating a projection may alias an existing field, but cannot relabel it. Newly
    // generated fields already have their reconstruction shape, independently of their readers.
    for (old, new) in rewriter.map.iter_enumerated() {
        if let Some(new) = *new {
            if Shape::of(func, old) != Shape::of(&built, new) {
                return None;
            }
        }
    }
    built
        .verify_carriers(table, super::observed_carriers(func))
        .ok()?;
    Some((built, rewriter.params_added))
}

/// Backward node liveness over `active` nodes: `live_in[b]` contains every `node ∈ active`
/// defined outside `b` that is used (directly, via a tracked view, or via a nested parent) in `b`
/// or in a block reachable from `b`.
fn backward_node_liveness(
    func: &Func,
    analysis: &Analysis,
    cfg: &Cfg,
    active: &[bool],
) -> NodeBitMatrix {
    let blocks = func.blocks.len();
    let n_nodes = analysis.nodes.len();
    let mut live_in = NodeBitMatrix::new(blocks, n_nodes);
    let words = live_in.words;
    if words == 0 {
        return live_in;
    }
    let has_nested = !analysis.nested.is_empty();
    let nested_children: Vec<Vec<NodeId>> = if has_nested {
        let mut children = vec![Vec::new(); n_nodes];
        for (&(parent, _), &child) in &analysis.nested {
            if active[child] {
                children[parent].push(child);
            }
        }
        children
    } else {
        Vec::new()
    };
    let mut used = NodeBitMatrix::new(blocks, n_nodes);
    let mut defined = NodeBitMatrix::new(blocks, n_nodes);
    for (node, &is_active) in active.iter().enumerate() {
        if is_active {
            let bi = analysis.nodes[node].block.0 as usize;
            if bi < blocks {
                defined.insert(bi, node);
            }
        }
    }
    let mut work: Vec<NodeId> = Vec::new();
    for &id in &cfg.doms.rpo {
        let bi = id.0 as usize;
        let block = &func.blocks[id];
        work.clear();
        let mut record = |v: ValueId| {
            if let Some(n) = analysis.node_of(v) {
                if active[n] && used.insert(bi, n) && has_nested {
                    work.push(n);
                }
            }
            if let Some(view) = analysis.view_of(v) {
                let n = view.node();
                if active[n] && used.insert(bi, n) && has_nested {
                    work.push(n);
                }
            }
        };
        for op in block.all_ops() {
            op.kind.for_each_use(&mut record);
        }
        block.term.for_each_use(record);
        // Close `used[bi]` under nested children so any parent use keeps its nested children live.
        if has_nested {
            while let Some(parent) = work.pop() {
                for &child in &nested_children[parent] {
                    if used.insert(bi, child) {
                        work.push(child);
                    }
                }
            }
        }
    }
    loop {
        let mut changed = false;
        for &id in cfg.doms.rpo.iter().rev() {
            let bi = id.0 as usize;
            let row = bi * words;
            let succs = &cfg.doms.succs[id];
            for w in 0..words {
                let mut next = used.bits[row + w];
                for &succ in succs {
                    next |= live_in.bits[succ.0 as usize * words + w];
                }
                next &= !defined.bits[row + w];
                let slot = &mut live_in.bits[row + w];
                if *slot != next {
                    *slot = next;
                    changed = true;
                }
            }
        }
        if !changed {
            return live_in;
        }
    }
}

/// The live-node dataflow: which virtual nodes have field values on entry to each block.
///
/// Intersects strict forward dominance ("created in a block that strictly dominates this one")
/// with backward liveness ("reachable from this block to an actual use"), so dead virtual nodes
/// never acquire superfluous merge/unwind block parameters.
fn live_nodes(func: &Func, analysis: &Analysis, cfg: &Cfg) -> Vec<Vec<NodeId>> {
    let blocks = func.blocks.len();
    let n_nodes = analysis.nodes.len();
    let mut result: Vec<Vec<NodeId>> = vec![Vec::new(); blocks];
    if n_nodes == 0 {
        return result;
    }
    let can_reuse_invoke_bwd = analysis.invoke_bwd_live.is_some()
        && !analysis.nested.iter().any(|(&(parent, _), &child)| {
            analysis.is_escaped(parent) && !analysis.is_escaped(child)
        });
    let owned_bwd;
    let bwd = if can_reuse_invoke_bwd {
        analysis
            .invoke_bwd_live
            .as_ref()
            .expect("checked invoke_bwd_live is_some")
    } else {
        let active: Vec<bool> = (0..n_nodes).map(|n| !analysis.is_escaped(n)).collect();
        owned_bwd = backward_node_liveness(func, analysis, cfg, &active);
        &owned_bwd
    };
    for &id in &cfg.doms.rpo {
        if id.0 == 0 {
            continue;
        }
        let bi = id.0 as usize;
        for node in bwd.iter_block(bi) {
            if analysis.is_escaped(node) {
                continue;
            }
            let def_block = analysis.nodes[node].block;
            if def_block != id && cfg.doms.dominates(def_block, id) {
                result[bi].push(node);
            }
        }
    }
    result
}

struct Rewriter<'a> {
    old: &'a Func,
    table: &'a TypeTable,
    analysis: &'a Analysis,
    cfg: &'a Cfg,
    builder: FuncBuilder,
    /// Old value to new value, for every value that survives.
    map: IndexVec<ValueId, Option<ValueId>>,
    /// Explicit carriers of retained values and generated field parameters. Other generated
    /// scalar operations use the builder's baseline carrier.
    carriers: BTreeMap<ValueId, Carrier>,
    /// Per block, the field values of every live node on exit.
    exit: Vec<State>,
    /// Per block, the merged nodes it takes parameters for and which of their fields are passed on
    /// every incoming edge.
    merged: Vec<Vec<(NodeId, Vec<bool>)>>,
    live_in: Vec<Vec<NodeId>>,
    /// The bit pattern of every scalar constant the rewrite has a *new* value for, which is what
    /// lets a `[u8; N]` of literals become one literal rather than a chain of shifts.
    constants: BTreeMap<ValueId, u128>,
    /// Per predecessor block, the real object built for a virtual node one of its edges passes
    /// into a real parameter — one `Aggregate` per block however many edges share it.
    materialized: BTreeMap<(RBlockId, NodeId), ValueId>,
    /// Remapped protected ops for `RTerm::Invoke` blocks, prepared during the RPO op walk so
    /// their result values are mapped before `normal` successors run.
    invoke_ops: BTreeMap<RBlockId, InvokeOp>,
    params_added: u32,
}

/// One field of a live node: an ordinary value, or another node this one holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FieldVal {
    Value(ValueId),
    Node(NodeId),
}

impl FieldVal {
    /// The value this field is, when it is one. A nested node is not a value at all, so anything
    /// that needs one — a block argument, a `Deref` result — fails the rewrite instead.
    fn value(self) -> Option<ValueId> {
        match self {
            FieldVal::Value(value) => Some(value),
            FieldVal::Node(_) => None,
        }
    }
}

/// A live node's field values in one block's state.
type State = BTreeMap<NodeId, Vec<FieldVal>>;

impl Rewriter<'_> {
    fn run(&mut self) -> Option<()> {
        for _ in 1..self.old.blocks.len() {
            self.builder.block();
        }
        for cell in &self.old.cells {
            self.builder.cell(cell.ty, cell.boxed, cell.origin);
        }
        for param in self.old.blocks[FuncBuilder::ENTRY].params.clone() {
            let def = self.old.values[param];
            let new = self.builder.param(def.ty, def.origin);
            self.retain(param, new);
        }
        let rpo = self.cfg.doms.rpo.clone();
        for id in &rpo {
            let mut state = self.enter(*id)?;
            self.ops(*id, &mut state)?;
            self.exit[id.0 as usize] = state;
        }
        // Terminators last: an edge needs the target's parameter layout, which is decided when
        // the target is walked, and a back edge's target is walked first.
        for id in &rpo {
            let term = self.term(*id)?;
            self.builder.terminate(*id, term);
        }
        Some(())
    }

    /// The block's parameters, and the field values every live node enters it with.
    fn enter(&mut self, id: RBlockId) -> Option<State> {
        let mut state = State::new();
        if id.0 == 0 {
            return Some(state);
        }
        let (processed, header) = self.incoming_blocks(id);
        for param in self.old.blocks[id].params.clone() {
            let def = self.old.values[param];
            match self.analysis.live_node(param) {
                Some(node) => {
                    let values = self.fresh_params(id, node, def.origin);
                    state.insert(node, values);
                }
                None => {
                    let new = self.builder.block_param(id, def.ty, def.origin);
                    self.retain(param, new);
                }
            }
        }
        if processed.is_empty() {
            return Some(state);
        }
        let live_nodes = std::mem::take(&mut self.live_in[id.0 as usize]);
        for node in live_nodes {
            let arity = self.analysis.arity(node);
            let origin = self.old.values[self.analysis.nodes[node].def].origin;
            let mut flags = Vec::with_capacity(arity);
            let mut values = Vec::with_capacity(arity);
            for field in 0..arity {
                let mut incoming = Vec::with_capacity(processed.len());
                for pred in &processed {
                    incoming.push(*self.exit[pred.0 as usize].get(&node)?.get(field)?);
                }
                let first = *incoming.first()?;
                if (!header || !self.analysis.mutated_nodes[node])
                    && incoming.iter().all(|value| *value == first)
                {
                    flags.push(false);
                    values.push(first);
                } else {
                    // A parameter carries a value; a nested node cannot be one, so a slot holding
                    // one that reaches a merge is a shape the rewrite does not model.
                    incoming
                        .iter()
                        .map(|value| value.value())
                        .collect::<Option<Vec<_>>>()?;
                    let shape = self.analysis.nodes[node].slots()[field];
                    flags.push(true);
                    values.push(FieldVal::Value(self.field_param(id, shape, origin)));
                    self.params_added += 1;
                }
            }
            self.merged[id.0 as usize].push((node, flags));
            state.insert(node, values);
        }
        Some(state)
    }

    /// The reachable predecessors of `id` already walked, and whether any is a back edge — which
    /// makes `id` a loop header, whose every live field takes a parameter.
    fn incoming_blocks(&self, id: RBlockId) -> (Vec<RBlockId>, bool) {
        let order = |block: RBlockId| self.cfg.doms.order[block];
        let mut processed = Vec::new();
        let mut header = false;
        for pred in self.cfg.reachable_preds(id) {
            if order(pred) < order(id) {
                processed.push(pred);
            } else {
                header = true;
            }
        }
        (processed, header)
    }

    /// One block parameter per field of `node`.
    fn fresh_params(&mut self, id: RBlockId, node: NodeId, origin: OriginId) -> Vec<FieldVal> {
        let fields = self.analysis.nodes[node].slots().to_vec();
        self.params_added += fields.len() as u32;
        fields
            .into_iter()
            .map(|shape| FieldVal::Value(self.field_param(id, shape, origin)))
            .collect()
    }

    fn field_param(&mut self, id: RBlockId, shape: Shape, origin: OriginId) -> ValueId {
        let value = self.builder.block_param(id, shape.ty, origin);
        self.carriers.insert(value, shape.carrier);
        value
    }

    /// A freshly emitted retained definition keeps its selected carrier. Projection aliases
    /// bypass this method because their field's carrier is already fixed.
    fn retain(&mut self, old: ValueId, new: ValueId) {
        self.carriers.insert(new, self.old.values[old].carrier);
        self.map[old] = Some(new);
    }

    fn shape(&self, value: ValueId) -> Shape {
        let mut shape = Shape::of(self.builder.func(), value);
        if let Some(carrier) = self.carriers.get(&value) {
            shape.carrier = *carrier;
        }
        shape
    }

    /// Current initialized fields in the exact shape their merge or materializer expects.
    fn field_values(&self, node: NodeId, state: &State) -> Option<Vec<ValueId>> {
        let values = state.get(&node)?;
        let fields = self.analysis.nodes[node].slots();
        if values.len() != fields.len() {
            return None;
        }
        values
            .iter()
            .zip(fields)
            .map(|(value, shape)| {
                let value = value.value()?;
                (self.shape(value) == *shape).then_some(value)
            })
            .collect()
    }

    #[inline]
    fn value(&self, old: ValueId) -> Option<ValueId> {
        self.map.get(old).copied().flatten()
    }

    /// [`Rewriter::value`] over an optional operand: `None` stays `None`, and a value that did not
    /// survive fails the rewrite.
    fn optional(&self, old: Option<ValueId>) -> Option<Option<ValueId>> {
        match old {
            Some(old) => Some(Some(self.value(old)?)),
            None => Some(None),
        }
    }

    /// Walks a block's operations, updating the state and emitting what survives.
    fn ops(&mut self, id: RBlockId, state: &mut State) -> Option<()> {
        for position in 0..self.old.blocks[id].plain_ops.len() {
            let op = self.old.blocks[id].plain_ops[position].clone();
            if let Some(result) = op.result {
                // A definition of a virtual node: the object is never built.
                if let Some(node) = self.analysis.live_node(result) {
                    if self.define(id, node, result, &op.kind, state)? {
                        continue;
                    }
                }
                // A view of a node that stayed virtual is not a value at all. A view of one that
                // escaped is an ordinary reference to an ordinary object, and is emitted as it
                // stands — dropping it would leave its uses with nothing to read.
                if self.analysis.live_view(result).is_some() {
                    continue;
                }
            }
            if self.consume(id, &op, state)? {
                continue;
            }
            let mut kind = op.kind.clone();
            if let OpKind::Aggregate { fields, .. } = &mut kind {
                for field in fields.iter_mut() {
                    if let Some(new) = self.value(*field) {
                        *field = new;
                    } else {
                        let child = self.analysis.live_node(*field)?;
                        *field = self.materialize_at(id, child, state)?;
                    }
                }
            } else {
                self.remap(&mut kind)?;
            }
            match op.result {
                Some(result) => {
                    let ty = self.old.values[result].ty;
                    let bits = match kind {
                        OpKind::Const(ConstTree::Scalar { bits, .. }) => Some(bits),
                        _ => None,
                    };
                    let new = self.builder.op(id, kind, ty, op.origin);
                    if let Some(bits) = bits {
                        self.constants.insert(new, bits);
                    }
                    self.retain(result, new);
                }
                None => self.builder.effect(id, kind, op.origin),
            }
        }
        if let RTerm::Invoke { op, .. } = &self.old.blocks[id].term {
            let mut kind = op.kind.clone();
            self.remap(&mut kind)?;
            let new_result = match op.result {
                Some(old_res) => {
                    let ty = self.old.values[old_res].ty;
                    let new_res = self.builder.value(ty, op.origin);
                    self.retain(old_res, new_res);
                    Some(new_res)
                }
                None => None,
            };
            let invoke_op = InvokeOp::try_from_op(Op {
                result: new_result,
                origin: op.origin,
                kind,
            })
            .ok()?;
            self.invoke_ops.insert(id, invoke_op);
        }
        Some(())
    }

    fn emit_const(
        &mut self,
        id: RBlockId,
        tree: ConstTree,
        ty: TypeId,
        origin: OriginId,
    ) -> ValueId {
        let bits = match tree {
            ConstTree::Scalar { bits, .. } => Some(bits),
            _ => None,
        };
        let value = self.builder.op(id, OpKind::Const(tree), ty, origin);
        if let Some(bits) = bits {
            self.constants.insert(value, bits);
        }
        value
    }

    fn define_enum_slots(
        &mut self,
        id: RBlockId,
        info: &EnumInfo,
        active_variant: u32,
        active_values: Vec<ValueId>,
        origin: OriginId,
    ) -> Option<Vec<FieldVal>> {
        let active = active_variant as usize;
        let vinfo = info.variants.get(active)?;
        if active_values.len() != vinfo.fields.len() {
            return None;
        }
        let mut out =
            Vec::with_capacity(1 + info.variants.iter().map(|v| v.fields.len()).sum::<usize>());
        let tag_tree = ConstTree::Scalar {
            bits: mask(vinfo.logical_discr as u128, info.discr_bytes),
            bytes: info.discr_bytes,
        };
        out.push(FieldVal::Value(self.emit_const(
            id,
            tag_tree,
            info.discr_ty,
            origin,
        )));
        for (idx, variant) in info.variants.iter().enumerate() {
            if idx == active {
                out.extend(active_values.iter().copied().map(FieldVal::Value));
            } else {
                for &field_ty in &variant.fields {
                    let default_tree = default_const_tree(self.table, field_ty)?;
                    let val = self.emit_const(id, default_tree, field_ty, origin);
                    out.push(FieldVal::Value(val));
                }
            }
        }
        Some(out)
    }

    /// A node's creation site. Returns whether the op was consumed.
    fn define(
        &mut self,
        id: RBlockId,
        node: NodeId,
        result: ValueId,
        kind: &OpKind,
        state: &mut State,
    ) -> Option<bool> {
        let origin = self.old.values[result].origin;
        let fields = self.analysis.nodes[node].slots().to_vec();
        let enum_info = self.analysis.nodes[node].enum_info().cloned();
        let deref_from = match self.analysis.nodes[node].origin {
            NodeOrigin::DerefEnum(src) => Some(src),
            NodeOrigin::Direct | NodeOrigin::CopyOf(_) => None,
        };
        let values: Vec<FieldVal> = match kind {
            OpKind::Aggregate {
                variant, fields, ..
            } => {
                if let Some(info) = enum_info.as_ref() {
                    let mapped = fields
                        .iter()
                        .map(|f| self.value(*f))
                        .collect::<Option<Vec<_>>>()?;
                    self.define_enum_slots(id, info, *variant, mapped, origin)?
                } else {
                    fields
                        .iter()
                        .enumerate()
                        .map(|(index, field)| {
                            // A field the analysis pinned to a node is that node, already in the state.
                            match self.analysis.nested.get(&(node, index as u32)) {
                                Some(&child) if self.analysis.live_node(*field) == Some(child) => {
                                    Some(FieldVal::Node(child))
                                }
                                _ => self.value(*field).map(FieldVal::Value),
                            }
                        })
                        .collect::<Option<_>>()?
                }
            }
            OpKind::Const(tree) => {
                let (variant, trees) = match tree {
                    ConstTree::Aggregate(trees) => (0, trees.clone()),
                    ConstTree::Variant { variant, fields } => (*variant, fields.clone()),
                    _ => return Some(false),
                };
                if let Some(info) = enum_info.as_ref() {
                    let vinfo = info.variants.get(variant as usize)?;
                    if trees.len() != vinfo.fields.len() {
                        return None;
                    }
                    let active_values: Vec<ValueId> = trees
                        .into_iter()
                        .zip(&vinfo.fields)
                        .map(|(t, &ty)| self.emit_const(id, t, ty, origin))
                        .collect();
                    self.define_enum_slots(id, info, variant, active_values, origin)?
                } else {
                    trees
                        .into_iter()
                        .zip(&fields)
                        .map(|(tree, shape)| {
                            FieldVal::Value(self.emit_const(id, tree, shape.ty, origin))
                        })
                        .collect()
                }
            }
            // A copy of a node that is still virtual shares its field values; a copy of one that
            // escaped reads them back out of the real object.
            OpKind::Copy(source) => match self.analysis.live_node(*source) {
                Some(from) => state.get(&from)?.clone(),
                None => {
                    if enum_info.is_some() {
                        return None;
                    }
                    let base = self.value(*source)?;
                    let downcast = self.analysis.nodes[node].downcast();
                    fields
                        .iter()
                        .enumerate()
                        .map(|(field, shape)| {
                            let read = self.builder.op(
                                id,
                                OpKind::Field {
                                    base,
                                    variant: downcast,
                                    field: field as u32,
                                },
                                shape.ty,
                                origin,
                            );
                            // The aggregate `Copy` cloned this field even when its JavaScript
                            // representation has identity (fat pointers and nested products).
                            let copied = self.builder.op(id, OpKind::Copy(read), shape.ty, origin);
                            FieldVal::Value(copied)
                        })
                        .collect()
                }
            },
            OpKind::Deref(_) if deref_from.is_some() => state.get(&deref_from?)?.clone(),
            // A move renames, a deref of a whole-object view reads it, and a `Field` naming a
            // nested node names the node: either way it is already in the state under this id.
            OpKind::Move(_) | OpKind::Deref(_) => return Some(true),
            OpKind::Field { base, field, .. } => {
                let base = self.analysis.live_node(*base)?;
                let slot = *state.get(&base)?.get(*field as usize)?;
                return (slot == FieldVal::Node(node)).then_some(true);
            }
            _ => return Some(false),
        };
        if values.len() != fields.len() {
            return None;
        }
        for (value, shape) in values.iter().zip(&fields) {
            let actual = match value {
                FieldVal::Value(value) => self.shape(*value),
                FieldVal::Node(node) => self.analysis.nodes[*node].shape,
            };
            if actual != *shape {
                return None;
            }
        }
        state.insert(node, values);
        Some(true)
    }

    /// An op that reads or writes a virtual node. Returns whether it was consumed.
    fn consume(&mut self, id: RBlockId, op: &Op, state: &mut State) -> Option<bool> {
        match &op.kind {
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let Some(node) = self.analysis.live_node(*base) else {
                    return Some(false);
                };
                let slot = self.analysis.nodes[node].slot_of(*variant, *field)?;
                let value = state.get(&node)?.get(slot)?.value()?;
                self.map[op.result?] = Some(value);
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                let Some(node) = self.analysis.live_node(*base) else {
                    return Some(false);
                };
                let slot = self.analysis.nodes[node].slot_of(*variant, *field)?;
                let value = FieldVal::Value(self.value(*v)?);
                *state.get_mut(&node)?.get_mut(slot)? = value;
            }
            OpKind::Deref(pointer) => {
                let Some(ViewTarget::Field { node, field }) = self.analysis.live_view(*pointer)
                else {
                    return Some(false);
                };
                let value = state.get(&node)?.get(field as usize)?.value()?;
                self.map[op.result?] = Some(value);
            }
            OpKind::StoreThrough { ptr, v } => match self.analysis.live_view(*ptr) {
                Some(ViewTarget::Field { node, field }) => {
                    let value = FieldVal::Value(self.value(*v)?);
                    *state.get_mut(&node)?.get_mut(field as usize)? = value;
                }
                Some(ViewTarget::Whole(target_node)) => {
                    if let Some(src_node) = self.analysis.live_node(*v) {
                        if !self.analysis.same_shape(target_node, src_node) {
                            return Some(false);
                        }
                        let new_slots = state.get(&src_node)?.clone();
                        *state.get_mut(&target_node)? = new_slots;
                    } else if self.analysis.nodes[target_node].enum_info().is_none() {
                        let base = self.value(*v)?;
                        let downcast = self.analysis.nodes[target_node].downcast();
                        let fields = self.analysis.nodes[target_node].slots().to_vec();
                        let new_slots: Vec<FieldVal> = fields
                            .iter()
                            .enumerate()
                            .map(|(field, shape)| {
                                let read = self.builder.op(
                                    id,
                                    OpKind::Field {
                                        base,
                                        variant: downcast,
                                        field: field as u32,
                                    },
                                    shape.ty,
                                    op.origin,
                                );
                                FieldVal::Value(read)
                            })
                            .collect();
                        *state.get_mut(&target_node)? = new_slots;
                    } else {
                        return Some(false);
                    }
                }
                None => return Some(false),
            },
            OpKind::Discriminant(base) => {
                let Some(node) = self.analysis.live_node(*base) else {
                    return Some(false);
                };
                let result = op.result?;
                let ty = self.old.values[result].ty;
                match self.analysis.nodes[node].layout.clone() {
                    NodeLayout::MultiEnum(info) => {
                        let tag = state.get(&node)?.first()?.value()?;
                        let out = if ty == info.discr_ty {
                            tag
                        } else {
                            self.table.int_info(ty)?;
                            self.builder.op(
                                id,
                                OpKind::Cast {
                                    kind: CastKind::IntToInt,
                                    v: tag,
                                    from: info.discr_ty,
                                    to: ty,
                                },
                                ty,
                                op.origin,
                            )
                        };
                        self.map[result] = Some(out);
                    }
                    NodeLayout::Single { variant, .. } => {
                        let (_, bits) = self.table.int_info(ty)?;
                        let node_ty = self.analysis.nodes[node].shape.ty;
                        let discriminant = self.table.logical_discriminant(node_ty, variant)?;
                        let bytes = (bits / 8) as u8;
                        let kind = OpKind::Const(ConstTree::Scalar {
                            bits: mask(discriminant as u128, bytes),
                            bytes,
                        });
                        let new = self.builder.op(id, kind, ty, op.origin);
                        self.map[result] = Some(new);
                    }
                }
            }
            OpKind::SetDiscriminant { base, variant } => {
                let Some(node) = self.analysis.live_node(*base) else {
                    return Some(false);
                };
                let Some(info) = self.analysis.nodes[node].enum_info().cloned() else {
                    return Some(false);
                };
                let discr = info.variants.get(*variant as usize)?.logical_discr;
                let tag_tree = ConstTree::Scalar {
                    bits: mask(discr as u128, info.discr_bytes),
                    bytes: info.discr_bytes,
                };
                let new_tag = self.emit_const(id, tag_tree, info.discr_ty, op.origin);
                *state.get_mut(&node)?.get_mut(0)? = FieldVal::Value(new_tag);
            }
            OpKind::Cast {
                kind: CastKind::Transmute,
                v,
                to,
                ..
            } => {
                let Some(node) = self.analysis.live_node(*v) else {
                    return Some(false);
                };
                let ty = self.analysis.nodes[node].shape.ty;
                let Some((element, bits)) = candidates::byte_array_transmute(self.table, ty, *to)
                else {
                    return Some(false);
                };
                let bytes: Vec<ValueId> = state
                    .get(&node)?
                    .iter()
                    .map(|field| field.value())
                    .collect::<Option<_>>()?;
                let result = op.result?;
                let value = self.bytes_to_int(id, &bytes, (element, *to, bits), op.origin)?;
                self.map[result] = Some(value);
            }
            _ => return Some(false),
        }
        Some(true)
    }

    /// `bytes[0] | bytes[1] << 8 | ..`, the chain `js/unsize.rs::bytes_to_int` prints for a real
    /// array, over the values that array would have held.
    fn bytes_to_int(
        &mut self,
        id: RBlockId,
        bytes: &[ValueId],
        types: (TypeId, TypeId, u32),
        origin: OriginId,
    ) -> Option<ValueId> {
        let (element, to, bits) = types;
        let width = (bits / 8) as usize;
        // Every byte is a literal: fold the whole chain into one constant (for example,
        // `u32::from_le_bytes([..])` over a constant array).
        let literals: Option<Vec<u128>> = bytes
            .get(..width)?
            .iter()
            .map(|byte| self.constants.get(byte).copied())
            .collect();
        if let Some(literals) = literals {
            let folded = literals
                .iter()
                .enumerate()
                .fold(0u128, |acc, (index, byte)| {
                    acc | (mask(*byte, 1) << (index * 8))
                });
            let kind = OpKind::Const(ConstTree::Scalar {
                bits: folded,
                bytes: width as u8,
            });
            let value = self.builder.op(id, kind, to, origin);
            self.constants.insert(value, folded);
            return Some(value);
        }
        let widen = |rewriter: &mut Self, byte: ValueId| {
            rewriter.builder.op(
                id,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: byte,
                    from: element,
                    to,
                },
                to,
                origin,
            )
        };
        // `bytes` already holds *new* value ids: the state is built as the rewrite goes.
        let first = *bytes.first()?;
        let mut combined = widen(self, first);
        for index in 1..(bits / 8) as usize {
            let byte = *bytes.get(index)?;
            let wide = widen(self, byte);
            // The shift amount is spelled at the shifted type, so a `BigInt` target gets a
            // `BigInt` literal without this pass having to find a `u32` in the table.
            let amount = self.builder.op(
                id,
                OpKind::Const(ConstTree::Scalar {
                    bits: (index * 8) as u128,
                    bytes: (bits / 8) as u8,
                }),
                to,
                origin,
            );
            let shifted = self.builder.op(
                id,
                OpKind::Binary {
                    op: BinaryOp::Shl,
                    l: wide,
                    r: amount,
                    ty: to,
                },
                to,
                origin,
            );
            combined = self.builder.op(
                id,
                OpKind::Binary {
                    op: BinaryOp::BitOr,
                    l: combined,
                    r: shifted,
                    ty: to,
                },
                to,
                origin,
            );
        }
        Some(combined)
    }

    fn term(&mut self, id: RBlockId) -> Option<RTerm> {
        Some(match self.old.blocks[id].term.clone() {
            RTerm::Goto(target) => {
                let args = self.edge(id, target.block, &target.args)?;
                RTerm::Goto(BlockTarget::new(target.block, args))
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => RTerm::Switch {
                scrut: self.value(scrut)?,
                scrut_ty,
                cases: cases
                    .iter()
                    .map(|case| {
                        let args = self.edge(id, case.target.block, &case.target.args)?;
                        Some(SwitchCase::new(
                            case.value,
                            BlockTarget::new(case.target.block, args),
                        ))
                    })
                    .collect::<Option<_>>()?,
                default: BlockTarget::new(
                    default.block,
                    self.edge(id, default.block, &default.args)?,
                ),
            },
            RTerm::Invoke { normal, unwind, .. } => {
                let op = self.invoke_ops.remove(&id)?;
                let normal_args = self.edge(id, normal.block, &normal.args)?;
                let unwind_args = self.edge(id, unwind.block, &unwind.args)?;
                RTerm::Invoke {
                    op: Box::new(op),
                    normal: BlockTarget::new(normal.block, normal_args),
                    unwind: BlockTarget::new(unwind.block, unwind_args),
                }
            }
            RTerm::Return(v) => RTerm::Return(match v {
                Some(old) => Some(if let Some(new) = self.value(old) {
                    new
                } else {
                    let node = self.analysis.live_node(old)?;
                    self.materialize(id, node)?
                }),
                None => None,
            }),
            RTerm::Throw(v) => RTerm::Throw(self.optional(v)?),
            RTerm::Unreachable => RTerm::Unreachable,
        })
    }

    /// The arguments one edge passes: the surviving originals, then the merged nodes' fields.
    ///
    /// A virtual node passed into a parameter that is *not* virtual — escaped for its own
    /// reasons, of another shape, or no node at all — is materialized here rather than escaping
    /// everywhere: the edge gets a real object built from the node's exit-state fields.
    fn edge(&mut self, from: RBlockId, to: RBlockId, args: &[ValueId]) -> Option<Vec<ValueId>> {
        let mut out = Vec::with_capacity(args.len());
        for (position, param) in self.old.blocks[to].params.iter().enumerate() {
            let arg = *args.get(position)?;
            match self.analysis.live_node(*param) {
                Some(target) => {
                    let node = self.analysis.live_node(arg)?;
                    if !self.analysis.same_shape(node, target) {
                        return None;
                    }
                    out.extend(self.field_values(node, &self.exit[from.0 as usize])?);
                }
                None => match self.analysis.live_node(arg) {
                    Some(node) => {
                        if self.analysis.nodes[node].shape != Shape::of(self.old, *param) {
                            return None;
                        }
                        out.push(self.materialize(from, node)?);
                    }
                    None => out.push(self.value(arg)?),
                },
            }
        }
        for (node, flags) in self.merged[to.0 as usize].clone() {
            let values = self.exit[from.0 as usize].get(&node)?;
            for (field, passed) in flags.iter().enumerate() {
                if *passed {
                    let value = values.get(field)?.value()?;
                    if self.shape(value) != self.analysis.nodes[node].slots()[field] {
                        return None;
                    }
                    out.push(value);
                }
            }
        }
        Some(out)
    }

    /// The real object for a virtual node an edge passes into a real parameter: an `Aggregate`
    /// over the node's exit-state field values, built once per predecessor block.
    ///
    /// The node itself stays virtual. This is a by-value snapshot at the edge — exactly what the
    /// per-field parameters of a virtual merge already pass — boxed because the consumer needs a
    /// real object. Its fields are always plain values: a node used as a block argument has its
    /// slots unpinned during the analysis, so a nested node never sits in one (the `?` on
    /// `value()` is the backstop, and fails the rewrite rather than guessing).
    fn materialize(&mut self, from: RBlockId, node: NodeId) -> Option<ValueId> {
        if let Some(&value) = self.materialized.get(&(from, node)) {
            return Some(value);
        }
        let fields = self.field_values(node, &self.exit[from.0 as usize])?;
        let info = &self.analysis.nodes[node];
        // Aggregate construction implements the baseline layout. A different outer carrier
        // needs its own constructor or a proven explicit adapter before it can be virtualized.
        if info.shape.carrier != Carrier::Baseline {
            return None;
        }
        let (variant, fields) = match &info.layout {
            NodeLayout::MultiEnum(ei) => {
                let tag_val = *fields.first()?;
                let tag_bits = self.constants.get(&tag_val).copied()?;
                let mut found = None;
                for (v_idx, vinfo) in ei.variants.iter().enumerate() {
                    if mask(vinfo.logical_discr as u128, ei.discr_bytes) == tag_bits {
                        if found.is_some() {
                            return None;
                        }
                        found = Some((
                            v_idx as u32,
                            fields[vinfo.slot_offset..vinfo.slot_offset + vinfo.fields.len()]
                                .to_vec(),
                        ));
                    }
                }
                found?
            }
            NodeLayout::Single { variant, .. } => (*variant, fields),
        };
        let kind = OpKind::Aggregate {
            ty: info.shape.ty,
            variant,
            active_field: None,
            fields,
        };
        let def = self.old.values[info.def];
        let value = self.builder.op(from, kind, def.ty, def.origin);
        self.materialized.insert((from, node), value);
        Some(value)
    }

    /// Materializes a virtual single-variant baseline node from the current mid-block `state`
    /// right before an escaping `OpKind::Aggregate`.
    fn materialize_at(&mut self, block: RBlockId, node: NodeId, state: &State) -> Option<ValueId> {
        let fields = self.field_values(node, state)?;
        let info = &self.analysis.nodes[node];
        let NodeLayout::Single { variant, .. } = info.layout else {
            return None;
        };
        if info.shape.carrier != Carrier::Baseline {
            return None;
        }
        let kind = OpKind::Aggregate {
            ty: info.shape.ty,
            variant,
            active_field: None,
            fields,
        };
        let def = self.old.values[info.def];
        Some(self.builder.op(block, kind, def.ty, def.origin))
    }

    /// Rewrites every value an op reads to its new id.
    fn remap(&self, kind: &mut OpKind) -> Option<()> {
        let mut all_mapped = true;
        kind.for_each_use(|v| {
            if self.value(v).is_none() {
                all_mapped = false;
            }
        });
        if !all_mapped {
            return None;
        }
        kind.visit_values_mut(|v| {
            if let Some(new) = self.value(*v) {
                *v = new;
            }
        });
        Some(())
    }
}

#[cfg(test)]
mod tests;
