//! Lowers scalarized raw-pointer slice loops (`while ptr != end { ... ptr = ptr.add(1) }`) to
//! checked integer cursors.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::jir::interns::Interns;
use crate::jir::repr::{
    BlockTarget, Carrier, Func, FuncMut, Op, OpKind, Proj, RAssertMessage, RBlock, RBlockId,
    RCallee, RTerm, Root, SwitchCase, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, TypeId, UnaryOp,
};
use crate::jir::types::{AdtKind, IntRepr, IntWidth, IteratorIdentity, TypeKind};
use crate::jir::{OriginId, TypeTable};
use mires_object::index_vec::IndexVec;

use super::cfg::{Cfg, DefUse, ValueDef};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SliceIteratorLoop {
    #[cfg(test)]
    pub(crate) adapter: IteratorIdentity,
    pub(crate) preheader: RBlockId,
    pub(crate) header: RBlockId,
    pub(crate) direct: RBlockId,
    pub(crate) body: RBlockId,
    pub(crate) exit: RBlockId,
    pub(crate) source: ValueId,
    pub(crate) len: ValueId,
    pub(crate) bound_len: ValueId,
    pub(crate) cursor: ValueId,
    pub(crate) body_cursor: ValueId,
    pub(crate) next: ValueId,
    #[cfg(test)]
    pub(crate) enumerate_index: ValueId,
    #[cfg(test)]
    pub(crate) byte: Option<ValueId>,
    #[cfg(test)]
    pub(crate) byte_ty: TypeId,
    #[cfg(test)]
    pub(crate) cursor_ty: TypeId,
}

impl SliceIteratorLoop {
    pub(crate) fn to_witness(&self) -> super::witness::AnchoredWitness {
        super::witness::AnchoredWitness::SliceCursorLoop {
            preheader: self.preheader,
            header: self.header,
            direct: self.direct,
            body: self.body,
            exit: self.exit,
            source: self.source,
            len: self.len,
            bound_len: self.bound_len,
            cursor: self.cursor,
            body_cursor: self.body_cursor,
            next: self.next,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Adapter {
    Plain,
    Enumerate { old_index: ValueId },
}

impl Adapter {
    const fn old_index(self) -> Option<ValueId> {
        match self {
            Self::Plain => None,
            Self::Enumerate { old_index } => Some(old_index),
        }
    }
}

/// How the scalarized loop body accesses the current slice element.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ItemAccess {
    /// Direct immutable `Deref(ptr)` without an intermediate `&T` borrow.
    ByValue { old_item: ValueId },
    /// Element reference (`&T` / `&mut T`) — either from an explicit `BorrowView`
    /// (`direct_ptr_access: false`), or directly via `StoreThrough`/`Deref` on the loop pointer
    /// parameter (`direct_ptr_access: true`, where `old_item_ref` is `ptr_param`).
    ///
    /// Immutable `BorrowView` loops may also hoist an immediate `Deref(old_item_ref)` into
    /// `hoisted_item`, or forward `item_ref` across a bypassed driver block (`pass_to_body`).
    ByRef {
        old_item_ref: ValueId,
        mutable: bool,
        direct_ptr_access: bool,
        hoisted_item: Option<ValueId>,
        pass_to_body: bool,
    },
}

impl ItemAccess {
    const fn mutable(self) -> bool {
        match self {
            Self::ByValue { .. } => false,
            Self::ByRef { mutable, .. } => mutable,
        }
    }

    const fn hoisted_item(self) -> Option<ValueId> {
        match self {
            Self::ByValue { old_item } => Some(old_item),
            Self::ByRef { hoisted_item, .. } => hoisted_item,
        }
    }

    /// Borrowed `&T`/`&mut T` produced by `BorrowView` (excluding `direct_ptr_access`).
    const fn borrow_item_ref(self) -> Option<ValueId> {
        match self {
            Self::ByRef {
                old_item_ref,
                direct_ptr_access: false,
                ..
            } => Some(old_item_ref),
            _ => None,
        }
    }

    /// Borrowed `&T`/`&mut T` exposed directly to the loop body (excluding `pass_to_body` and
    /// `direct_ptr_access`).
    const fn exposed_item_ref(self) -> Option<ValueId> {
        match self {
            Self::ByRef {
                old_item_ref,
                direct_ptr_access: false,
                pass_to_body: false,
                ..
            } => Some(old_item_ref),
            _ => None,
        }
    }

    const fn direct_ptr_param(self) -> Option<ValueId> {
        match self {
            Self::ByRef {
                old_item_ref,
                direct_ptr_access: true,
                ..
            } => Some(old_item_ref),
            _ => None,
        }
    }

    const fn pass_to_body(self) -> bool {
        matches!(
            self,
            Self::ByRef {
                pass_to_body: true,
                ..
            }
        )
    }

    /// Value to substitute with the newly synthesized `item_ref` in `rewrite_blocks`.
    const fn rewritten_item_ref(self) -> Option<ValueId> {
        match self {
            Self::ByRef {
                old_item_ref,
                pass_to_body: false,
                ..
            } => Some(old_item_ref),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Site {
    block: RBlockId,
    op: usize,
}

#[derive(Clone, Copy, Debug)]
enum PreheaderEdge {
    /// Sole outside predecessor terminates in `RTerm::Goto(header)`.
    Existing(RBlockId),
    /// Sole outside predecessor terminates in `RTerm::Switch` with a unique arm targeting `header`,
    /// or `RTerm::Invoke { normal: header, unwind != header }`; split into a dedicated
    /// `RTerm::Goto(header)` preheader block during `apply`.
    SplitEdge(RBlockId),
}

impl PreheaderEdge {
    const fn pred(self) -> RBlockId {
        match self {
            Self::Existing(b) | Self::SplitEdge(b) => b,
        }
    }
}

#[derive(Clone, Debug)]
struct LoopMatch {
    adapter: Adapter,
    item: ItemAccess,
    header: RBlockId,
    preheader: PreheaderEdge,
    backedges: Vec<RBlockId>,
    driver: RBlockId,
    body: RBlockId,
    removed_ops: BTreeMap<RBlockId, BTreeSet<usize>>,
    removed_header_params: Vec<usize>,
    removed_invariant_params: BTreeMap<RBlockId, Vec<usize>>,
    rewrite_blocks: BTreeSet<RBlockId>,
    exit_target: BlockTarget,
    source: ValueId,
    len: ValueId,
    item_ref_ty: TypeId,
    byte_ty: TypeId,
    cursor_ty: TypeId,
    cursor_width: IntWidth,
    usize_ty: TypeId,
    bool_ty: TypeId,
    origin: OriginId,
}

/// Shared read-only analysis indices for matching scalarized raw-pointer slice loops.
struct MatchCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    def_use: &'a DefUse,
    defs: &'a IndexVec<ValueId, Option<Site>>,
    single_edge: &'a IndexVec<ValueId, Option<ValueId>>,
    cfg: &'a Cfg,
}

struct HeaderShape {
    header: RBlockId,
    bool_ty: TypeId,
    cmp_ty: TypeId,
    cmp_l: ValueId,
    cmp_r: ValueId,
    cmp_origin: OriginId,
    continue_to: RBlockId,
    exit_target: BlockTarget,
}

struct LoopRegion {
    header: RBlockId,
    preheader: PreheaderEdge,
    backedges: Vec<RBlockId>,
    scc: BTreeSet<RBlockId>,
}

struct CursorBounds {
    p_idx: usize,
    ptr_param: ValueId,
    source: ValueId,
    len: ValueId,
    end_param_idx: Option<usize>,
    elem_ty: TypeId,
    usize_ty: TypeId,
    mutable: bool,
}

struct DriverMatch {
    driver: RBlockId,
    removed_driver_ops: BTreeSet<usize>,
    removed_invariant_params: BTreeMap<RBlockId, Vec<usize>>,
    item: ItemAccess,
    item_ref_ty: TypeId,
    origin: OriginId,
}

struct EnumerateMatch {
    adapter: Adapter,
    removed_driver_ops: BTreeSet<usize>,
    removed_header_params: Vec<usize>,
}

struct LocalityCheck<'a> {
    region: &'a LoopRegion,
    removed_ops: &'a BTreeMap<RBlockId, BTreeSet<usize>>,
    removed_invariant_params: &'a BTreeMap<RBlockId, Vec<usize>>,
    bypassed_driver: Option<RBlockId>,
    removed_params: &'a [usize],
    exposed: &'a [Option<ValueId>],
    direct_ptr_param: Option<ValueId>,
    extra_backedge_roots: &'a [ValueId],
}

/// Rewrites every scalarized raw-pointer slice loop in `func` to an integer cursor loop.
pub fn run(func: &mut Func, table: &TypeTable) -> Vec<SliceIteratorLoop> {
    run_with_interns(func, table, None)
}

/// Interns-aware entry point recognizing `OpKind::Intrinsic("aggregate_raw_ptr")` slice views.
pub fn run_with_interns(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> Vec<SliceIteratorLoop> {
    let (lowered, _) = FuncMut::track(func, |fm| run_tracked_with_interns(fm, table, interns));
    lowered
}

/// Dirty-tracking [`FuncMut`] entry point recognizing `OpKind::Intrinsic("aggregate_raw_ptr")`
/// slice views. Leaves `func` clean (zero re-verification) whenever no slice loop matches.
pub(crate) fn run_tracked_with_interns(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> Vec<SliceIteratorLoop> {
    let def_use = DefUse::of(func);
    let defs = definitions(&def_use);
    let cfg = Cfg::of(func);
    let single_edge = single_edge_param_sources(func, &cfg, &def_use);
    let cx = MatchCx {
        func,
        table,
        interns,
        def_use: &def_use,
        defs: &defs,
        single_edge: &single_edge,
        cfg: &cfg,
    };

    let mut matches = Vec::new();
    let mut occupied: BTreeSet<RBlockId> = BTreeSet::new();
    for header_idx in 1..func.blocks.len() {
        let header = RBlockId(header_idx as u32);
        if occupied.contains(&header) {
            continue;
        }
        let Some(found) = cx.match_scalarized_loop(header) else {
            continue;
        };
        if !reserve_region(&found.rewrite_blocks, found.preheader.pred(), &mut occupied) {
            continue;
        }
        matches.push(found);
    }

    let lowered: Vec<SliceIteratorLoop> = if matches.is_empty() {
        Vec::new()
    } else {
        let raw = func.raw_mut();
        matches.into_iter().map(|found| apply(raw, found)).collect()
    };

    let mut protected_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    let mut protected_sources: BTreeSet<ValueId> = BTreeSet::new();
    for lp in &lowered {
        protected_blocks.extend([lp.preheader, lp.header, lp.direct, lp.body, lp.exit]);
        protected_sources.insert(lp.source);
    }
    promote_tail_subslice_loops(
        func,
        table,
        interns,
        &protected_blocks,
        &protected_sources,
        lowered.is_empty(),
    );

    lowered
}

fn reserve_region(
    rewrite_blocks: &BTreeSet<RBlockId>,
    preheader: RBlockId,
    occupied: &mut BTreeSet<RBlockId>,
) -> bool {
    let region = rewrite_blocks
        .iter()
        .copied()
        .chain(std::iter::once(preheader));
    if region.clone().any(|block| occupied.contains(&block)) {
        return false;
    }
    occupied.extend(region);
    true
}

fn is_sized_non_zst(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(table.peeled(ty))
        .is_some_and(|d| d.layout.is_sized() && !d.layout.is_zst())
}

fn signed_i32_type(table: &TypeTable) -> Option<TypeId> {
    table
        .iter()
        .find(|d| {
            table.int_info(d.id) == Some((true, 32)) && table.int_repr(d.id) == IntRepr::Number
        })
        .map(|d| d.id)
}

fn cursor_type_for_slice(
    table: &TypeTable,
    usize_ty: TypeId,
    usize_width: IntWidth,
) -> (TypeId, IntWidth) {
    match signed_i32_type(table) {
        Some(i32_ty) => (i32_ty, IntWidth::W32),
        None => (usize_ty, usize_width),
    }
}

fn ref_to_type(table: &TypeTable, pointee: TypeId, mutable: bool) -> Option<TypeId> {
    table
        .iter()
        .find(|d| {
            matches!(
                d.kind,
                TypeKind::Reference {
                    pointee: found,
                    mutable: m,
                } if found == pointee && m == mutable
            )
        })
        .map(|d| d.id)
}

fn bool_type(table: &TypeTable) -> Option<TypeId> {
    table
        .iter()
        .find(|descriptor| matches!(descriptor.kind, TypeKind::Bool))
        .map(|descriptor| descriptor.id)
}

fn sized_non_zst_slice_element(table: &TypeTable, ty: TypeId) -> Option<(TypeId, bool)> {
    let (pointee, mutable) = match table.get(ty).map(|descriptor| &descriptor.kind) {
        Some(TypeKind::Reference { pointee, mutable }) => (*pointee, *mutable),
        Some(TypeKind::RawPointer {
            pointee,
            mutable: false,
        }) => (*pointee, false),
        _ => return None,
    };
    let TypeKind::Slice(element) = table.get(pointee)?.kind else {
        return None;
    };
    is_sized_non_zst(table, element).then_some((element, mutable))
}

impl<'a> MatchCx<'a> {
    fn block(&self, id: RBlockId) -> Option<&'a RBlock> {
        self.func.blocks.get(id)
    }

    fn def_site(&self, value: ValueId) -> Option<Site> {
        self.defs.get(value).copied().flatten()
    }

    fn definition(&self, value: ValueId) -> Option<&'a Op> {
        let site = self.def_site(value)?;
        self.block(site.block)?.op(site.op)
    }

    fn value_ty(&self, value: ValueId) -> Option<TypeId> {
        self.func.values.get(value).map(|def| def.ty)
    }

    fn value_def_block(&self, value: ValueId) -> Option<RBlockId> {
        if let Some((block, _)) = self.def_use.def_site(value) {
            return Some(block);
        }
        self.def_use.param_site(value).map(|(block, _)| block)
    }

    fn match_scalarized_loop(&self, header: RBlockId) -> Option<LoopMatch> {
        let shape = self.match_header_shape(header)?;
        let region = self.match_loop_region(&shape)?;
        let bounds = self.match_cursor_bounds(&shape, &region)?;
        let driver = self.match_driver_step_and_elem(&shape, &region, &bounds)?;
        let enumerated = self.match_optional_enumerate(&region, &bounds, &driver);
        self.verify_isolation_and_exit(&shape, region, bounds, driver, enumerated)
    }

    /// Stage 1: verifies that `header` is a parameterized comparison-switch loop header whose ops
    /// compute only the branch condition without escaping.
    fn match_header_shape(&self, header_id: RBlockId) -> Option<HeaderShape> {
        let header = self.block(header_id)?;
        if header.params.is_empty() {
            return None;
        }
        let bool_ty = bool_type(self.table)?;
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &header.term
        else {
            return None;
        };
        if *scrut_ty != bool_ty {
            return None;
        }
        let (case_val, case_target) = match cases.as_slice() {
            [SwitchCase {
                value: val @ (0 | 1),
                target,
            }] => (*val, target),
            _ => return None,
        };
        let mut cmp_val = self.strip_copies_local(header_id, *scrut);
        let mut negated = false;
        let cmp_op = loop {
            let op = header
                .plain_ops
                .iter()
                .find(|op| op.result == Some(cmp_val))?;
            if let OpKind::Unary {
                op: UnaryOp::Not,
                v,
                ty,
            } = op.kind
            {
                if ty == bool_ty {
                    negated = !negated;
                    cmp_val = self.strip_copies_local(header_id, v);
                    continue;
                }
            }
            break op;
        };
        let OpKind::Binary {
            op: raw_cmp_kind @ (BinaryOp::Eq | BinaryOp::Ne),
            l,
            r,
            ty: cmp_ty,
        } = cmp_op.kind
        else {
            return None;
        };
        let cmp_kind = if negated {
            match raw_cmp_kind {
                BinaryOp::Eq => BinaryOp::Ne,
                BinaryOp::Ne => BinaryOp::Eq,
                _ => unreachable!(),
            }
        } else {
            raw_cmp_kind
        };
        let (continue_target, exit_target) = match (cmp_kind, case_val) {
            (BinaryOp::Eq, 0) | (BinaryOp::Ne, 1) => (case_target, default),
            (BinaryOp::Eq, 1) | (BinaryOp::Ne, 0) => (default, case_target),
            _ => return None,
        };
        if !continue_target.args.is_empty() {
            return None;
        }
        let continue_to = continue_target.block;
        let exit_target = exit_target.clone();

        // Header ops must only compute the comparison driving the switch (or pure constants
        // forwarded exclusively as `exit_target.args`, or no-op drops) and must not escape header.
        let header_results: BTreeSet<ValueId> =
            header.plain_ops.iter().filter_map(|op| op.result).collect();
        let header_const_results: BTreeSet<ValueId> = header
            .plain_ops
            .iter()
            .filter_map(|op| {
                matches!(op.kind, OpKind::Const(_))
                    .then_some(op.result)
                    .flatten()
            })
            .collect();
        for op in &header.plain_ops {
            if matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
            ) {
                continue;
            }
            let allowed = matches!(
                op.kind,
                OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast { .. }
                    | OpKind::Field { .. }
                    | OpKind::Aggregate { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::Unary {
                        op: UnaryOp::Not,
                        ..
                    }
                    | OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        ..
                    }
            );
            if !allowed || op.result.is_none() {
                return None;
            }
        }
        if term_uses_any(&header.term, |u| {
            header_results.contains(&u)
                && u != *scrut
                && !(header_const_results.contains(&u) && exit_target.args.contains(&u))
        }) {
            return None;
        }

        Some(HeaderShape {
            header: header_id,
            bool_ty,
            cmp_ty,
            cmp_l: l,
            cmp_r: r,
            cmp_origin: cmp_op.origin,
            continue_to,
            exit_target,
        })
    }

    /// Stage 2: identifies the single preheader, backedges, and dominated natural loop region.
    fn match_loop_region(&self, shape: &HeaderShape) -> Option<LoopRegion> {
        let doms = &self.cfg.doms;
        let header_id = shape.header;
        let header = self.block(header_id)?;
        let mut predecessors = Vec::new();
        for (block_id, block) in self.func.blocks.iter_enumerated() {
            if let Some(args) = unique_edge_args(&block.term, header_id) {
                if args.len() != header.params.len() {
                    return None;
                }
                predecessors.push(block_id);
            } else if block.term.successors().contains(&header_id) {
                return None;
            }
        }
        let outside_preds: Vec<RBlockId> = predecessors
            .iter()
            .copied()
            .filter(|&b| !doms.dominates(header_id, b))
            .collect();
        let [preheader_pred] = outside_preds.as_slice() else {
            return None;
        };
        let preheader_pred = *preheader_pred;
        let preheader = match &self.block(preheader_pred)?.term {
            RTerm::Goto(t) if t.block == header_id => PreheaderEdge::Existing(preheader_pred),
            RTerm::Switch { .. } | RTerm::Invoke { .. }
                if unique_edge_args(&self.block(preheader_pred)?.term, header_id).is_some() =>
            {
                PreheaderEdge::SplitEdge(preheader_pred)
            }
            _ => return None,
        };
        let backedges: Vec<RBlockId> = predecessors
            .into_iter()
            .filter(|&b| doms.dominates(header_id, b))
            .collect();
        if backedges.is_empty() || !doms.dominates(preheader_pred, header_id) {
            return None;
        }
        let scc: BTreeSet<RBlockId> = self.cfg.natural_loop(header_id);
        if !scc.contains(&shape.continue_to)
            || scc.contains(&shape.exit_target.block)
            || !scc.iter().all(|&block| doms.dominates(header_id, block))
        {
            return None;
        }
        Some(LoopRegion {
            header: header_id,
            preheader,
            backedges,
            scc,
        })
    }

    /// Stage 3: matches `(ptr_param, end)` from either orientation of the header comparison and
    /// verifies that `end == raw_base + slice.len()` for an immutable non-ZST slice.
    fn match_cursor_bounds(
        &self,
        shape: &HeaderShape,
        region: &LoopRegion,
    ) -> Option<CursorBounds> {
        let header = self.block(region.header)?;
        let preheader_args =
            unique_edge_args(&self.block(region.preheader.pred())?.term, region.header)?;
        self.match_cursor_orientation(
            shape,
            region,
            header,
            preheader_args,
            shape.cmp_l,
            shape.cmp_r,
        )
        .or_else(|| {
            self.match_cursor_orientation(
                shape,
                region,
                header,
                preheader_args,
                shape.cmp_r,
                shape.cmp_l,
            )
        })
    }

    fn match_cursor_orientation(
        &self,
        shape: &HeaderShape,
        region: &LoopRegion,
        header: &RBlock,
        preheader_args: &[ValueId],
        ptr_side: ValueId,
        end_side: ValueId,
    ) -> Option<CursorBounds> {
        let doms = &self.cfg.doms;
        let ptr_root = self.strip_ptr_wrapper_stop_params(&header.params, ptr_side)?;
        let p_idx = header.params.iter().position(|p| *p == ptr_root)?;
        let raw = self.strip_ptr_wrapper(preheader_args[p_idx])?;
        let (source, raw_mutable) = match self.definition(raw).map(|op| &op.kind) {
            Some(OpKind::RawView {
                root: Root::Value(source),
                path,
                mutable,
            }) if path.as_slice() == [Proj::Deref] => (*source, *mutable),
            Some(op_kind)
                if self.value_ty(raw).is_some_and(|raw_ty| {
                    super::slice_forward::slice_view_parts(
                        self.table,
                        self.interns,
                        op_kind,
                        raw_ty,
                    )
                    .is_some()
                }) =>
            {
                let (_, m) = sized_non_zst_slice_element(self.table, self.value_ty(raw)?)?;
                (raw, m)
            }
            _ => (raw, is_slice_ref(self.func, self.table, raw)?),
        };
        let source_block = self.value_def_block(source)?;
        if region.scc.contains(&source_block)
            || !doms.dominates(source_block, region.preheader.pred())
        {
            return None;
        }
        let (elem_ty, mutable) = sized_non_zst_slice_element(self.table, self.value_ty(source)?)?;
        if mutable != raw_mutable {
            return None;
        }
        if !is_raw_ptr_to(self.table, shape.cmp_ty, elem_ty, mutable) {
            return None;
        }
        let end_leaf = self.strip_ptr_wrapper_until(&header.params, end_side)?;
        let (end_root, end_param_idx) =
            if let Some(e_idx) = header.params.iter().position(|p| *p == end_leaf) {
                if e_idx == p_idx {
                    return None;
                }
                for &be in &region.backedges {
                    let args = unique_edge_args(&self.block(be)?.term, region.header)?;
                    if args.get(e_idx).copied() != Some(end_leaf) {
                        return None;
                    }
                }
                (self.strip_ptr_wrapper(preheader_args[e_idx])?, Some(e_idx))
            } else {
                (end_leaf, None)
            };
        let end_site = self.def_site(end_root)?;
        if region.scc.contains(&end_site.block)
            || !doms.dominates(end_site.block, region.preheader.pred())
        {
            return None;
        }
        let (end_base, len, end_ty) = self.match_ptr_offset_op(self.definition(end_root)?)?;
        if !is_raw_ptr_to(self.table, end_ty, elem_ty, mutable) {
            return None;
        }
        let end_base_root = self.strip_ptr_wrapper(end_base)?;
        if end_base_root != raw && end_base_root != source {
            return None;
        }
        if !self.source_length_matches(source, len) {
            return None;
        }
        if mutable
            && !self.mutable_source_unaliased_in_loop(
                region,
                source,
                (p_idx, end_param_idx),
                (preheader_args[p_idx], len, end_root),
            )
        {
            return None;
        }
        let usize_ty = self.value_ty(len)?;
        if self
            .table
            .int_info(usize_ty)
            .is_none_or(|(signed, bits)| signed || bits != 32)
        {
            return None;
        }
        Some(CursorBounds {
            p_idx,
            ptr_param: header.params[p_idx],
            source,
            len,
            end_param_idx,
            elem_ty,
            usize_ty,
            mutable,
        })
    }

    /// Stage 4: matches the driver block's `Offset(ptr, 1)` step, backedge advancement, and
    /// element borrow/deref ops.
    fn match_driver_step_and_elem(
        &self,
        shape: &HeaderShape,
        region: &LoopRegion,
        bounds: &CursorBounds,
    ) -> Option<DriverMatch> {
        let driver = shape.continue_to;
        let driver_block = self.block(driver)?;
        if !driver_block.params.is_empty() {
            return None;
        }

        // Find next_ptr = Offset(ptr_param, 1) in driver.
        let mut removed_driver_ops: BTreeSet<usize> = BTreeSet::new();
        let mut zst_candidates: Vec<ValueId> = Vec::new();
        let mut next_ptr_op_idx = None;
        let mut next_ptr_base_val = None;
        let mut next_ptr_val = None;
        let mut one_val = None;
        for (op_idx, op) in driver_block.plain_ops.iter().enumerate() {
            if let Some((base, one, next_ty)) = self.match_ptr_offset_op(op) {
                if is_raw_ptr_to(self.table, next_ty, bounds.elem_ty, bounds.mutable)
                    && self.strip_ptr_wrapper(base) == Some(bounds.ptr_param)
                    && self.is_scalar(one, 1)
                {
                    next_ptr_op_idx = Some(op_idx);
                    next_ptr_base_val = Some(base);
                    next_ptr_val = op.result;
                    one_val = Some(one);
                    break;
                }
            }
        }
        let next_ptr_idx = next_ptr_op_idx?;
        let next_ptr_base = next_ptr_base_val?;
        let next_ptr = next_ptr_val?;
        let one_val = one_val?;
        removed_driver_ops.insert(next_ptr_idx);
        self.collect_ptr_wrapper_chain_in_block(
            driver,
            next_ptr_base,
            bounds.ptr_param,
            &mut removed_driver_ops,
            &mut zst_candidates,
        );
        if let Some(site) = self.def_site(one_val) {
            if site.block == driver {
                // Only remove `one_val` if unused outside removed_ops.
                let used_elsewhere = self.func.blocks.iter_enumerated().any(|(bid, b)| {
                    b.all_ops().enumerate().any(|(oi, op)| {
                        !(bid == driver && (oi == next_ptr_idx || removed_driver_ops.contains(&oi)))
                            && op_uses_any(&op.kind, |u| u == one_val)
                    }) || term_uses_any(&b.term, |u| u == one_val)
                });
                if !used_elsewhere {
                    removed_driver_ops.insert(site.op);
                }
            }
        }

        // Check every backedge passes next_ptr (or wrapper of it) at p_idx and is reachable from driver.
        let driver_reach = distances(self.func, driver);
        let mut invariant_param_candidates: Vec<(RBlockId, usize, ValueId)> = Vec::new();
        for &be in &region.backedges {
            driver_reach[be]?;
            let args = unique_edge_args(&self.block(be)?.term, region.header)?;
            let arg = args[bounds.p_idx];
            if self.strip_ptr_wrapper(arg) != Some(next_ptr) {
                return None;
            }
            self.collect_backedge_wrapper_chain(
                driver,
                arg,
                next_ptr,
                &mut removed_driver_ops,
                &mut zst_candidates,
                &mut invariant_param_candidates,
            )?;
        }
        let removed_invariant_params =
            self.validate_dead_invariant_params(region, bounds.p_idx, &invariant_param_candidates)?;

        // Find element access (`BorrowView`, hoisted `Deref`, or direct mutable `StoreThrough`
        // on `ptr_param`) in `driver`.
        let mut old_item_ref = None;
        let mut old_item_ref_op = None;
        let mut item_ref_ty = None;
        let mut origin = shape.cmp_origin;

        for (op_idx, op) in driver_block.plain_ops.iter().enumerate() {
            if let OpKind::BorrowView {
                root: Root::Value(ptr),
                path,
                mutable,
            } = &op.kind
            {
                if *mutable == bounds.mutable
                    && path.as_slice() == [Proj::Deref]
                    && self.strip_ptr_wrapper(*ptr) == Some(bounds.ptr_param)
                {
                    if let Some(res) = op.result {
                        if let Some(ty) = self.value_ty(res) {
                            if is_ref_to(self.table, ty, bounds.elem_ty, bounds.mutable) {
                                old_item_ref = Some(res);
                                old_item_ref_op = Some(op_idx);
                                item_ref_ty = Some(ty);
                                origin = op.origin;
                                self.collect_ptr_wrapper_chain_in_block(
                                    driver,
                                    *ptr,
                                    bounds.ptr_param,
                                    &mut removed_driver_ops,
                                    &mut zst_candidates,
                                );
                                break;
                            }
                        }
                    }
                }
            }
        }
        let item = if let Some(ref_val) = old_item_ref {
            removed_driver_ops.insert(old_item_ref_op?);
            // For immutable loops, hoist an immediate `Deref(item_ref)` into `direct`. For mutable
            // loops, leave `Deref(item_ref)` in place so relative ordering against `StoreThrough`
            // on `item_ref` is always preserved.
            let mut hoisted_item = None;
            if !bounds.mutable {
                for (op_idx, op) in driver_block.plain_ops.iter().enumerate() {
                    if let OpKind::Deref(target) = op.kind {
                        if self.strip_copies_local(driver, target) == ref_val {
                            if let Some(res) = op.result {
                                if self.value_ty(res) == Some(bounds.elem_ty) {
                                    hoisted_item = Some(res);
                                    origin = op.origin;
                                    removed_driver_ops.insert(op_idx);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            ItemAccess::ByRef {
                old_item_ref: ref_val,
                mutable: bounds.mutable,
                direct_ptr_access: false,
                hoisted_item,
                pass_to_body: false,
            }
        } else if bounds.mutable {
            let has_direct_store = driver_block.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::StoreThrough { ptr, v } if ptr == bounds.ptr_param && v != bounds.ptr_param
                )
            });
            if !has_direct_store {
                return None;
            }
            item_ref_ty = ref_to_type(self.table, bounds.elem_ty, true);
            ItemAccess::ByRef {
                old_item_ref: bounds.ptr_param,
                mutable: true,
                direct_ptr_access: true,
                hoisted_item: None,
                pass_to_body: false,
            }
        } else {
            let mut old_item = None;
            for (op_idx, op) in driver_block.plain_ops.iter().enumerate() {
                if let OpKind::Deref(ptr) = op.kind {
                    if self.strip_ptr_wrapper(ptr) == Some(bounds.ptr_param) {
                        if let Some(res) = op.result {
                            if self.value_ty(res) == Some(bounds.elem_ty) {
                                old_item = Some(res);
                                origin = op.origin;
                                removed_driver_ops.insert(op_idx);
                                self.collect_ptr_wrapper_chain_in_block(
                                    driver,
                                    ptr,
                                    bounds.ptr_param,
                                    &mut removed_driver_ops,
                                    &mut zst_candidates,
                                );
                                break;
                            }
                        }
                    }
                }
            }
            item_ref_ty = ref_to_type(self.table, bounds.elem_ty, false);
            ItemAccess::ByValue {
                old_item: old_item?,
            }
        };
        let item_ref_ty = item_ref_ty?;
        self.collect_unused_zst_ops_in_block(driver, zst_candidates, &mut removed_driver_ops);

        Some(DriverMatch {
            driver,
            removed_driver_ops,
            removed_invariant_params,
            item,
            item_ref_ty,
            origin,
        })
    }

    /// Stage 5: recognizes an optional scalarized `Enumerate` counter parameter on the header.
    fn match_optional_enumerate(
        &self,
        region: &LoopRegion,
        bounds: &CursorBounds,
        driver: &DriverMatch,
    ) -> EnumerateMatch {
        let header = &self.func.blocks[region.header];
        let preheader_args = unique_edge_args(
            &self.func.blocks[region.preheader.pred()].term,
            region.header,
        )
        .unwrap_or(&[]);
        let mut removed_driver_ops = driver.removed_driver_ops.clone();
        let mut removed_header_params = vec![bounds.p_idx];
        if let Some(e_idx) = bounds.end_param_idx {
            removed_header_params.push(e_idx);
        }
        let mut adapter = Adapter::Plain;

        for (i_idx, &idx_param) in header.params.iter().enumerate() {
            if i_idx == bounds.p_idx
                || Some(i_idx) == bounds.end_param_idx
                || self.value_ty(idx_param) != Some(bounds.usize_ty)
            {
                continue;
            }
            if !preheader_args
                .get(i_idx)
                .is_some_and(|&arg| self.is_scalar(arg, 0))
            {
                continue;
            }
            if let Some((counter_ops, next_idx)) = self.match_scalarized_enumerate_counter(
                region,
                driver.driver,
                i_idx,
                idx_param,
                bounds.usize_ty,
            ) {
                let mut candidate_removed = removed_driver_ops.clone();
                candidate_removed.extend(counter_ops.iter().copied());
                let mut removed_map = BTreeMap::new();
                removed_map.insert(region.header, (0..header.plain_ops.len()).collect());
                removed_map.insert(driver.driver, candidate_removed);
                let mut candidate_params = removed_header_params.clone();
                candidate_params.push(i_idx);
                if self.removed_ops_are_local(&LocalityCheck {
                    region,
                    removed_ops: &removed_map,
                    removed_invariant_params: &driver.removed_invariant_params,
                    bypassed_driver: None,
                    removed_params: &candidate_params,
                    exposed: &[
                        Some(idx_param),
                        driver.item.borrow_item_ref(),
                        driver.item.hoisted_item(),
                    ],
                    direct_ptr_param: driver.item.direct_ptr_param(),
                    extra_backedge_roots: &[next_idx],
                }) {
                    removed_driver_ops.extend(counter_ops);
                    removed_header_params.push(i_idx);
                    adapter = Adapter::Enumerate {
                        old_index: idx_param,
                    };
                    break;
                }
            }
        }

        EnumerateMatch {
            adapter,
            removed_driver_ops,
            removed_header_params,
        }
    }

    /// Stage 6: checks forwarding-driver bypass, removed-op locality, non-escape of tainted
    /// pointer state, and discardable exit chains, then assembles [`LoopMatch`].
    fn verify_isolation_and_exit(
        &self,
        _shape: &HeaderShape,
        region: LoopRegion,
        bounds: CursorBounds,
        driver: DriverMatch,
        enumerated: EnumerateMatch,
    ) -> Option<LoopMatch> {
        let header = self.block(region.header)?;
        let driver_block = self.block(driver.driver)?;
        let mut removed_ops = BTreeMap::new();
        removed_ops.insert(region.header, (0..header.plain_ops.len()).collect());
        removed_ops.insert(driver.driver, enumerated.removed_driver_ops.clone());

        // Check if driver is a pure forwarding block to `body(item_ref)` or `body()`.
        let mut body = driver.driver;
        let mut item = driver.item;
        let sole_header_pred = driver.driver != RBlockId(0)
            && self.func.blocks.iter_enumerated().all(|(bid, b)| {
                bid == region.header || !b.term.successors().contains(&driver.driver)
            });
        if sole_header_pred {
            if let RTerm::Goto(target) = &driver_block.term {
                let next_b = target.block;
                let args = &target.args;
                if next_b != region.header && region.scc.contains(&next_b) {
                    let body_block = self.block(next_b)?;
                    let driver_remaining = driver_block
                        .op_count()
                        .saturating_sub(enumerated.removed_driver_ops.len());
                    if driver_remaining == 0 && args.is_empty() && body_block.params.is_empty() {
                        body = next_b;
                    } else if let (
                        ItemAccess::ByRef {
                            old_item_ref,
                            direct_ptr_access: false,
                            hoisted_item: None,
                            pass_to_body,
                            ..
                        },
                        [arg],
                        [_],
                    ) = (&mut item, args.as_slice(), body_block.params.as_slice())
                    {
                        if self.strip_copies_local(driver.driver, *arg) == *old_item_ref {
                            let mut extra_drops = BTreeSet::new();
                            let mut cur = *arg;
                            while cur != *old_item_ref {
                                let Some(site) = self.def_site(cur) else {
                                    break;
                                };
                                if site.block != driver.driver {
                                    break;
                                }
                                extra_drops.insert(site.op);
                                match self.func.blocks[driver.driver].plain_ops[site.op].kind {
                                    OpKind::Copy(s) | OpKind::Move(s) => cur = s,
                                    _ => break,
                                }
                            }
                            let mut cand_removed = enumerated.removed_driver_ops.clone();
                            cand_removed.extend(extra_drops);
                            if driver_block.op_count().saturating_sub(cand_removed.len()) == 0 {
                                removed_ops.insert(driver.driver, cand_removed);
                                body = next_b;
                                *pass_to_body = true;
                            }
                        }
                    }
                }
            }
        }

        let bypassed_driver = (body != driver.driver).then_some(driver.driver);
        let direct_ptr_param = item.direct_ptr_param();
        if !self.removed_ops_are_local(&LocalityCheck {
            region: &region,
            removed_ops: &removed_ops,
            removed_invariant_params: &driver.removed_invariant_params,
            bypassed_driver,
            removed_params: &enumerated.removed_header_params,
            exposed: &[
                enumerated.adapter.old_index(),
                item.exposed_item_ref(),
                item.hoisted_item(),
            ],
            direct_ptr_param,
            extra_backedge_roots: &[],
        }) {
            return None;
        }
        removed_ops.remove(&region.header);

        let taint_seeds = vec![bounds.ptr_param];
        let tainted = self.tainted_values(
            &taint_seeds,
            enumerated.adapter.old_index(),
            item.borrow_item_ref(),
            item.hoisted_item(),
            direct_ptr_param,
        );
        if !self.non_escaping(&region.scc, &tainted, direct_ptr_param) {
            return None;
        }

        let removed_header_vals: BTreeSet<ValueId> = enumerated
            .removed_header_params
            .iter()
            .filter_map(|&idx| self.block(region.header)?.params.get(idx).copied())
            .collect();
        if _shape
            .exit_target
            .args
            .iter()
            .any(|v| removed_header_vals.contains(v) || tainted.contains(v))
        {
            return None;
        }

        let mut exits = BTreeSet::new();
        for &block in &region.scc {
            for target in self.func.blocks[block].term.successors() {
                if !region.scc.contains(&target) {
                    exits.insert(target);
                }
            }
        }
        let collapsed_exit = if _shape.exit_target.args.is_empty() {
            self.common_exit(&region.scc, &exits).filter(|&common| {
                self.block(common).is_some_and(|b| b.params.is_empty())
                    && exits
                        .iter()
                        .all(|&start| self.discardable_exit_chain(&tainted, start, common))
            })
        } else {
            None
        };
        let exit_target = if let Some(common) = collapsed_exit {
            BlockTarget::bare(common)
        } else {
            let outside_tainted_free = self
                .func
                .blocks
                .iter_enumerated()
                .filter(|(bid, _)| !region.scc.contains(bid))
                .all(|(_, block)| {
                    !block
                        .all_ops()
                        .any(|op| op_uses_any(&op.kind, |value| tainted.contains(&value)))
                        && !term_uses_any(&block.term, |value| tainted.contains(&value))
                });
            if !outside_tainted_free {
                return None;
            }
            _shape.exit_target.clone()
        };

        let (_, usize_bits) = self.table.int_info(bounds.usize_ty)?;
        let usize_width = IntWidth::from_bits(usize_bits)?;
        let (cursor_ty, cursor_width) =
            cursor_type_for_slice(self.table, bounds.usize_ty, usize_width);

        Some(LoopMatch {
            adapter: enumerated.adapter,
            item,
            header: region.header,
            preheader: region.preheader,
            backedges: region.backedges,
            driver: driver.driver,
            body,
            removed_ops,
            removed_header_params: enumerated.removed_header_params,
            removed_invariant_params: driver.removed_invariant_params,
            rewrite_blocks: region.scc,
            exit_target,
            source: bounds.source,
            len: bounds.len,
            item_ref_ty: driver.item_ref_ty,
            byte_ty: bounds.elem_ty,
            cursor_ty,
            cursor_width,
            usize_ty: bounds.usize_ty,
            bool_ty: _shape.bool_ty,
            origin: driver.origin,
        })
    }

    fn match_scalarized_enumerate_counter(
        &self,
        region: &LoopRegion,
        driver: RBlockId,
        i_idx: usize,
        idx_param: ValueId,
        usize_ty: TypeId,
    ) -> Option<(Vec<usize>, ValueId)> {
        let ops = &self.func.blocks[driver].plain_ops;
        let mut next_idx_op = None;
        let mut next_idx = None;
        let mut one_val = None;
        let mut before_val = None;
        for (op_idx, op) in ops.iter().enumerate() {
            if let OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            } = op.kind
            {
                if ty == usize_ty
                    && self.strip_copies_local(driver, l) == idx_param
                    && self.is_scalar(r, 1)
                {
                    next_idx_op = Some(op_idx);
                    next_idx = op.result;
                    before_val = Some(l);
                    one_val = Some(r);
                    break;
                }
            }
        }
        let next_idx_op = next_idx_op?;
        let next_idx = next_idx?;
        let before_val = before_val?;
        let one_val = one_val?;
        for &be in &region.backedges {
            let args = unique_edge_args(&self.block(be)?.term, region.header)?;
            if self.strip_copies(args[i_idx])? != next_idx {
                return None;
            }
        }
        // Check idx_param does not escape scc.
        for (bid, b) in self.func.blocks.iter_enumerated() {
            if !region.scc.contains(&bid)
                && (b
                    .all_ops()
                    .any(|op| op_uses_any(&op.kind, |u| u == idx_param))
                    || term_uses_any(&b.term, |u| u == idx_param))
            {
                return None;
            }
        }

        let mut counter_ops = vec![next_idx_op];
        if let Some(site) = self.def_site(before_val) {
            if site.block == driver && before_val != idx_param {
                counter_ops.push(site.op);
            }
        }
        if let Some(site) = self.def_site(one_val) {
            if site.block == driver {
                let used_elsewhere = self.func.blocks.iter_enumerated().any(|(bid, b)| {
                    b.all_ops().enumerate().any(|(oi, op)| {
                        !(bid == driver && oi == next_idx_op)
                            && op_uses_any(&op.kind, |u| u == one_val)
                    }) || term_uses_any(&b.term, |u| u == one_val)
                });
                if !used_elsewhere {
                    counter_ops.push(site.op);
                }
            }
        }
        // Also match optional overflow check ops on (next_idx, before).
        for (op_idx, op) in ops.iter().enumerate() {
            if let OpKind::Assert {
                cond,
                expected: false,
                msg:
                    RAssertMessage::Overflow {
                        op: BinaryOp::Add,
                        left,
                        right,
                    },
                ..
            } = &op.kind
            {
                if self.is_scalar(*right, 1) && self.strip_copies_local(driver, *left) == idx_param
                {
                    let cmp = self.strip_copies_local(driver, *cond);
                    if let Some(cmp_site) = self.def_site(cmp) {
                        if cmp_site.block == driver {
                            if let OpKind::Binary {
                                op: BinaryOp::Lt,
                                l,
                                r,
                                ty,
                            } = ops[cmp_site.op].kind
                            {
                                if ty == usize_ty
                                    && l == next_idx
                                    && self.strip_copies_local(driver, r) == idx_param
                                {
                                    counter_ops.push(op_idx);
                                    counter_ops.push(cmp_site.op);
                                    if let Some(cs) = self.def_site(*cond) {
                                        if cs.block == driver {
                                            counter_ops.push(cs.op);
                                        }
                                    }
                                    if let Some(ls) = self.def_site(*left) {
                                        if ls.block == driver && *left != idx_param {
                                            counter_ops.push(ls.op);
                                        }
                                    }
                                    if let Some(rs) = self.def_site(*right) {
                                        if rs.block == driver {
                                            counter_ops.push(rs.op);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        counter_ops.sort_unstable();
        counter_ops.dedup();
        Some((counter_ops, next_idx))
    }

    fn strip_copies_local(&self, block: RBlockId, mut val: ValueId) -> ValueId {
        for _ in 0..8 {
            let Some(op) = self.func.blocks[block]
                .plain_ops
                .iter()
                .find(|op| op.result == Some(val))
            else {
                break;
            };
            match op.kind {
                OpKind::Copy(s) | OpKind::Move(s) => val = s,
                _ => break,
            }
        }
        val
    }

    fn strip_ptr_wrapper(&self, value: ValueId) -> Option<ValueId> {
        self.strip_ptr_wrapper_until(&[], value)
    }

    fn strip_ptr_wrapper_until(
        &self,
        stop_params: &[ValueId],
        mut value: ValueId,
    ) -> Option<ValueId> {
        for _ in 0..24 {
            if stop_params.contains(&value) {
                return Some(value);
            }
            let Some(op) = self.definition(value) else {
                if let Some(source) = self.single_edge.get(value).copied().flatten() {
                    value = source;
                    continue;
                }
                return Some(value);
            };
            match &op.kind {
                OpKind::Copy(source) | OpKind::Move(source) => {
                    value = *source;
                }
                OpKind::Cast {
                    kind,
                    v: source,
                    from,
                    to,
                } if is_lossless_ptr_cast(self.table, *kind, *from, *to) => {
                    value = *source;
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if self
                    .value_ty(*base)
                    .and_then(|ty| ptr_wrapper_field(self.table, ty))
                    == Some(*field as usize) =>
                {
                    value = *base;
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                    ..
                } => {
                    let Some(idx) = ptr_wrapper_aggregate_field(self.table, *ty, fields.len())
                    else {
                        return Some(value);
                    };
                    value = fields[idx];
                }
                _ => return Some(value),
            }
        }
        None
    }

    fn strip_ptr_wrapper_stop_params(
        &self,
        params: &[ValueId],
        mut value: ValueId,
    ) -> Option<ValueId> {
        for _ in 0..24 {
            if params.contains(&value) {
                return Some(value);
            }
            let Some(op) = self.definition(value) else {
                value = self.single_edge.get(value).copied().flatten()?;
                continue;
            };
            match &op.kind {
                OpKind::Copy(source) | OpKind::Move(source) => {
                    value = *source;
                }
                OpKind::Cast {
                    kind,
                    v: source,
                    from,
                    to,
                } if is_lossless_ptr_cast(self.table, *kind, *from, *to) => {
                    value = *source;
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if self
                    .value_ty(*base)
                    .and_then(|ty| ptr_wrapper_field(self.table, ty))
                    == Some(*field as usize) =>
                {
                    value = *base;
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                    ..
                } => {
                    let idx = ptr_wrapper_aggregate_field(self.table, *ty, fields.len())?;
                    value = fields[idx];
                }
                _ => return None,
            }
        }
        None
    }

    fn collect_ptr_wrapper_chain_in_block(
        &self,
        block: RBlockId,
        mut value: ValueId,
        stop: ValueId,
        out: &mut BTreeSet<usize>,
        zst_candidates: &mut Vec<ValueId>,
    ) {
        for _ in 0..16 {
            if value == stop {
                break;
            }
            let Some(site) = self.def_site(value) else {
                break;
            };
            if site.block != block {
                break;
            }
            let Some(op) = self.func.blocks[block].op(site.op) else {
                break;
            };
            let next = match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) => *s,
                OpKind::Cast {
                    kind,
                    v: s,
                    from,
                    to,
                } if is_lossless_ptr_cast(self.table, *kind, *from, *to) => *s,
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if self
                    .value_ty(*base)
                    .and_then(|ty| ptr_wrapper_field(self.table, ty))
                    == Some(*field as usize) =>
                {
                    *base
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                    ..
                } => {
                    let Some(idx) = ptr_wrapper_aggregate_field(self.table, *ty, fields.len())
                    else {
                        break;
                    };
                    for (i, &field_val) in fields.iter().enumerate() {
                        if i != idx {
                            zst_candidates.push(field_val);
                        }
                    }
                    fields[idx]
                }
                _ => break,
            };
            out.insert(site.op);
            value = next;
        }
    }

    fn collect_backedge_wrapper_chain(
        &self,
        driver: RBlockId,
        arg: ValueId,
        next_ptr: ValueId,
        out: &mut BTreeSet<usize>,
        zst_candidates: &mut Vec<ValueId>,
        invariant_param_candidates: &mut Vec<(RBlockId, usize, ValueId)>,
    ) -> Option<()> {
        let mut cur = arg;
        for _ in 0..24 {
            if cur == next_ptr {
                return Some(());
            }
            let Some(site) = self.def_site(cur) else {
                let (param_block, param_pos) =
                    self.func.blocks.iter_enumerated().find_map(|(bid, b)| {
                        b.params
                            .iter()
                            .position(|p| *p == cur)
                            .map(|pos| (bid, pos))
                    })?;
                invariant_param_candidates.push((param_block, param_pos, cur));
                cur = self.single_edge.get(cur).copied().flatten()?;
                continue;
            };
            if site.block == driver {
                out.insert(site.op);
            }
            cur = match &self.func.blocks[site.block].op(site.op)?.kind {
                OpKind::Copy(s) | OpKind::Move(s) => *s,
                OpKind::Cast {
                    kind,
                    v: s,
                    from,
                    to,
                } if is_lossless_ptr_cast(self.table, *kind, *from, *to) => *s,
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if self
                    .value_ty(*base)
                    .and_then(|ty| ptr_wrapper_field(self.table, ty))
                    == Some(*field as usize) =>
                {
                    *base
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                    ..
                } => {
                    let idx = ptr_wrapper_aggregate_field(self.table, *ty, fields.len())?;
                    if site.block == driver {
                        for (i, &field_val) in fields.iter().enumerate() {
                            if i != idx {
                                zst_candidates.push(field_val);
                            }
                        }
                    }
                    fields[idx]
                }
                _ => return None,
            };
        }
        None
    }

    fn collect_unused_zst_ops_in_block(
        &self,
        block: RBlockId,
        mut candidates: Vec<ValueId>,
        removed_ops: &mut BTreeSet<usize>,
    ) {
        while let Some(val) = candidates.pop() {
            if !self.value_ty(val).is_some_and(|ty| self.table.is_zst(ty)) {
                continue;
            }
            let Some(site) = self.def_site(val) else {
                continue;
            };
            if site.block != block || removed_ops.contains(&site.op) {
                continue;
            }
            let Some(op) = self.func.blocks[block].op(site.op) else {
                continue;
            };
            let is_pure_zst = matches!(
                op.kind,
                OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate {
                        active_field: None,
                        ..
                    }
            );
            if !is_pure_zst {
                continue;
            }
            let used_elsewhere = self.func.blocks.iter_enumerated().any(|(bid, b)| {
                b.all_ops().enumerate().any(|(oi, other)| {
                    !(bid == block && removed_ops.contains(&oi))
                        && op_uses_any(&other.kind, |u| u == val)
                }) || term_uses_any(&b.term, |u| u == val)
            });
            if !used_elsewhere {
                removed_ops.insert(site.op);
                op.kind.for_each_use(|u| candidates.push(u));
            }
        }
    }

    fn validate_dead_invariant_params(
        &self,
        region: &LoopRegion,
        p_idx: usize,
        candidates: &[(RBlockId, usize, ValueId)],
    ) -> Option<BTreeMap<RBlockId, Vec<usize>>> {
        let mut map: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
        if candidates.is_empty() {
            return Some(map);
        }
        let backedge_set: BTreeSet<RBlockId> = region.backedges.iter().copied().collect();
        let mut candidate_vals = BTreeSet::new();
        let mut candidate_slots = BTreeSet::new();
        for &(b_id, pos, val) in candidates {
            if b_id == region.header || !region.scc.contains(&b_id) {
                return None;
            }
            candidate_vals.insert(val);
            candidate_slots.insert((b_id, pos));
            map.entry(b_id).or_default().push(pos);
        }
        for positions in map.values_mut() {
            positions.sort_unstable();
            positions.dedup();
        }
        for (block_id, block) in self.func.blocks.iter_enumerated() {
            if block
                .all_ops()
                .any(|op| op_uses_any(&op.kind, |u| candidate_vals.contains(&u)))
            {
                return None;
            }
            let scrut_uses = match &block.term {
                RTerm::Switch { scrut, .. } => Some(*scrut),
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => Some(*v),
                _ => None,
            };
            if scrut_uses.is_some_and(|u| candidate_vals.contains(&u)) {
                return None;
            }
            for (target, args) in block.term.edges() {
                if map.contains_key(&target) && args.len() != self.func.blocks[target].params.len()
                {
                    return None;
                }
                for (pos, arg) in args.iter().enumerate() {
                    if !candidate_vals.contains(arg) {
                        continue;
                    }
                    let allowed_edge = (target == region.header
                        && pos == p_idx
                        && backedge_set.contains(&block_id))
                        || candidate_slots.contains(&(target, pos));
                    if !allowed_edge {
                        return None;
                    }
                }
            }
        }
        Some(map)
    }

    fn removed_ops_are_local(&self, check: &LocalityCheck<'_>) -> bool {
        let region = check.region;
        let mut removed = BTreeSet::new();
        for &param_idx in check.removed_params {
            if let Some(&param) = self.func.blocks[region.header].params.get(param_idx) {
                removed.insert(param);
            }
        }
        for (&block_id, ops) in check.removed_ops {
            for &op_idx in ops {
                if let Some(res) = self.func.blocks[block_id]
                    .op(op_idx)
                    .and_then(|op| op.result)
                {
                    removed.insert(res);
                }
            }
        }
        let mut allowed = BTreeSet::new();
        for v in check.exposed.iter().copied().flatten() {
            allowed.insert(v);
        }
        let backedge_set: BTreeSet<RBlockId> = region.backedges.iter().copied().collect();
        let param_set: BTreeSet<usize> = check.removed_params.iter().copied().collect();
        for (block_id, block) in self.func.blocks.iter_enumerated() {
            if block_id == region.header {
                continue;
            }
            let is_bypassed = check.bypassed_driver == Some(block_id);
            for (op_index, op) in block.all_ops().enumerate() {
                if check
                    .removed_ops
                    .get(&block_id)
                    .is_some_and(|set| set.contains(&op_index))
                {
                    continue;
                }
                let allowed_direct_ptr = check.direct_ptr_param.is_some_and(|dp| {
                    region.scc.contains(&block_id)
                        && !is_bypassed
                        && match &op.kind {
                            OpKind::StoreThrough { ptr, v } => *ptr == dp && *v != dp,
                            OpKind::Deref(ptr) => *ptr == dp,
                            _ => false,
                        }
                });
                if op_uses_any(&op.kind, |value| {
                    removed.contains(&value)
                        && !allowed.contains(&value)
                        && !(allowed_direct_ptr && Some(value) == check.direct_ptr_param)
                }) {
                    return false;
                }
                if (!region.scc.contains(&block_id) || is_bypassed)
                    && op_uses_any(&op.kind, |value| allowed.contains(&value))
                {
                    return false;
                }
            }
            if is_bypassed {
                if term_uses_any(&block.term, |value| allowed.contains(&value)) {
                    return false;
                }
                continue;
            }
            let non_edge_use = match &block.term {
                RTerm::Switch { scrut, .. } => Some(*scrut),
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => Some(*v),
                _ => None,
            };
            if let Some(v) = non_edge_use {
                if (removed.contains(&v) && !allowed.contains(&v))
                    || (!region.scc.contains(&block_id) && allowed.contains(&v))
                {
                    return false;
                }
            }
            let is_backedge = backedge_set.contains(&block_id);
            for (target, args) in block.term.edges() {
                let skip_invariant = check.removed_invariant_params.get(&target);
                for (pos, arg) in args.iter().enumerate() {
                    if is_backedge && target == region.header && param_set.contains(&pos) {
                        continue;
                    }
                    if skip_invariant.is_some_and(|positions| positions.contains(&pos)) {
                        continue;
                    }
                    if removed.contains(arg) && !allowed.contains(arg) {
                        return false;
                    }
                    if is_backedge
                        && check.extra_backedge_roots.contains(arg)
                        && !allowed.contains(arg)
                    {
                        return false;
                    }
                    if !region.scc.contains(&block_id) && allowed.contains(arg) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn mutable_source_unaliased_in_loop(
        &self,
        region: &LoopRegion,
        source: ValueId,
        (p_idx, end_param_idx): (usize, Option<usize>),
        (preheader_ptr, len, end_root): (ValueId, ValueId, ValueId),
    ) -> bool {
        // Collect values that legitimately form the preheader cursor/end setup from `source`.
        let mut cursor_setup: BTreeSet<ValueId> = BTreeSet::new();
        let mut collect_chain = |mut v: ValueId| {
            for _ in 0..24 {
                if !cursor_setup.insert(v) {
                    break;
                }
                let Some(op) = self.definition(v) else {
                    break;
                };
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => v = *s,
                    OpKind::Cast {
                        kind,
                        v: s,
                        from,
                        to,
                    } if is_lossless_ptr_cast(self.table, *kind, *from, *to) => v = *s,
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } if self
                        .value_ty(*base)
                        .and_then(|ty| ptr_wrapper_field(self.table, ty))
                        == Some(*field as usize) =>
                    {
                        v = *base;
                    }
                    OpKind::Aggregate {
                        ty,
                        variant: 0,
                        active_field: None,
                        fields,
                        ..
                    } => {
                        let Some(idx) = ptr_wrapper_aggregate_field(self.table, *ty, fields.len())
                        else {
                            break;
                        };
                        v = fields[idx];
                    }
                    OpKind::RawView {
                        root: Root::Value(s),
                        path,
                        ..
                    } if path.as_slice() == [Proj::Deref] => v = *s,
                    _ => break,
                }
            }
        };
        collect_chain(preheader_ptr);
        collect_chain(end_root);
        if let Some((l, _, _)) = self
            .definition(end_root)
            .and_then(|op| self.match_ptr_offset_op(op))
        {
            collect_chain(l);
        }
        cursor_setup.remove(&source);
        cursor_setup.insert(len);

        // Compute transitive aliases of `source` (excluding `cursor_setup` and `len`).
        let mut aliases: BTreeSet<ValueId> = BTreeSet::from([source]);
        for _ in 0..self.func.values.len().max(1) {
            let before = aliases.len();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    let Some(res) = op.result else {
                        // Any store of `source` or an alias (or raw cursor pointer) into a cell,
                        // field, or pointee lets unsafe code read/mutate it inside the loop.
                        if matches!(
                            op.kind,
                            OpKind::CellStore { .. }
                                | OpKind::SetField { .. }
                                | OpKind::StoreThrough { .. }
                        ) && op_uses_any(&op.kind, |u| {
                            aliases.contains(&u) || cursor_setup.contains(&u)
                        }) {
                            return false;
                        }
                        continue;
                    };
                    if cursor_setup.contains(&res) {
                        continue;
                    }
                    if matches!(
                        op.kind,
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            ..
                        }
                    ) {
                        continue;
                    }
                    if op_uses_any(&op.kind, |u| aliases.contains(&u)) {
                        aliases.insert(res);
                    }
                }
                for (target, args) in block.term.edges() {
                    for (pos, arg) in args.iter().enumerate() {
                        if target == region.header && (pos == p_idx || Some(pos) == end_param_idx) {
                            continue;
                        }
                        if aliases.contains(arg) {
                            if let Some(&param) = self.func.blocks[target].params.get(pos) {
                                aliases.insert(param);
                            }
                        }
                    }
                }
            }
            if aliases.len() == before {
                break;
            }
        }

        for &b in &region.scc {
            let block = &self.func.blocks[b];
            if block
                .all_ops()
                .any(|op| op_uses_any(&op.kind, |u| aliases.contains(&u)))
                || term_uses_any(&block.term, |u| aliases.contains(&u))
            {
                return false;
            }
        }
        true
    }

    fn tainted_values(
        &self,
        seeds: &[ValueId],
        old_index: Option<ValueId>,
        old_item_ref: Option<ValueId>,
        old_byte: Option<ValueId>,
        direct_ptr_param: Option<ValueId>,
    ) -> BTreeSet<ValueId> {
        let mut tainted: BTreeSet<ValueId> = seeds.iter().copied().collect();
        for _ in 0..self.func.values.len().max(1) {
            let before = tainted.len();
            for block in &self.func.blocks {
                for (target, args) in block.term.edges() {
                    for (position, value) in args.iter().enumerate() {
                        if tainted.contains(value) {
                            if let Some(param) = self.func.blocks[target].params.get(position) {
                                tainted.insert(*param);
                            }
                        }
                    }
                }
                for op in block.all_ops() {
                    if let OpKind::Deref(ptr) = op.kind {
                        if direct_ptr_param == Some(ptr) {
                            continue;
                        }
                    }
                    if op_uses_any(&op.kind, |value| tainted.contains(&value)) {
                        if let Some(result) = op.result {
                            if Some(result) != old_index
                                && Some(result) != old_item_ref
                                && Some(result) != old_byte
                            {
                                tainted.insert(result);
                            }
                        }
                    }
                }
            }
            if tainted.len() == before {
                break;
            }
        }
        tainted
    }

    fn non_escaping(
        &self,
        loop_blocks: &BTreeSet<RBlockId>,
        tainted: &BTreeSet<ValueId>,
        direct_ptr_param: Option<ValueId>,
    ) -> bool {
        for (block_id, block) in self.func.blocks.iter_enumerated() {
            for op in block.all_ops() {
                if !op_uses_any(&op.kind, |value| tainted.contains(&value)) {
                    continue;
                }
                let allowed = match &op.kind {
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Field { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. } => op.result.is_some(),
                    OpKind::Aggregate { .. } => op.result.is_some_and(|r| tainted.contains(&r)),
                    OpKind::Intrinsic { fallback: None, .. } => op.result.is_some(),
                    OpKind::SetField { base, .. } => tainted.contains(base),
                    OpKind::StoreThrough { ptr, v } => {
                        (tainted.contains(ptr) && self.mutable_borrow(*ptr))
                            || (direct_ptr_param == Some(*ptr)
                                && loop_blocks.contains(&block_id)
                                && !tainted.contains(v))
                    }
                    OpKind::Assert { .. }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => true,
                    _ => false,
                };
                if !allowed {
                    return false;
                }
            }
            let term_uses_tainted = term_uses_any(&block.term, |value| tainted.contains(&value));
            if term_uses_tainted && !loop_blocks.contains(&block_id) {
                return false;
            }
            if matches!(&block.term, RTerm::Return(value) | RTerm::Throw(value)
                if value.is_some_and(|value| tainted.contains(&value)))
            {
                return false;
            }
        }
        true
    }

    fn mutable_borrow(&self, mut value: ValueId) -> bool {
        for _ in 0..8 {
            match self.definition(value).map(|op| &op.kind) {
                Some(OpKind::Copy(source) | OpKind::Move(source)) => value = *source,
                Some(OpKind::BorrowView { mutable: true, .. }) => return true,
                _ => return false,
            }
        }
        false
    }

    fn common_exit(
        &self,
        scc: &BTreeSet<RBlockId>,
        exits: &BTreeSet<RBlockId>,
    ) -> Option<RBlockId> {
        if exits.is_empty() {
            return None;
        }
        let distances: Vec<IndexVec<RBlockId, Option<usize>>> = exits
            .iter()
            .map(|&start| distances(self.func, start))
            .collect();
        self.func
            .blocks
            .indices()
            .filter(|&block| {
                !scc.contains(&block) && distances.iter().all(|row| row[block].is_some())
            })
            .min_by_key(|&block| {
                let ds: Vec<usize> = distances.iter().filter_map(|row| row[block]).collect();
                (
                    ds.iter().copied().max().unwrap_or(usize::MAX),
                    ds.iter().sum::<usize>(),
                    block,
                )
            })
    }

    fn discardable_exit_chain(
        &self,
        tainted: &BTreeSet<ValueId>,
        mut at: RBlockId,
        exit: RBlockId,
    ) -> bool {
        let mut seen = BTreeSet::new();
        while at != exit {
            if !seen.insert(at) {
                return false;
            }
            let Some(block) = self.block(at) else {
                return false;
            };
            let RTerm::Goto(target) = &block.term else {
                return false;
            };
            if !block.params.is_empty()
                || !target.args.is_empty()
                || block
                    .plain_ops
                    .iter()
                    .any(|op| !self.discardable_tainted_op(tainted, op))
            {
                return false;
            }
            at = target.block;
        }
        true
    }

    fn discardable_tainted_op(&self, tainted: &BTreeSet<ValueId>, op: &Op) -> bool {
        match &op.kind {
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::Cast { .. } => op.result.is_some_and(|value| tainted.contains(&value)),
            OpKind::Intrinsic { .. } => op.result.is_some_and(|value| {
                tainted.contains(&value)
                    && self.value_ty(value).is_some_and(|ty| {
                        super::slice_forward::slice_view_parts(
                            self.table,
                            self.interns,
                            &op.kind,
                            ty,
                        )
                        .is_some()
                    })
            }),
            OpKind::SetField { base, .. } => op.result.is_none() && tainted.contains(base),
            OpKind::StoreThrough { ptr, .. } => {
                op.result.is_none() && tainted.contains(ptr) && self.mutable_borrow(*ptr)
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            _ => false,
        }
    }

    fn strip_copies(&self, mut value: ValueId) -> Option<ValueId> {
        for _ in 0..16 {
            let Some(op) = self.definition(value) else {
                value = self.single_edge.get(value).copied().flatten()?;
                continue;
            };
            match op.kind {
                OpKind::Copy(source) | OpKind::Move(source) => value = source,
                _ => return Some(value),
            }
        }
        None
    }

    fn copy_root(&self, mut value: ValueId) -> Option<ValueId> {
        for _ in 0..16 {
            match self.definition(value).map(|op| &op.kind) {
                Some(OpKind::Copy(source) | OpKind::Move(source)) => value = *source,
                Some(_) => return Some(value),
                None => {
                    if let Some(source) = self.single_edge.get(value).copied().flatten() {
                        value = source;
                    } else {
                        return Some(value);
                    }
                }
            }
        }
        None
    }

    fn source_length_matches(&self, source: ValueId, len: ValueId) -> bool {
        let Some(source_root) = self.copy_root(source) else {
            return false;
        };
        let Some(len_root) = self.copy_root(len) else {
            return false;
        };
        let len_metadata_target = match self.definition(len_root).map(|op| &op.kind) {
            Some(OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            }) => self.copy_root(*v),
            _ => None,
        };
        if len_metadata_target == Some(source_root) {
            return true;
        }
        if let Some(op) = self.definition(source_root) {
            let mut peeled_source = source_root;
            if let OpKind::BorrowView {
                root: Root::Value(inner),
                path,
                ..
            } = &op.kind
            {
                if path.as_slice() == [Proj::Deref] {
                    if let Some(inner_root) = self.copy_root(*inner) {
                        peeled_source = inner_root;
                    }
                }
            }
            if let Some(peeled_op) = self.definition(peeled_source) {
                if self
                    .value_ty(peeled_source)
                    .and_then(|ty| {
                        super::slice_forward::slice_view_parts(
                            self.table,
                            self.interns,
                            &peeled_op.kind,
                            ty,
                        )
                    })
                    .is_some_and(|(_, found)| self.copy_root(found) == Some(len_root))
                {
                    return true;
                }
            }
            match &op.kind {
                OpKind::Call {
                    callee: RCallee::Runtime { sysroot: true, .. },
                    semantic: CallSemantic::RawParts,
                    args,
                    ..
                } if args.len() == 2 && self.copy_root(args[1]) == Some(len_root) => {
                    return true;
                }
                OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::Subtype | CastKind::PointerCoercion,
                    v: str_val,
                    from,
                    to,
                } if is_str_ref_to_byte_slice_ref(self.table, *from, *to) => {
                    if let Some(str_root) = self.copy_root(*str_val) {
                        if len_metadata_target == Some(str_root) {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn match_ptr_offset_op(&self, op: &Op) -> Option<(ValueId, ValueId, TypeId)> {
        match &op.kind {
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ty,
            } => Some((*l, *r, *ty)),
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && self.interns.is_some_and(|i| {
                        matches!(i.str(*name), Some("offset" | "arith_offset"))
                    }) =>
            {
                let res_ty = self.value_ty(op.result?)?;
                Some((args[0], args[1], res_ty))
            }
            _ => None,
        }
    }

    fn is_scalar(&self, value: ValueId, expected: u128) -> bool {
        self.strip_copies(value)
            .and_then(|value| self.definition(value))
            .is_some_and(
                |op| matches!(op.kind, OpKind::Const(ConstTree::Scalar { bits, .. }) if bits == expected),
            )
    }
}

fn is_raw_ptr_to(table: &TypeTable, ptr: TypeId, pointee: TypeId, require_mut: bool) -> bool {
    matches!(
        table.get(ptr).map(|descriptor| &descriptor.kind),
        Some(TypeKind::RawPointer { pointee: found, mutable })
            if *found == pointee && (!require_mut || *mutable)
    )
}

fn ptr_wrapper_field(table: &TypeTable, ty: TypeId) -> Option<usize> {
    let descriptor = table.get(ty)?;
    if descriptor.iterator() != IteratorIdentity::None {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &descriptor.kind
    else {
        return None;
    };
    let mut non_zst = None;
    for (idx, field) in fields.iter().enumerate() {
        if !table.is_zst(field.ty) {
            if non_zst.is_some() {
                return None;
            }
            non_zst = Some((idx, field.ty));
        }
    }
    let (idx, field_ty) = non_zst?;
    matches!(
        table.get(table.peeled(field_ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
    )
    .then_some(idx)
}

fn ptr_wrapper_aggregate_field(table: &TypeTable, ty: TypeId, fields_len: usize) -> Option<usize> {
    let idx = ptr_wrapper_field(table, ty)?;
    let fields = table.struct_fields(ty)?;
    (fields_len == fields.len() && idx < fields_len).then_some(idx)
}

fn resolve_ptr_pointee(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..8 {
        if let Some(TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. }) =
            table
                .get(table.peeled(ty))
                .map(|descriptor| &descriptor.kind)
        {
            return Some(*pointee);
        }
        let idx = ptr_wrapper_field(table, ty)?;
        ty = table.struct_fields(ty)?.get(idx)?.ty;
    }
    None
}

fn is_lossless_ptr_cast(table: &TypeTable, kind: CastKind, from: TypeId, to: TypeId) -> bool {
    if !matches!(
        kind,
        CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype | CastKind::Transmute
    ) {
        return false;
    }
    let (Some(from_p), Some(to_p)) = (
        resolve_ptr_pointee(table, from),
        resolve_ptr_pointee(table, to),
    ) else {
        return false;
    };
    table.peeled(from_p) == table.peeled(to_p)
        || (matches!(kind, CastKind::PtrToPtr)
            && matches!(
                table.get(from_p).map(|descriptor| &descriptor.kind),
                Some(TypeKind::Slice(elem)) if *elem == to_p
            ))
}

fn distances(func: &Func, start: RBlockId) -> IndexVec<RBlockId, Option<usize>> {
    let mut distance: IndexVec<RBlockId, Option<usize>> =
        IndexVec::from_elem(None, func.blocks.len());
    let Some(slot) = distance.get_mut(start) else {
        return distance;
    };
    *slot = Some(0);
    let mut queue = VecDeque::from([start]);
    while let Some(block) = queue.pop_front() {
        let next_distance = distance[block].unwrap_or(0) + 1;
        for successor in func.blocks[block].term.successors() {
            let slot = &mut distance[successor];
            if slot.is_none() {
                *slot = Some(next_distance);
                queue.push_back(successor);
            }
        }
    }
    distance
}

fn materialize_preheader(
    func: &mut Func,
    edge: PreheaderEdge,
    header: RBlockId,
    preheader_ops: Vec<Op>,
    removed_params: &[usize],
    initial: ValueId,
) -> RBlockId {
    match edge {
        PreheaderEdge::Existing(pre) => {
            func.blocks[pre].plain_ops.extend(preheader_ops);
            let preheader_args = edge_to(&mut func.blocks[pre].term, header)
                .expect("a matched preheader edge exists");
            for &idx in removed_params.iter().rev() {
                preheader_args.remove(idx);
            }
            preheader_args.push(initial);
            pre
        }
        PreheaderEdge::SplitEdge(pred) => {
            let new_pre = RBlockId(func.blocks.len() as u32);
            let orig_target = replace_edge_target(&mut func.blocks[pred].term, header, new_pre)
                .expect("a matched split preheader edge exists");
            let mut preheader_args = orig_target.args;
            for &idx in removed_params.iter().rev() {
                preheader_args.remove(idx);
            }
            preheader_args.push(initial);
            func.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: preheader_ops,
                term: RTerm::Goto(BlockTarget::new(header, preheader_args)),
            });
            new_pre
        }
    }
}

fn apply(func: &mut Func, found: LoopMatch) -> SliceIteratorLoop {
    let cursor = fresh_with_type(func, found.cursor_ty, found.origin);
    let body_cursor = fresh_with_type(func, found.cursor_ty, found.origin);

    let mut preheader_ops = Vec::new();
    let bound_len = if found.cursor_ty != found.usize_ty {
        let cast_len = fresh_with_type(func, found.cursor_ty, found.origin);
        preheader_ops.push(Op {
            result: Some(cast_len),
            origin: found.origin,
            kind: OpKind::Cast {
                kind: CastKind::IntToInt,
                v: found.len,
                from: found.usize_ty,
                to: found.cursor_ty,
            },
        });
        cast_len
    } else {
        found.len
    };
    let initial = fresh_with_type(func, found.cursor_ty, found.origin);
    preheader_ops.push(Op {
        result: Some(initial),
        origin: found.origin,
        kind: OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: found.cursor_width,
        }),
    });

    let mut removed_params = found.removed_header_params.clone();
    removed_params.sort_unstable();
    removed_params.dedup();

    let preheader = materialize_preheader(
        func,
        found.preheader,
        found.header,
        preheader_ops,
        &removed_params,
        initial,
    );

    let condition = fresh_bool(func, found.bool_ty, found.origin);
    let index = match found.adapter {
        Adapter::Plain => body_cursor,
        Adapter::Enumerate { .. } if found.cursor_ty == found.usize_ty => body_cursor,
        Adapter::Enumerate { .. } => fresh_with_type(func, found.usize_ty, found.origin),
    };
    let item_ref = fresh_with_type(func, found.item_ref_ty, found.origin);
    let hoisted_byte = found
        .item
        .hoisted_item()
        .map(|old| (old, fresh_with_type(func, found.byte_ty, found.origin)));
    let one = fresh_with_type(func, found.cursor_ty, found.origin);
    let next = fresh_with_type(func, found.cursor_ty, found.origin);
    let direct = RBlockId(func.blocks.len() as u32);

    let mut header_ops: Vec<Op> = func.blocks[found.header]
        .plain_ops
        .iter()
        .filter(|op| {
            matches!(op.kind, OpKind::Const(_))
                && op
                    .result
                    .is_some_and(|r| found.exit_target.args.contains(&r))
        })
        .cloned()
        .collect();
    header_ops.push(Op {
        result: Some(condition),
        origin: found.origin,
        kind: OpKind::Binary {
            op: BinaryOp::Lt,
            l: cursor,
            r: bound_len,
            ty: found.cursor_ty,
        },
    });
    for &idx in removed_params.iter().rev() {
        func.blocks[found.header].params.remove(idx);
    }
    func.blocks[found.header].params.push(cursor);
    func.blocks[found.header].plain_ops = header_ops;
    let exit_block = found.exit_target.block;
    func.blocks[found.header].term = RTerm::Switch {
        scrut: condition,
        scrut_ty: found.bool_ty,
        cases: vec![SwitchCase::new(0, found.exit_target)],
        default: BlockTarget::new(direct, vec![cursor]),
    };

    for &backedge in &found.backedges {
        let args = edge_to(&mut func.blocks[backedge].term, found.header)
            .expect("a matched backedge exists");
        for &idx in removed_params.iter().rev() {
            args.remove(idx);
        }
        args.push(next);
    }

    let mut direct_ops = Vec::new();
    if matches!(found.adapter, Adapter::Enumerate { .. }) && found.cursor_ty != found.usize_ty {
        direct_ops.push(Op {
            result: Some(index),
            origin: found.origin,
            kind: OpKind::Cast {
                kind: CastKind::IntToInt,
                v: body_cursor,
                from: found.cursor_ty,
                to: found.usize_ty,
            },
        });
    }
    direct_ops.push(Op {
        result: Some(item_ref),
        origin: found.origin,
        kind: OpKind::BorrowView {
            root: Root::Value(found.source),
            path: vec![Proj::Deref, Proj::Index(body_cursor)],
            mutable: found.item.mutable(),
        },
    });
    if let Some((_, byte)) = hoisted_byte {
        direct_ops.push(Op {
            result: Some(byte),
            origin: found.origin,
            kind: OpKind::Deref(item_ref),
        });
    }
    direct_ops.push(Op {
        result: Some(one),
        origin: found.origin,
        kind: OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: found.cursor_width,
        }),
    });
    direct_ops.push(Op {
        result: Some(next),
        origin: found.origin,
        kind: OpKind::Binary {
            op: BinaryOp::Add,
            l: body_cursor,
            r: one,
            ty: found.cursor_ty,
        },
    });
    let body_args = if found.item.pass_to_body() {
        vec![item_ref]
    } else {
        Vec::new()
    };
    func.blocks.push(RBlock {
        params: vec![body_cursor],
        plain_ops: direct_ops,
        term: RTerm::Goto(BlockTarget::new(found.body, body_args)),
    });

    if !found.removed_invariant_params.is_empty() {
        for (&block_id, positions) in &found.removed_invariant_params {
            for &pos in positions.iter().rev() {
                func.blocks[block_id].params.remove(pos);
            }
        }
        for block in &mut func.blocks {
            block.term.edges_mut(|target, args| {
                if let Some(positions) = found.removed_invariant_params.get(target) {
                    for &pos in positions.iter().rev() {
                        if pos < args.len() {
                            args.remove(pos);
                        }
                    }
                }
            });
        }
    }
    if !found.removed_ops.is_empty() {
        for (&block_id, drop_set) in &found.removed_ops {
            if block_id == found.header {
                continue;
            }
            let kept = std::mem::take(&mut func.blocks[block_id].plain_ops)
                .into_iter()
                .enumerate()
                .filter(|(i, _)| !drop_set.contains(i))
                .map(|(_, op)| op)
                .collect();
            func.blocks[block_id].plain_ops = kept;
        }
        if found.driver != found.body {
            func.blocks[found.driver].term = RTerm::Unreachable;
        }
    }
    let rewrite = |value: ValueId| {
        if found.adapter.old_index() == Some(value) {
            index
        } else if found.item.rewritten_item_ref() == Some(value) {
            item_ref
        } else if let Some((old_byte, new_byte)) = hoisted_byte {
            if value == old_byte {
                new_byte
            } else {
                value
            }
        } else {
            value
        }
    };
    for &block in &found.rewrite_blocks {
        if block == found.driver && found.driver != found.body {
            continue;
        }
        func.blocks[block].visit_values_mut(|v| *v = rewrite(*v));
    }

    // The old adapter remains unreachable until DCE. Keeping structural deletion in the one
    // existing pass means block and value compaction still have a single owner.
    SliceIteratorLoop {
        #[cfg(test)]
        adapter: match found.adapter {
            Adapter::Plain => IteratorIdentity::Slice,
            Adapter::Enumerate { .. } => IteratorIdentity::Enumerate,
        },
        preheader,
        header: found.header,
        direct,
        body: found.body,
        exit: exit_block,
        source: found.source,
        len: found.len,
        bound_len,
        cursor,
        body_cursor,
        next,
        #[cfg(test)]
        enumerate_index: index,
        #[cfg(test)]
        byte: hoisted_byte.map(|(_, byte)| byte),
        #[cfg(test)]
        byte_ty: found.byte_ty,
        #[cfg(test)]
        cursor_ty: found.cursor_ty,
    }
}

fn is_slice_ref(func: &Func, table: &TypeTable, value: ValueId) -> Option<bool> {
    let def = func.values.get(value)?;
    if def.carrier != Carrier::Baseline {
        return None;
    }
    let TypeKind::Reference { mutable, .. } = &table.get(def.ty)?.kind else {
        return None;
    };
    sized_non_zst_slice_element(table, def.ty)?;
    Some(*mutable)
}

fn is_str_ref_to_byte_slice_ref(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let Some(TypeKind::Reference {
        pointee: from_pointee,
        mutable: false,
    }) = table.get(table.peeled(from)).map(|d| &d.kind)
    else {
        return false;
    };
    if !matches!(
        table.get(table.peeled(*from_pointee)).map(|d| &d.kind),
        Some(TypeKind::Str)
    ) {
        return false;
    }
    let Some(TypeKind::Reference {
        pointee: to_pointee,
        mutable: false,
    }) = table.get(table.peeled(to)).map(|d| &d.kind)
    else {
        return false;
    };
    let Some(TypeKind::Slice(elem)) = table.get(table.peeled(*to_pointee)).map(|d| &d.kind) else {
        return false;
    };
    table.int_info(table.peeled(*elem)) == Some((false, 8))
}

fn unique_edge_args(term: &RTerm, target: RBlockId) -> Option<&[ValueId]> {
    match term {
        RTerm::Goto(goto_target) if goto_target.block == target => Some(&goto_target.args),
        RTerm::Switch { cases, default, .. } => {
            let mut found: Option<&[ValueId]> = None;
            for c in cases {
                if c.target.block == target {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(&c.target.args);
                }
            }
            if default.block == target {
                if found.is_some() {
                    return None;
                }
                found = Some(&default.args);
            }
            found
        }
        RTerm::Invoke { normal, unwind, .. }
            if normal.block == target && unwind.block != target =>
        {
            Some(&normal.args)
        }
        _ => None,
    }
}

fn replace_edge_target(
    term: &mut RTerm,
    old_target: RBlockId,
    new_target: RBlockId,
) -> Option<BlockTarget> {
    match term {
        RTerm::Goto(goto_target) if goto_target.block == old_target => Some(std::mem::replace(
            goto_target,
            BlockTarget::bare(new_target),
        )),
        RTerm::Switch { cases, default, .. } => {
            let case_hits = cases
                .iter()
                .filter(|c| c.target.block == old_target)
                .count();
            let def_hit = usize::from(default.block == old_target);
            if case_hits + def_hit != 1 {
                return None;
            }
            if default.block == old_target {
                return Some(std::mem::replace(default, BlockTarget::bare(new_target)));
            }
            cases
                .iter_mut()
                .find(|c| c.target.block == old_target)
                .map(|c| std::mem::replace(&mut c.target, BlockTarget::bare(new_target)))
        }
        RTerm::Invoke { normal, unwind, .. }
            if normal.block == old_target && unwind.block != old_target =>
        {
            Some(std::mem::replace(normal, BlockTarget::bare(new_target)))
        }
        _ => None,
    }
}

fn edge_to(term: &mut RTerm, target: RBlockId) -> Option<&mut Vec<ValueId>> {
    match term {
        RTerm::Goto(goto_target) if goto_target.block == target => Some(&mut goto_target.args),
        RTerm::Switch { cases, default, .. } => {
            let case_hits = cases.iter().filter(|c| c.target.block == target).count();
            let def_hit = usize::from(default.block == target);
            if case_hits + def_hit != 1 {
                return None;
            }
            if default.block == target {
                return Some(&mut default.args);
            }
            cases
                .iter_mut()
                .find(|c| c.target.block == target)
                .map(|c| &mut c.target.args)
        }
        RTerm::Invoke { normal, unwind, .. }
            if normal.block == target && unwind.block != target =>
        {
            Some(&mut normal.args)
        }
        _ => None,
    }
}

fn fresh_with_type(func: &mut Func, ty: TypeId, origin: OriginId) -> ValueId {
    func.push_value(ty, Carrier::Baseline, origin)
}

fn fresh_bool(func: &mut Func, ty: TypeId, origin: OriginId) -> ValueId {
    fresh_with_type(func, ty, origin)
}

fn definitions(def_use: &DefUse) -> IndexVec<ValueId, Option<Site>> {
    def_use
        .defs
        .iter()
        .map(|def| match *def {
            ValueDef::Op { block, index } => Some(Site { block, op: index }),
            ValueDef::Undefined | ValueDef::Param { .. } => None,
        })
        .collect()
}

fn single_edge_param_sources(
    func: &Func,
    cfg: &Cfg,
    def_use: &DefUse,
) -> IndexVec<ValueId, Option<ValueId>> {
    let mut sources = IndexVec::from_elem(None, func.values.len());
    let incoming: IndexVec<RBlockId, _> = cfg.reachable_incoming_args(func).into();
    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id == RBlockId(0) || !cfg.doms.is_reachable(block_id) {
            continue;
        }
        let edges = &incoming[block_id];
        if edges.is_empty() || edges.iter().any(|args| args.len() != block.params.len()) {
            continue;
        }
        for (pos, &param) in block.params.iter().enumerate() {
            let mut single: Option<ValueId> = None;
            let mut valid = true;
            for args in edges {
                let arg = args[pos];
                if arg == param {
                    continue;
                }
                match single {
                    None => single = Some(arg),
                    Some(known) if known == arg => {}
                    Some(_) => {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid {
                continue;
            }
            let Some(source) = single else {
                continue;
            };
            if edges.len() > 1 {
                let def_b = def_use
                    .def_site(source)
                    .map(|(b, _)| b)
                    .or_else(|| def_use.param_site(source).map(|(b, _)| b));
                let Some(def_b) = def_b else {
                    continue;
                };
                if !cfg.doms.dominates(def_b, block_id) {
                    continue;
                }
            }
            if let Some(slot) = sources.get_mut(param) {
                *slot = Some(source);
            }
        }
    }
    sources
}

fn op_uses_any(kind: &OpKind, mut pred: impl FnMut(ValueId) -> bool) -> bool {
    let mut found = false;
    kind.for_each_use(|v| {
        if !found && pred(v) {
            found = true;
        }
    });
    found
}

fn term_uses_any(term: &RTerm, mut pred: impl FnMut(ValueId) -> bool) -> bool {
    let mut found = false;
    term.for_each_use(|v| {
        if !found && pred(v) {
            found = true;
        }
    });
    found
}

fn is_ref_to(table: &TypeTable, reference: TypeId, pointee: TypeId, mutable: bool) -> bool {
    matches!(
        table.get(reference).map(|descriptor| &descriptor.kind),
        Some(TypeKind::Reference { pointee: found, mutable: m })
            if *found == pointee && *m == mutable
    )
}

// ============================================================================
// Loop-carried immutable slice tail-subslice (`s = &s[step..]`) cursor promotion
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum TailBackedgeStep {
    Zero,
    Dynamic { step: ValueId },
    Const { step: u32 },
}

struct TailSubsliceMatch {
    header: RBlockId,
    p_idx: usize,
    slice_param: ValueId,
    slice_ref_ty: TypeId,
    usize_ty: TypeId,
    raw_slice_ty: Option<TypeId>,
    elem_ptr_ty: Option<TypeId>,
    base_slice: ValueId,
    base_insert_block: RBlockId,
    base_insert_pos: usize,
    origin: OriginId,
    slice_aliases: BTreeSet<ValueId>,
    ptr_metadata_ops: BTreeSet<ValueId>,
    raw_slice_ptrs: BTreeSet<ValueId>,
    raw_elem_ptrs: BTreeSet<ValueId>,
    live_elem_ptr_defs: BTreeSet<ValueId>,
    dead_ptr_vals: BTreeSet<ValueId>,
    dead_backedge_vals: BTreeSet<ValueId>,
    backedge_steps: BTreeMap<(RBlockId, usize), TailBackedgeStep>,
    index_rewrites: BTreeSet<(RBlockId, usize)>,
    cold_mat_blocks: BTreeSet<RBlockId>,
    cold_exit_edges: BTreeSet<(RBlockId, usize)>,
    /// Cold `SliceView` / `aggregate_raw_ptr` / `slice_from_parts` outside `scc` whose pointer
    /// came from `raw_elem_ptrs` (with optional `Offset` `k`) -> rewritten to a single
    /// `Offset(base_slice, pos [+ k])` so `utf16_str::trace_slice_ptr` recognizes it cleanly.
    cold_slice_view_rewrites: BTreeMap<(RBlockId, usize), Option<ValueId>>,
    needs_live_elem_ptr: bool,
}

/// Promotes loop-carried immutable `&[T]` slice parameters whose backedges repeatedly tail-slice
/// (`s = &s[step..]`, i.e. `SliceView { ptr: Offset(p, step), len: len - step }` or
/// `Proj::Subslice { from: k, to: 0, from_end: true }`) into a zero-allocation `(base_slice, pos)`
/// offset cursor, materializing `&base_slice[pos..]` lazily only on cold exit blocks outside the
/// loop cycle.
fn promote_tail_subslice_loops(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    protected_blocks: &BTreeSet<RBlockId>,
    protected_sources: &BTreeSet<ValueId>,
    compact_now: bool,
) {
    let mut skipped_headers: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut changed = false;
    for _ in 0..8 {
        let found = find_tail_subslice_loop(
            func,
            table,
            interns,
            protected_blocks,
            protected_sources,
            &skipped_headers,
        );
        let Some(plan) = found else {
            break;
        };
        skipped_headers.insert((plan.header, plan.p_idx));
        apply_tail_subslice_loop(func.raw_mut(), table, interns, plan);
        changed = true;
    }
    // When `match_scalarized_loop` lowered zero loops, `pipeline::run_slice_iter` returns without
    // running cleanup DCE and immediately verifies the dirty `Func`. Compact orphaned `ValueId`s
    // here so `Func::verify` sees no undefined slots. When `lowered` is non-empty, keep `ValueId`s
    // stable until `run_slice_iter` checks `SliceCursorLoop` witnesses and runs cleanup DCE.
    if changed && compact_now {
        crate::opt::dce::cleanup::compact_values(func.raw_mut());
    }
}

/// Resolves the canonical `usize` [`TypeId`] for `func`.
///
/// On wasm32, both `u32` and `usize` report `int_info == Some((false, 32))`, so picking the first
/// matching descriptor in `table` can grab `u32` and miss every `PtrMetadata` / `Proj::Index`
/// operation. Prefer the exact result type of any `PtrMetadata` op in `func`, then any
/// `Proj::Index` operand type, then a descriptor named `"usize"`, falling back to a unique
/// `(false, 32)` type only when unambiguous.
fn find_usize_type(func: &Func, table: &TypeTable, interns: Option<&Interns>) -> Option<TypeId> {
    for blk in &func.blocks {
        for op in blk.all_ops() {
            if let (
                Some(res),
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    ..
                },
            ) = (op.result, &op.kind)
            {
                let ty = func.values[res].ty;
                if table.int_info(ty) == Some((false, 32)) {
                    return Some(ty);
                }
            }
        }
    }
    for blk in &func.blocks {
        for op in blk.all_ops() {
            if let OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } = &op.kind {
                for p in path {
                    if let Proj::Index(idx) = p {
                        let ty = func.values[*idx].ty;
                        if table.int_info(ty) == Some((false, 32)) {
                            return Some(ty);
                        }
                    }
                }
            }
        }
    }
    if let Some(interns) = interns {
        if let Some(d) = table.iter().find(|d| {
            table.int_info(d.id) == Some((false, 32))
                && d.name.and_then(|s| interns.str(s)) == Some("usize")
        }) {
            return Some(d.id);
        }
    }
    let mut found: Option<TypeId> = None;
    for d in table.iter() {
        if table.int_info(d.id) == Some((false, 32)) {
            if found.is_some() {
                return None;
            }
            found = Some(d.id);
        }
    }
    found
}

fn find_raw_ptr_type(table: &TypeTable, pointee: TypeId, mutable: bool) -> Option<TypeId> {
    table
        .iter()
        .find(|d| {
            matches!(
                d.kind,
                TypeKind::RawPointer {
                    pointee: found,
                    mutable: m,
                } if found == pointee && m == mutable
            )
        })
        .map(|d| d.id)
}

fn tail_peel_copy_move(
    func: &Func,
    defs: &IndexVec<ValueId, Option<Site>>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..16 {
        let Some(site) = defs.get(v).copied().flatten() else {
            break;
        };
        match func.blocks[site.block].op(site.op).map(|op| &op.kind) {
            Some(OpKind::Copy(s) | OpKind::Move(s)) => v = *s,
            _ => break,
        }
    }
    v
}

fn tail_const_u32(func: &Func, defs: &IndexVec<ValueId, Option<Site>>, v: ValueId) -> Option<u32> {
    let p = tail_peel_copy_move(func, defs, v);
    let site = defs.get(p).copied().flatten()?;
    match func.blocks[site.block].op(site.op)?.kind {
        OpKind::Const(ConstTree::Scalar { bits, .. }) => u32::try_from(bits).ok(),
        _ => None,
    }
}

fn tail_slice_view_parts(
    table: &TypeTable,
    interns: Option<&Interns>,
    op: &OpKind,
    res_ty: TypeId,
) -> Option<(ValueId, ValueId)> {
    if let Some(parts) = super::slice_forward::slice_view_parts(table, interns, op, res_ty) {
        return Some(parts);
    }
    if let OpKind::Call {
        callee: RCallee::Runtime {
            member,
            sysroot: true,
        },
        semantic: CallSemantic::RawParts,
        args,
        ..
    } = op
    {
        if args.len() == 2
            && interns.is_some_and(|i| i.str(*member) == Some("slice_from_parts"))
            && super::slice_forward::slice_pointee_elem(table, res_ty).is_some()
        {
            return Some((args[0], args[1]));
        }
    }
    None
}

struct TailGuardCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    cfg: &'a Cfg,
    defs: &'a IndexVec<ValueId, Option<Site>>,
}

/// Checks whether a dominating `Assert` or `Switch` branch at `at_block` establishes
/// `step <= len_v` (or `step < len_v` / `step == len_v`) for some `len_v` in `len_aliases`.
fn guard_proves_step_le_len(
    cx: &TailGuardCx<'_>,
    at_block: RBlockId,
    step_val: Option<ValueId>,
    step_const: Option<u32>,
    len_aliases: &BTreeSet<ValueId>,
) -> bool {
    let TailGuardCx {
        func,
        table,
        cfg,
        defs,
    } = *cx;
    let step_p = step_val.map(|v| tail_peel_copy_move(func, defs, v));
    let matches_step = |v: ValueId| -> bool {
        let p = tail_peel_copy_move(func, defs, v);
        if step_p == Some(p) {
            return true;
        }
        step_const.is_some() && tail_const_u32(func, defs, p) == step_const
    };
    let matches_len = |v: ValueId| -> bool {
        let p = tail_peel_copy_move(func, defs, v);
        len_aliases.contains(&v) || len_aliases.contains(&p)
    };
    let cmp_proves = |cond: ValueId, expected: bool| -> bool {
        let cp = tail_peel_copy_move(func, defs, cond);
        let Some(site) = defs.get(cp).copied().flatten() else {
            return false;
        };
        let Some(OpKind::Binary { op, l, r, ty }) =
            func.blocks[site.block].op(site.op).map(|o| &o.kind)
        else {
            return false;
        };
        if !matches!(table.int_info(*ty), Some((false, _))) {
            return false;
        }
        match (*op, expected) {
            // `step <= len`, `step < len`, `step == len`, `!(step > len)`
            (BinaryOp::Le | BinaryOp::Lt | BinaryOp::Eq, true) | (BinaryOp::Gt, false)
                if matches_step(*l) && matches_len(*r) =>
            {
                true
            }
            // `len >= step`, `len > step`, `len == step`, `!(len < step)`
            (BinaryOp::Ge | BinaryOp::Gt | BinaryOp::Eq, true) | (BinaryOp::Lt, false)
                if matches_len(*l) && matches_step(*r) =>
            {
                true
            }
            // Constant `k >= 1`: `len > k - 1` or `!(len <= k - 1)` implies `k <= len`.
            (BinaryOp::Gt, true) | (BinaryOp::Le, false)
                if matches_len(*l)
                    && step_const.is_some_and(|k| {
                        k >= 1 && tail_const_u32(func, defs, *r) == Some(k - 1)
                    }) =>
            {
                true
            }
            (BinaryOp::Lt, true) | (BinaryOp::Ge, false)
                if matches_len(*r)
                    && step_const.is_some_and(|k| {
                        k >= 1 && tail_const_u32(func, defs, *l) == Some(k - 1)
                    }) =>
            {
                true
            }
            _ => false,
        }
    };

    let mut cur = Some(at_block);
    while let Some(b) = cur {
        for op in func.blocks[b].all_ops() {
            if let OpKind::Assert { cond, expected, .. } = &op.kind {
                if cmp_proves(*cond, *expected) {
                    return true;
                }
            }
        }
        if b.0 != 0 {
            if let [pred] = cfg.preds[b].as_slice() {
                if let RTerm::Switch {
                    scrut,
                    scrut_ty,
                    cases,
                    default,
                } = &func.blocks[*pred].term
                {
                    let is_bool = matches!(
                        table.get(table.peeled(*scrut_ty)).map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    );
                    let mut hit_case: Option<u128> = None;
                    let hit_default = default.block == b;
                    let mut multi = false;
                    for c in cases {
                        if c.target.block == b {
                            if hit_case.is_some() || hit_default {
                                multi = true;
                                break;
                            }
                            hit_case = Some(c.value);
                        }
                    }
                    if !multi {
                        let expected = match (hit_case, hit_default) {
                            (Some(0), false) => Some(false),
                            (Some(1), false) if is_bool => Some(true),
                            (None, true) if cases.iter().all(|c| c.value == 0) => Some(true),
                            (None, true)
                                if is_bool
                                    && !cases.is_empty()
                                    && cases.iter().all(|c| c.value == 1) =>
                            {
                                Some(false)
                            }
                            _ => None,
                        };
                        if let Some(exp) = expected {
                            if cmp_proves(*scrut, exp) {
                                return true;
                            }
                        }
                        // Direct integer `Switch` on `len` itself: case `v >= k` proves `k <= len`.
                        if let (Some(k), Some(c_val)) = (step_const, hit_case) {
                            if matches_len(*scrut) && c_val >= u128::from(k) {
                                return true;
                            }
                        }
                        if let (Some(1), true) = (step_const, hit_default) {
                            if matches_len(*scrut) && cases.iter().any(|c| c.value == 0) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        cur = cfg.doms.idom[b];
    }
    false
}

/// Checks whether a `SubWithOverflow` result `pair_v` has its overflow flag (`Field(1)`) asserted
/// `false` in a block dominating `at_block`.
fn sub_overflow_asserted_false(
    func: &Func,
    cfg: &Cfg,
    defs: &IndexVec<ValueId, Option<Site>>,
    at_block: RBlockId,
    pair_v: ValueId,
) -> bool {
    let pair_p = tail_peel_copy_move(func, defs, pair_v);
    let mut cur = Some(at_block);
    while let Some(b) = cur {
        for op in func.blocks[b].all_ops() {
            if let OpKind::Assert {
                cond,
                expected: false,
                ..
            } = &op.kind
            {
                let cp = tail_peel_copy_move(func, defs, *cond);
                if let Some(site) = defs.get(cp).copied().flatten() {
                    if let Some(OpKind::Field {
                        base,
                        variant: None,
                        field: 1,
                    }) = func.blocks[site.block].op(site.op).map(|o| &o.kind)
                    {
                        if tail_peel_copy_move(func, defs, *base) == pair_p {
                            return true;
                        }
                    }
                }
            }
        }
        cur = cfg.doms.idom[b];
    }
    false
}

/// Checks whether `ep` (a `*const T` raw element pointer) only flows into raw-pointer reads,
/// offsets, and same-slice equality checks — never escaping into a `SliceView`, `Call`, `Cell`,
/// `Aggregate`, `StoreThrough`, `Return`, or `Throw`.
fn raw_elem_ptr_is_read_only_no_slice_view(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    def_use: &DefUse,
    seed: ValueId,
    skip_ops: &BTreeSet<(RBlockId, usize)>,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut work = vec![seed];
    while let Some(v) = work.pop() {
        if !visited.insert(v) {
            continue;
        }
        for (bid, blk) in func.blocks.iter_enumerated() {
            for (oi, op) in blk.all_ops().enumerate() {
                if skip_ops.contains(&(bid, oi)) {
                    continue;
                }
                if !op_uses_any(&op.kind, |u| u == v) {
                    continue;
                }
                let ok = match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        if let Some(res) = op.result {
                            work.push(res);
                        }
                        true
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::Subtype,
                        from,
                        to,
                        ..
                    } if is_lossless_ptr_cast(table, CastKind::PtrToPtr, *from, *to) => {
                        if let Some(res) = op.result {
                            work.push(res);
                        }
                        true
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    } if *l == v => {
                        if let Some(res) = op.result {
                            work.push(res);
                        }
                        true
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 2
                            && args[0] == v
                            && interns.is_some_and(|i| {
                                matches!(i.str(*name), Some("offset" | "arith_offset"))
                            }) =>
                    {
                        if let Some(res) = op.result {
                            work.push(res);
                        }
                        true
                    }
                    OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        ..
                    } => true,
                    OpKind::Deref(p) if *p == v => true,
                    OpKind::BorrowView {
                        root: Root::Value(p),
                        path,
                        mutable: false,
                    } if *p == v && matches!(path.as_slice(), [Proj::Deref]) => true,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => true,
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
            if matches!(&blk.term, RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) if *u == v) {
                return false;
            }
            if matches!(&blk.term, RTerm::Switch { scrut, .. } if *scrut == v) {
                return false;
            }
            for (target, args) in blk.term.edges() {
                for (pos, &arg) in args.iter().enumerate() {
                    if arg == v {
                        let Some(&param) = func.blocks[target].params.get(pos) else {
                            return false;
                        };
                        work.push(param);
                    }
                }
            }
        }
    }
    let _ = def_use;
    true
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass fail-closed loop-carried tail-subslice matcher auditing entry, backedges, aliases, raw pointers, and cold exits"
)]
fn find_tail_subslice_loop(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    protected_blocks: &BTreeSet<RBlockId>,
    protected_sources: &BTreeSet<ValueId>,
    skipped: &BTreeSet<(RBlockId, usize)>,
) -> Option<TailSubsliceMatch> {
    let usize_ty = find_usize_type(func, table, interns)?;
    let def_use = DefUse::of(func);
    let defs = definitions(&def_use);
    let cfg = Cfg::of(func);
    let doms = &cfg.doms;

    let value_def_block = |v: ValueId| -> Option<RBlockId> {
        if let Some((b, oi)) = def_use.def_site(v) {
            if func.blocks[b].is_invoke_op(oi) {
                if let RTerm::Invoke { normal, .. } = &func.blocks[b].term {
                    return Some(normal.block);
                }
            }
            return Some(b);
        }
        def_use.param_site(v).map(|(b, _)| b)
    };

    for header_idx in 1..func.blocks.len() {
        let header = RBlockId(header_idx as u32);
        if !doms.is_reachable(header) || protected_blocks.contains(&header) {
            continue;
        }
        let header_blk = &func.blocks[header];
        if header_blk.params.is_empty() {
            continue;
        }
        let scc = cfg.natural_loop(header);
        if scc.is_empty()
            || !scc.iter().all(|&b| doms.dominates(header, b))
            || scc.iter().any(|b| protected_blocks.contains(b))
        {
            continue;
        }

        // Gather every incoming edge to `header` preserving edge ordinal per predecessor.
        let mut outside_edges: Vec<(RBlockId, usize, &[ValueId])> = Vec::new();
        let mut backedges: Vec<(RBlockId, usize, &[ValueId])> = Vec::new();
        let mut edges_valid = true;
        for &pred in &cfg.preds[header] {
            if !doms.is_reachable(pred) {
                continue;
            }
            for (edge_idx, (target, args)) in func.blocks[pred].term.edges().into_iter().enumerate()
            {
                if target != header {
                    continue;
                }
                if args.len() != header_blk.params.len() {
                    edges_valid = false;
                    break;
                }
                if doms.dominates(header, pred) {
                    backedges.push((pred, edge_idx, args));
                } else {
                    outside_edges.push((pred, edge_idx, args));
                }
            }
            if !edges_valid {
                break;
            }
        }
        if !edges_valid || outside_edges.is_empty() || backedges.is_empty() {
            continue;
        }

        'param_loop: for (p_idx, &slice_param) in header_blk.params.iter().enumerate() {
            if skipped.contains(&(header, p_idx)) || protected_sources.contains(&slice_param) {
                continue;
            }
            let sp_def = &func.values[slice_param];
            if sp_def.carrier != Carrier::Baseline {
                continue;
            }
            let slice_ref_ty = sp_def.ty;
            let Some((elem_ty, false)) = sized_non_zst_slice_element(table, slice_ref_ty) else {
                continue;
            };
            let Some(TypeKind::Reference {
                pointee: slice_ty,
                mutable: false,
            }) = table.get(slice_ref_ty).map(|d| &d.kind)
            else {
                continue;
            };
            let slice_ty = *slice_ty;

            // Every outside entry edge must agree on one dominating `base_slice` outside `scc`.
            let mut base_slice: Option<ValueId> = None;
            for &(_, _, args) in &outside_edges {
                let mut cur = args[p_idx];
                for _ in 0..8 {
                    let Some(site) = defs.get(cur).copied().flatten() else {
                        break;
                    };
                    if scc.contains(&site.block) {
                        break;
                    }
                    match func.blocks[site.block].op(site.op).map(|op| &op.kind) {
                        Some(OpKind::Copy(s) | OpKind::Move(s))
                            if func.values[*s].ty == slice_ref_ty
                                && value_def_block(*s).is_some_and(|b| {
                                    !scc.contains(&b) && doms.dominates(b, header)
                                }) =>
                        {
                            cur = *s;
                        }
                        _ => break,
                    }
                }
                if func.values[cur].ty != slice_ref_ty
                    || func.values[cur].carrier != Carrier::Baseline
                    || cur == slice_param
                {
                    continue 'param_loop;
                }
                let Some(def_b) = value_def_block(cur) else {
                    continue 'param_loop;
                };
                if scc.contains(&def_b) || !doms.dominates(def_b, header) {
                    continue 'param_loop;
                }
                match base_slice {
                    None => base_slice = Some(cur),
                    Some(prev) if prev == cur => {}
                    Some(_) => continue 'param_loop,
                }
            }
            let Some(base_slice) = base_slice else {
                continue;
            };

            // Determine exact insertion point for `base_len = PtrMetadata(base_slice)` outside `scc`.
            let (base_insert_block, base_insert_pos) =
                if let Some((b, oi)) = def_use.def_site(base_slice) {
                    if func.blocks[b].is_invoke_op(oi) {
                        let RTerm::Invoke { normal, .. } = &func.blocks[b].term else {
                            continue;
                        };
                        (normal.block, 0)
                    } else {
                        (b, oi + 1)
                    }
                } else if let Some((b, _)) = def_use.param_site(base_slice) {
                    (b, 0)
                } else {
                    continue;
                };
            if scc.contains(&base_insert_block) || !doms.dominates(base_insert_block, header) {
                continue;
            }

            // Collect `slice_aliases`, `len_aliases`, `ptr_metadata_ops`, `raw_slice_ptrs`, and `raw_elem_ptrs`.
            let mut slice_aliases: BTreeSet<ValueId> = BTreeSet::from([slice_param]);
            let mut ptr_metadata_ops: BTreeSet<ValueId> = BTreeSet::new();
            let mut len_aliases: BTreeSet<ValueId> = BTreeSet::new();
            let mut raw_slice_ptrs: BTreeSet<ValueId> = BTreeSet::new();
            let mut raw_elem_ptrs: BTreeSet<ValueId> = BTreeSet::new();

            loop {
                let prev_counts = (
                    slice_aliases.len(),
                    len_aliases.len(),
                    raw_slice_ptrs.len(),
                    raw_elem_ptrs.len(),
                );
                for &bid in &doms.rpo {
                    if !doms.dominates(header, bid) {
                        continue;
                    }
                    for op in func.blocks[bid].all_ops() {
                        let Some(res) = op.result else {
                            continue;
                        };
                        let rty = func.values[res].ty;
                        match &op.kind {
                            OpKind::Copy(s) | OpKind::Move(s) => {
                                if slice_aliases.contains(s)
                                    && rty == slice_ref_ty
                                    && func.values[res].carrier == Carrier::Baseline
                                {
                                    slice_aliases.insert(res);
                                }
                                if len_aliases.contains(s) && rty == usize_ty {
                                    len_aliases.insert(res);
                                }
                                if raw_slice_ptrs.contains(s) {
                                    raw_slice_ptrs.insert(res);
                                }
                                if raw_elem_ptrs.contains(s)
                                    && is_raw_ptr_to(table, rty, elem_ty, false)
                                {
                                    raw_elem_ptrs.insert(res);
                                }
                            }
                            OpKind::Cast {
                                kind: CastKind::Subtype,
                                v: s,
                                ..
                            } => {
                                if slice_aliases.contains(s)
                                    && rty == slice_ref_ty
                                    && func.values[res].carrier == Carrier::Baseline
                                {
                                    slice_aliases.insert(res);
                                }
                                if raw_slice_ptrs.contains(s) {
                                    raw_slice_ptrs.insert(res);
                                }
                                if raw_elem_ptrs.contains(s)
                                    && is_raw_ptr_to(table, rty, elem_ty, false)
                                {
                                    raw_elem_ptrs.insert(res);
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(s),
                                path,
                                mutable: false,
                            } if slice_aliases.contains(s)
                                && rty == slice_ref_ty
                                && func.values[res].carrier == Carrier::Baseline
                                && (path.is_empty()
                                    || matches!(path.as_slice(), [Proj::Deref])) =>
                            {
                                slice_aliases.insert(res);
                            }
                            OpKind::Unary {
                                op: UnaryOp::PtrMetadata,
                                v: s,
                                ..
                            } if slice_aliases.contains(s) && rty == usize_ty => {
                                ptr_metadata_ops.insert(res);
                                len_aliases.insert(res);
                            }
                            OpKind::RawView {
                                root: Root::Value(s),
                                path,
                                mutable: false,
                            } if slice_aliases.contains(s)
                                && (path.is_empty()
                                    || matches!(path.as_slice(), [Proj::Deref])) =>
                            {
                                raw_slice_ptrs.insert(res);
                            }
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                                v: s,
                                to,
                                ..
                            } if slice_aliases.contains(s) => {
                                if is_raw_ptr_to(table, *to, slice_ty, false) {
                                    raw_slice_ptrs.insert(res);
                                } else if is_raw_ptr_to(table, *to, elem_ty, false) {
                                    raw_elem_ptrs.insert(res);
                                }
                            }
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: rs,
                                to,
                                ..
                            } if raw_slice_ptrs.contains(rs)
                                && is_raw_ptr_to(table, *to, elem_ty, false) =>
                            {
                                raw_elem_ptrs.insert(res);
                            }
                            _ => {}
                        }
                    }
                }
                if (
                    slice_aliases.len(),
                    len_aliases.len(),
                    raw_slice_ptrs.len(),
                    raw_elem_ptrs.len(),
                ) == prev_counts
                {
                    break;
                }
            }

            // Match every backedge to `header`.
            let mut backedge_steps: BTreeMap<(RBlockId, usize), TailBackedgeStep> = BTreeMap::new();
            let mut any_advancing = false;
            let mut all_backedges_ok = true;
            let mut candidate_dead_backedge_vals: BTreeSet<ValueId> = BTreeSet::new();
            let mut candidate_dead_ptr_vals: BTreeSet<ValueId> = BTreeSet::new();

            for &(be, edge_idx, args) in &backedges {
                let arg = args[p_idx];
                let mut cur = arg;
                let mut wrapper_vals = Vec::new();
                for _ in 0..8 {
                    if slice_aliases.contains(&cur) {
                        break;
                    }
                    let Some(site) = defs.get(cur).copied().flatten() else {
                        break;
                    };
                    match func.blocks[site.block].op(site.op).map(|op| &op.kind) {
                        Some(
                            OpKind::Copy(s)
                            | OpKind::Move(s)
                            | OpKind::Cast {
                                kind: CastKind::Subtype,
                                v: s,
                                ..
                            },
                        ) => {
                            wrapper_vals.push(cur);
                            cur = *s;
                        }
                        Some(OpKind::BorrowView {
                            root: Root::Value(s),
                            path,
                            mutable: false,
                        }) if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) => {
                            wrapper_vals.push(cur);
                            cur = *s;
                        }
                        _ => break,
                    }
                }
                if slice_aliases.contains(&cur) {
                    backedge_steps.insert((be, edge_idx), TailBackedgeStep::Zero);
                    continue;
                }
                let Some(site) = defs.get(cur).copied().flatten() else {
                    all_backedges_ok = false;
                    break;
                };
                if !scc.contains(&site.block) {
                    all_backedges_ok = false;
                    break;
                }
                let Some(def_op) = func.blocks[site.block].op(site.op) else {
                    all_backedges_ok = false;
                    break;
                };
                if let Some((sv_ptr, sv_len)) =
                    tail_slice_view_parts(table, interns, &def_op.kind, func.values[cur].ty)
                {
                    // Trace `sv_ptr` to `Offset(p, step)` where `p in raw_elem_ptrs`.
                    let mut p_cur = sv_ptr;
                    let mut ptr_chain = Vec::new();
                    let mut matched_offset: Option<(ValueId, ValueId)> = None;
                    for _ in 0..8 {
                        let Some(psite) = defs.get(p_cur).copied().flatten() else {
                            break;
                        };
                        let Some(pop) = func.blocks[psite.block].op(psite.op) else {
                            break;
                        };
                        match &pop.kind {
                            OpKind::Copy(s)
                            | OpKind::Move(s)
                            | OpKind::Cast {
                                kind: CastKind::PtrToPtr | CastKind::Subtype,
                                v: s,
                                ..
                            } => {
                                ptr_chain.push(p_cur);
                                p_cur = *s;
                            }
                            OpKind::Binary {
                                op: BinaryOp::Offset,
                                l,
                                r,
                                ..
                            } if raw_elem_ptrs.contains(l) && func.values[*r].ty == usize_ty => {
                                ptr_chain.push(p_cur);
                                matched_offset = Some((*l, *r));
                                break;
                            }
                            OpKind::Intrinsic {
                                name, args: iargs, ..
                            } if iargs.len() == 2
                                && raw_elem_ptrs.contains(&iargs[0])
                                && func.values[iargs[1]].ty == usize_ty
                                && interns.is_some_and(|i| {
                                    matches!(i.str(*name), Some("offset" | "arith_offset"))
                                }) =>
                            {
                                ptr_chain.push(p_cur);
                                matched_offset = Some((iargs[0], iargs[1]));
                                break;
                            }
                            _ => break,
                        }
                    }
                    let Some((_, step)) = matched_offset else {
                        all_backedges_ok = false;
                        break;
                    };
                    // Ensure `step` dominates `be` and is not `be`'s Invoke result.
                    let step_ok_dom = value_def_block(step)
                        .is_some_and(|sb| doms.dominates(sb, be))
                        && !matches!(
                            &func.blocks[be].term,
                            RTerm::Invoke { op, .. } if op.result == Some(step)
                        );
                    if !step_ok_dom {
                        all_backedges_ok = false;
                        break;
                    }
                    // Verify `sv_len == cur_len - step` with non-underflow certified at `be`.
                    let len_p = tail_peel_copy_move(func, &defs, sv_len);
                    let Some(lsite) = defs.get(len_p).copied().flatten() else {
                        all_backedges_ok = false;
                        break;
                    };
                    let step_p = tail_peel_copy_move(func, &defs, step);
                    let len_ok = match func.blocks[lsite.block].op(lsite.op).map(|o| &o.kind) {
                        Some(OpKind::Binary {
                            op: BinaryOp::SubUnchecked,
                            l,
                            r,
                            ty,
                        }) if *ty == usize_ty
                            && len_aliases.contains(&tail_peel_copy_move(func, &defs, *l))
                            && tail_peel_copy_move(func, &defs, *r) == step_p =>
                        {
                            true
                        }
                        Some(OpKind::Intrinsic { name, args, .. })
                            if args.len() == 2
                                && func.values[len_p].ty == usize_ty
                                && len_aliases
                                    .contains(&tail_peel_copy_move(func, &defs, args[0]))
                                && tail_peel_copy_move(func, &defs, args[1]) == step_p =>
                        {
                            match interns.and_then(|i| i.str(*name)) {
                                Some("unchecked_sub") => true,
                                Some("wrapping_sub") => guard_proves_step_le_len(
                                    &TailGuardCx {
                                        func,
                                        table,
                                        cfg: &cfg,
                                        defs: &defs,
                                    },
                                    be,
                                    Some(step),
                                    tail_const_u32(func, &defs, step),
                                    &len_aliases,
                                ),
                                _ => false,
                            }
                        }
                        Some(OpKind::Binary {
                            op: BinaryOp::Sub,
                            l,
                            r,
                            ty,
                        }) if *ty == usize_ty
                            && len_aliases.contains(l)
                            && tail_peel_copy_move(func, &defs, *r) == step_p =>
                        {
                            let guard_cx = TailGuardCx {
                                func,
                                table,
                                cfg: &cfg,
                                defs: &defs,
                            };
                            guard_proves_step_le_len(
                                &guard_cx,
                                be,
                                Some(step),
                                tail_const_u32(func, &defs, step),
                                &len_aliases,
                            )
                        }
                        Some(OpKind::Field {
                            base,
                            variant: None,
                            field: 0,
                        }) => {
                            let bp = tail_peel_copy_move(func, &defs, *base);
                            defs.get(bp).copied().flatten().is_some_and(|bs| {
                                matches!(
                                    func.blocks[bs.block].op(bs.op).map(|o| &o.kind),
                                    Some(OpKind::Binary {
                                        op: BinaryOp::SubWithOverflow,
                                        l,
                                        r,
                                        ty,
                                    }) if *ty == usize_ty
                                        && len_aliases.contains(l)
                                        && tail_peel_copy_move(func, &defs, *r) == step_p
                                        && (sub_overflow_asserted_false(func, &cfg, &defs, be, bp)
                                            || guard_proves_step_le_len(
                                                &TailGuardCx {
                                                    func,
                                                    table,
                                                    cfg: &cfg,
                                                    defs: &defs,
                                                },
                                                be,
                                                Some(step),
                                                tail_const_u32(func, &defs, step),
                                                &len_aliases,
                                            ))
                                )
                            })
                        }
                        _ => false,
                    };
                    if !len_ok {
                        all_backedges_ok = false;
                        break;
                    }
                    any_advancing = true;
                    candidate_dead_backedge_vals.insert(cur);
                    candidate_dead_backedge_vals.extend(wrapper_vals.iter().copied());
                    candidate_dead_ptr_vals.extend(ptr_chain);
                    backedge_steps.insert((be, edge_idx), TailBackedgeStep::Dynamic { step });
                } else if let OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable: false,
                } = &def_op.kind
                {
                    if slice_aliases.contains(v) {
                        if let [Proj::Deref, Proj::Subslice {
                            from,
                            to: 0,
                            from_end: true,
                        }] = path.as_slice()
                        {
                            let Ok(k) = u32::try_from(*from) else {
                                all_backedges_ok = false;
                                break;
                            };
                            if k > 0
                                && !guard_proves_step_le_len(
                                    &TailGuardCx {
                                        func,
                                        table,
                                        cfg: &cfg,
                                        defs: &defs,
                                    },
                                    be,
                                    None,
                                    Some(k),
                                    &len_aliases,
                                )
                            {
                                all_backedges_ok = false;
                                break;
                            }
                            any_advancing = true;
                            candidate_dead_backedge_vals.insert(cur);
                            candidate_dead_backedge_vals.extend(wrapper_vals.iter().copied());
                            backedge_steps
                                .insert((be, edge_idx), TailBackedgeStep::Const { step: k });
                        } else {
                            all_backedges_ok = false;
                            break;
                        }
                    } else {
                        all_backedges_ok = false;
                        break;
                    }
                } else {
                    all_backedges_ok = false;
                    break;
                }
            }
            if !all_backedges_ok || !any_advancing {
                continue;
            }

            // Confirm `candidate_dead_backedge_vals` ONLY feed backedges to `header[p_idx]`.
            let mut dead_backedge_ok = true;
            for (bid, blk) in func.blocks.iter_enumerated() {
                for op in blk.all_ops() {
                    if op
                        .result
                        .is_some_and(|r| candidate_dead_backedge_vals.contains(&r))
                    {
                        continue;
                    }
                    if matches!(
                        op.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                    ) {
                        continue;
                    }
                    if op_uses_any(&op.kind, |u| candidate_dead_backedge_vals.contains(&u)) {
                        dead_backedge_ok = false;
                        break;
                    }
                }
                if !dead_backedge_ok {
                    break;
                }
                if matches!(
                    &blk.term,
                    RTerm::Switch { scrut, .. }
                        | RTerm::Return(Some(scrut))
                        | RTerm::Throw(Some(scrut))
                        if candidate_dead_backedge_vals.contains(scrut)
                ) {
                    dead_backedge_ok = false;
                    break;
                }
                for (edge_idx, (target, args)) in blk.term.edges().into_iter().enumerate() {
                    for (pos, &a) in args.iter().enumerate() {
                        if candidate_dead_backedge_vals.contains(&a)
                            && !(target == header
                                && pos == p_idx
                                && backedge_steps.contains_key(&(bid, edge_idx)))
                        {
                            dead_backedge_ok = false;
                            break;
                        }
                    }
                    if !dead_backedge_ok {
                        break;
                    }
                }
                if !dead_backedge_ok {
                    break;
                }
            }
            if !dead_backedge_ok {
                continue;
            }

            // Restrict `dead_ptr_vals` to pointer ops whose ONLY uses are inside
            // `candidate_dead_backedge_vals`, `dead_ptr_vals`, or no-op `Drop(None)`.
            let mut dead_ptr_vals = candidate_dead_ptr_vals;
            loop {
                let before = dead_ptr_vals.len();
                let prev_dead_ptr_vals = dead_ptr_vals.clone();
                dead_ptr_vals.retain(|&pv| {
                    for blk in &func.blocks {
                        for op in blk.all_ops() {
                            if op.result.is_some_and(|r| {
                                candidate_dead_backedge_vals.contains(&r)
                                    || prev_dead_ptr_vals.contains(&r)
                            }) || matches!(
                                op.kind,
                                OpKind::Drop {
                                    glue: DropGlue::None,
                                    ..
                                }
                            ) {
                                continue;
                            }
                            if op_uses_any(&op.kind, |u| u == pv) {
                                return false;
                            }
                        }
                        if term_uses_any(&blk.term, |u| u == pv) {
                            return false;
                        }
                    }
                    true
                });
                if dead_ptr_vals.len() == before {
                    break;
                }
            }

            // Audit EVERY use of `slice_aliases`.
            let mut index_rewrites: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
            let mut cold_mat_blocks: BTreeSet<RBlockId> = BTreeSet::new();
            let mut cold_exit_edges: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
            let mut slice_uses_ok = true;

            for (bid, blk) in func.blocks.iter_enumerated() {
                let in_scc = scc.contains(&bid);
                for (oi, op) in blk.all_ops().enumerate() {
                    if op.result.is_some_and(|r| {
                        slice_aliases.contains(&r)
                            || ptr_metadata_ops.contains(&r)
                            || raw_slice_ptrs.contains(&r)
                            || raw_elem_ptrs.contains(&r)
                            || candidate_dead_backedge_vals.contains(&r)
                    }) || matches!(
                        op.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                    ) {
                        continue;
                    }
                    if !op_uses_any(&op.kind, |u| slice_aliases.contains(&u)) {
                        continue;
                    }
                    // Allow indexed reads (`&s[i]` / `&s[const_i]`) inside `scc` (and outside!).
                    let is_safe_index = match &op.kind {
                        OpKind::BorrowView {
                            root: Root::Value(v),
                            path,
                            mutable: false,
                        }
                        | OpKind::RawView {
                            root: Root::Value(v),
                            path,
                            mutable: false,
                        } if slice_aliases.contains(v) => match path.as_slice() {
                            [Proj::Deref, Proj::Index(idx), ..] => {
                                func.values[*idx].ty == usize_ty && !blk.is_invoke_op(oi)
                            }
                            [Proj::Deref, Proj::ConstantIndex {
                                offset,
                                from_end: false,
                                ..
                            }, ..] => *offset <= u64::from(u32::MAX) && !blk.is_invoke_op(oi),
                            _ => false,
                        },
                        _ => false,
                    };
                    if is_safe_index {
                        index_rewrites.insert((bid, oi));
                        continue;
                    }
                    if in_scc {
                        slice_uses_ok = false;
                        break;
                    }
                    if !doms.dominates(header, bid) {
                        slice_uses_ok = false;
                        break;
                    }
                    cold_mat_blocks.insert(bid);
                }
                if !slice_uses_ok {
                    break;
                }
                // Check terminator uses of `slice_aliases`.
                let non_edge_use = match &blk.term {
                    RTerm::Switch { scrut, .. } => Some(*scrut),
                    RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => Some(*v),
                    _ => None,
                };
                if non_edge_use.is_some_and(|u| slice_aliases.contains(&u)) {
                    if in_scc || !doms.dominates(header, bid) {
                        slice_uses_ok = false;
                        break;
                    }
                    cold_mat_blocks.insert(bid);
                }
                for (edge_idx, (target, args)) in blk.term.edges().into_iter().enumerate() {
                    let uses_alias = args.iter().enumerate().any(|(pos, &a)| {
                        slice_aliases.contains(&a)
                            && !(in_scc
                                && target == header
                                && pos == p_idx
                                && backedge_steps.contains_key(&(bid, edge_idx)))
                    });
                    if !uses_alias {
                        continue;
                    }
                    if in_scc {
                        if scc.contains(&target) {
                            slice_uses_ok = false;
                            break;
                        }
                        // Cold exit edge out of `scc` (cannot split an `Invoke` unwind edge cleanly).
                        if matches!(
                            &blk.term,
                            RTerm::Invoke { unwind, .. } if unwind.block == target
                        ) {
                            slice_uses_ok = false;
                            break;
                        }
                        cold_exit_edges.insert((bid, edge_idx));
                    } else {
                        if !doms.dominates(header, bid) {
                            slice_uses_ok = false;
                            break;
                        }
                        cold_mat_blocks.insert(bid);
                    }
                }
                if !slice_uses_ok {
                    break;
                }
            }
            if !slice_uses_ok {
                continue;
            }

            // Audit EVERY use of `raw_slice_ptrs` and `raw_elem_ptrs`.
            let mut raw_ok = true;
            for blk in &func.blocks {
                for op in blk.all_ops() {
                    if op
                        .result
                        .is_some_and(|r| raw_slice_ptrs.contains(&r) || raw_elem_ptrs.contains(&r))
                        || matches!(
                            op.kind,
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            }
                        )
                    {
                        continue;
                    }
                    if op_uses_any(&op.kind, |u| raw_slice_ptrs.contains(&u)) {
                        raw_ok = false;
                        break;
                    }
                }
                if !raw_ok || term_uses_any(&blk.term, |u| raw_slice_ptrs.contains(&u)) {
                    raw_ok = false;
                    break;
                }
            }
            if !raw_ok {
                continue;
            }

            // Classify cold `SliceView` ops using `raw_elem_ptrs` (with optional single `Offset(ep, k)`)
            // vs live read-only raw-pointer uses (e.g. an inner raw-pointer loop).
            let mut cold_slice_view_rewrites: BTreeMap<(RBlockId, usize), Option<ValueId>> =
                BTreeMap::new();
            let mut cold_offset_dead: BTreeSet<ValueId> = BTreeSet::new();
            let mut accounted_ep_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
            for (bid, blk) in func.blocks.iter_enumerated() {
                for (oi, op) in blk.all_ops().enumerate() {
                    if op.result.is_some_and(|r| {
                        raw_elem_ptrs.contains(&r)
                            || dead_ptr_vals.contains(&r)
                            || candidate_dead_backedge_vals.contains(&r)
                    }) {
                        accounted_ep_ops.insert((bid, oi));
                        continue;
                    }
                    let Some(res) = op.result else {
                        continue;
                    };
                    if let Some((sv_ptr, _)) =
                        tail_slice_view_parts(table, interns, &op.kind, func.values[res].ty)
                    {
                        let mut p_cur = sv_ptr;
                        let mut local_off: Option<ValueId> = None;
                        let mut local_dead = Vec::new();
                        let mut hits_ep = false;
                        for _ in 0..8 {
                            if raw_elem_ptrs.contains(&p_cur) {
                                hits_ep = true;
                                break;
                            }
                            let Some(psite) = defs.get(p_cur).copied().flatten() else {
                                break;
                            };
                            let Some(pop) = func.blocks[psite.block].op(psite.op) else {
                                break;
                            };
                            match &pop.kind {
                                OpKind::Copy(s)
                                | OpKind::Move(s)
                                | OpKind::Cast {
                                    kind: CastKind::PtrToPtr | CastKind::Subtype,
                                    v: s,
                                    ..
                                } => {
                                    local_dead.push(p_cur);
                                    p_cur = *s;
                                }
                                OpKind::Binary {
                                    op: BinaryOp::Offset,
                                    l,
                                    r,
                                    ..
                                } if local_off.is_none() && func.values[*r].ty == usize_ty => {
                                    local_dead.push(p_cur);
                                    local_off = Some(*r);
                                    p_cur = *l;
                                }
                                OpKind::Intrinsic {
                                    name, args: iargs, ..
                                } if local_off.is_none()
                                    && iargs.len() == 2
                                    && func.values[iargs[1]].ty == usize_ty
                                    && interns.is_some_and(|i| {
                                        matches!(i.str(*name), Some("offset" | "arith_offset"))
                                    }) =>
                                {
                                    local_dead.push(p_cur);
                                    local_off = Some(iargs[1]);
                                    p_cur = iargs[0];
                                }
                                _ => break,
                            }
                        }
                        if hits_ep {
                            if scc.contains(&bid)
                                || !doms.dominates(header, bid)
                                || blk.is_invoke_op(oi)
                            {
                                raw_ok = false;
                                break;
                            }
                            if let Some(k) = local_off {
                                if !value_def_block(k).is_some_and(|kb| doms.dominates(kb, bid)) {
                                    raw_ok = false;
                                    break;
                                }
                            }
                            cold_slice_view_rewrites.insert((bid, oi), local_off);
                            accounted_ep_ops.insert((bid, oi));
                            for dv in local_dead {
                                if let Some(ds) = defs.get(dv).copied().flatten() {
                                    accounted_ep_ops.insert((ds.block, ds.op));
                                }
                                cold_offset_dead.insert(dv);
                            }
                        }
                    }
                }
                if !raw_ok {
                    break;
                }
            }
            if !raw_ok {
                continue;
            }
            // Only drop `cold_offset_dead` entries that truly have no other users.
            dead_ptr_vals.extend(cold_offset_dead);
            loop {
                let before = dead_ptr_vals.len();
                let prev_dead_ptr_vals = dead_ptr_vals.clone();
                dead_ptr_vals.retain(|&pv| {
                    for (bid, blk) in func.blocks.iter_enumerated() {
                        for (oi, op) in blk.all_ops().enumerate() {
                            if op.result.is_some_and(|r| {
                                candidate_dead_backedge_vals.contains(&r)
                                    || prev_dead_ptr_vals.contains(&r)
                            }) || cold_slice_view_rewrites.contains_key(&(bid, oi))
                                || matches!(
                                    op.kind,
                                    OpKind::Drop {
                                        glue: DropGlue::None,
                                        ..
                                    }
                                )
                            {
                                continue;
                            }
                            if op_uses_any(&op.kind, |u| u == pv) {
                                return false;
                            }
                        }
                        if term_uses_any(&blk.term, |u| u == pv) {
                            return false;
                        }
                    }
                    true
                });
                if dead_ptr_vals.len() == before {
                    break;
                }
            }

            // Check whether any `ep in raw_elem_ptrs` still has surviving non-SliceView uses.
            let mut live_elem_ptr_defs: BTreeSet<ValueId> = BTreeSet::new();
            let mut needs_live_elem_ptr = false;
            for &ep in &raw_elem_ptrs {
                let mut used_outside_accounted = false;
                for (bid, blk) in func.blocks.iter_enumerated() {
                    for (oi, op) in blk.all_ops().enumerate() {
                        if accounted_ep_ops.contains(&(bid, oi))
                            || matches!(
                                op.kind,
                                OpKind::Drop {
                                    glue: DropGlue::None,
                                    ..
                                }
                            )
                        {
                            continue;
                        }
                        if op_uses_any(&op.kind, |u| u == ep) {
                            used_outside_accounted = true;
                            break;
                        }
                    }
                    if used_outside_accounted || term_uses_any(&blk.term, |u| u == ep) {
                        used_outside_accounted = true;
                        break;
                    }
                }
                if used_outside_accounted {
                    if !raw_elem_ptr_is_read_only_no_slice_view(
                        func,
                        table,
                        interns,
                        &def_use,
                        ep,
                        &accounted_ep_ops,
                    ) {
                        raw_ok = false;
                        break;
                    }
                    needs_live_elem_ptr = true;
                    live_elem_ptr_defs.insert(ep);
                }
            }
            if !raw_ok {
                continue;
            }
            // If a live `ep` copies another `ep2 in raw_elem_ptrs`, keep `ep2` live too so no
            // surviving `Copy`/`Cast` references a deleted `raw_elem_ptr`.
            if needs_live_elem_ptr {
                loop {
                    let before = live_elem_ptr_defs.len();
                    let cur_live: Vec<ValueId> = live_elem_ptr_defs.iter().copied().collect();
                    for ep in cur_live {
                        if let Some(site) = defs.get(ep).copied().flatten() {
                            if let Some(op) = func.blocks[site.block].op(site.op) {
                                op.kind.for_each_use(|u| {
                                    if raw_elem_ptrs.contains(&u) {
                                        live_elem_ptr_defs.insert(u);
                                    }
                                });
                            }
                        }
                    }
                    if live_elem_ptr_defs.len() == before {
                        break;
                    }
                }
            }

            let needs_ptr_types = !cold_mat_blocks.is_empty()
                || !cold_exit_edges.is_empty()
                || !cold_slice_view_rewrites.is_empty()
                || needs_live_elem_ptr;
            let raw_slice_ty = raw_slice_ptrs
                .iter()
                .next()
                .map(|&v| func.values[v].ty)
                .or_else(|| find_raw_ptr_type(table, slice_ty, false));
            let elem_ptr_ty = raw_elem_ptrs
                .iter()
                .next()
                .map(|&v| func.values[v].ty)
                .or_else(|| find_raw_ptr_type(table, elem_ty, false));
            if needs_ptr_types && (raw_slice_ty.is_none() || elem_ptr_ty.is_none()) {
                continue;
            }

            return Some(TailSubsliceMatch {
                header,
                p_idx,
                slice_param,
                slice_ref_ty,
                usize_ty,
                raw_slice_ty,
                elem_ptr_ty,
                base_slice,
                base_insert_block,
                base_insert_pos,
                origin: sp_def.origin,
                slice_aliases,
                ptr_metadata_ops,
                raw_slice_ptrs,
                raw_elem_ptrs,
                live_elem_ptr_defs,
                dead_ptr_vals,
                dead_backedge_vals: candidate_dead_backedge_vals,
                backedge_steps,
                index_rewrites,
                cold_mat_blocks,
                cold_exit_edges,
                cold_slice_view_rewrites,
                needs_live_elem_ptr,
            });
        }
    }
    None
}

#[expect(
    clippy::too_many_lines,
    reason = "applies SSA tail-subslice cursor rewrite across entry, header, backedges, indexed reads, and lazy cold exit materializations"
)]
fn apply_tail_subslice_loop(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    plan: TailSubsliceMatch,
) {
    let origin = plan.origin;
    let usize_ty = plan.usize_ty;

    // Pre-snapshot constant `0` flags on indexed ops BEFORE we mutate block indices.
    let def_use_snap = DefUse::of(func);
    let defs_snap = definitions(&def_use_snap);
    let mut index_op_is_zero: BTreeMap<(RBlockId, usize), bool> = BTreeMap::new();
    for &(bid, oi) in &plan.index_rewrites {
        if let Some(op) = func.blocks[bid].plain_ops.get(oi) {
            let is_zero = match &op.kind {
                OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                    match path.as_slice() {
                        [Proj::Deref, Proj::Index(idx), ..] => {
                            tail_const_u32(func, &defs_snap, *idx) == Some(0)
                        }
                        [Proj::Deref, Proj::ConstantIndex { offset: 0, .. }, ..] => true,
                        _ => false,
                    }
                }
                _ => false,
            };
            index_op_is_zero.insert((bid, oi), is_zero);
        }
    }

    // 1. Allocate new SSA cursor values.
    let zero = fresh_with_type(func, usize_ty, origin);
    let base_len = fresh_with_type(func, usize_ty, origin);
    let pos = fresh_with_type(func, usize_ty, origin);
    let cur_len = fresh_with_type(func, usize_ty, origin);

    let live_ptr_info = if plan.needs_live_elem_ptr {
        let raw_slice_ty = plan.raw_slice_ty.expect("checked raw_slice_ty");
        let elem_ptr_ty = plan.elem_ptr_ty.expect("checked elem_ptr_ty");
        let base_raw = fresh_with_type(func, raw_slice_ty, origin);
        let base_ptr = fresh_with_type(func, elem_ptr_ty, origin);
        let cur_ptr = fresh_with_type(func, elem_ptr_ty, origin);
        Some((raw_slice_ty, elem_ptr_ty, base_raw, base_ptr, cur_ptr))
    } else {
        None
    };

    // 2. Replace `header.params[p_idx]` with `pos`.
    func.blocks[plan.header].params[plan.p_idx] = pos;

    // 3. Rewrite existing `PtrMetadata` ops, `index_rewrites`, `cold_slice_view_rewrites`, and
    //    `live_elem_ptr_defs` BEFORE inserting ops at the front of blocks (so original op indices match).
    let mut deleted_vals: BTreeSet<ValueId> = BTreeSet::new();
    for &v in &plan.slice_aliases {
        if v != plan.slice_param {
            deleted_vals.insert(v);
        }
    }
    deleted_vals.extend(plan.raw_slice_ptrs.iter().copied());
    for &ep in &plan.raw_elem_ptrs {
        if !plan.live_elem_ptr_defs.contains(&ep) {
            deleted_vals.insert(ep);
        }
    }
    deleted_vals.extend(plan.dead_ptr_vals.iter().copied());
    deleted_vals.extend(plan.dead_backedge_vals.iter().copied());

    // Track `slice_param` itself as replaced too (for deleting no-op drops).
    let mut removed_for_drop = deleted_vals.clone();
    removed_for_drop.insert(plan.slice_param);

    let block_count = func.blocks.len();
    for bi in 0..block_count {
        let bid = RBlockId(bi as u32);
        let old_ops = std::mem::take(&mut func.blocks[bid].plain_ops);
        let mut new_ops = Vec::with_capacity(old_ops.len() + 4);
        for (oi, mut op) in old_ops.into_iter().enumerate() {
            if let Some(res) = op.result {
                if deleted_vals.contains(&res) {
                    continue;
                }
                if plan.ptr_metadata_ops.contains(&res) {
                    op.kind = OpKind::Copy(cur_len);
                    new_ops.push(op);
                    continue;
                }
                if plan.live_elem_ptr_defs.contains(&res) {
                    if let Some((_, _, _, _, cur_ptr)) = live_ptr_info {
                        // Only rewrite the root `Cast(PtrToPtr, raw_slice_ptr)` defs to `Copy(cur_ptr)`;
                        // copies/casts of another live `ep` continue referencing their live source.
                        if op_uses_any(&op.kind, |u| {
                            plan.raw_slice_ptrs.contains(&u) || plan.slice_aliases.contains(&u)
                        }) {
                            op.kind = OpKind::Copy(cur_ptr);
                        }
                    }
                    new_ops.push(op);
                    continue;
                }
            }
            if matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
            ) && op_uses_any(&op.kind, |u| removed_for_drop.contains(&u))
            {
                continue;
            }
            if plan.index_rewrites.contains(&(bid, oi)) {
                let is_zero = index_op_is_zero.get(&(bid, oi)).copied().unwrap_or(false);
                match &mut op.kind {
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        *root = Root::Value(plan.base_slice);
                        match path[1] {
                            Proj::Index(idx) => {
                                let new_idx = if is_zero {
                                    pos
                                } else {
                                    let adj = fresh_with_type(func, usize_ty, op.origin);
                                    new_ops.push(Op {
                                        result: Some(adj),
                                        origin: op.origin,
                                        kind: OpKind::Binary {
                                            op: BinaryOp::Add,
                                            l: pos,
                                            r: idx,
                                            ty: usize_ty,
                                        },
                                    });
                                    adj
                                };
                                path[1] = Proj::Index(new_idx);
                            }
                            Proj::ConstantIndex { offset, .. } => {
                                let new_idx = if is_zero {
                                    pos
                                } else {
                                    let c_off = fresh_with_type(func, usize_ty, op.origin);
                                    new_ops.push(Op {
                                        result: Some(c_off),
                                        origin: op.origin,
                                        kind: OpKind::Const(ConstTree::Scalar {
                                            bits: u128::from(offset),
                                            width: IntWidth::W32,
                                        }),
                                    });
                                    let adj = fresh_with_type(func, usize_ty, op.origin);
                                    new_ops.push(Op {
                                        result: Some(adj),
                                        origin: op.origin,
                                        kind: OpKind::Binary {
                                            op: BinaryOp::Add,
                                            l: pos,
                                            r: c_off,
                                            ty: usize_ty,
                                        },
                                    });
                                    adj
                                };
                                path[1] = Proj::Index(new_idx);
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
                new_ops.push(op);
                continue;
            }
            if let Some(&opt_k) = plan.cold_slice_view_rewrites.get(&(bid, oi)) {
                let raw_slice_ty = plan.raw_slice_ty.expect("checked raw_slice_ty");
                let elem_ptr_ty = plan.elem_ptr_ty.expect("checked elem_ptr_ty");
                let eff_off = match opt_k {
                    None => pos,
                    Some(k) => {
                        let sum = fresh_with_type(func, usize_ty, op.origin);
                        new_ops.push(Op {
                            result: Some(sum),
                            origin: op.origin,
                            kind: OpKind::Binary {
                                op: BinaryOp::Add,
                                l: pos,
                                r: k,
                                ty: usize_ty,
                            },
                        });
                        sum
                    }
                };
                let c_raw = fresh_with_type(func, raw_slice_ty, op.origin);
                new_ops.push(Op {
                    result: Some(c_raw),
                    origin: op.origin,
                    kind: OpKind::RawView {
                        root: Root::Value(plan.base_slice),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                });
                let c_ptr = fresh_with_type(func, elem_ptr_ty, op.origin);
                new_ops.push(Op {
                    result: Some(c_ptr),
                    origin: op.origin,
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: c_raw,
                        from: raw_slice_ty,
                        to: elem_ptr_ty,
                    },
                });
                let c_off = fresh_with_type(func, elem_ptr_ty, op.origin);
                new_ops.push(Op {
                    result: Some(c_off),
                    origin: op.origin,
                    kind: OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: c_ptr,
                        r: eff_off,
                        ty: elem_ptr_ty,
                    },
                });
                match &mut op.kind {
                    OpKind::SliceView { ptr, .. } => *ptr = c_off,
                    OpKind::Intrinsic { args, .. } | OpKind::Call { args, .. }
                        if args.len() == 2 =>
                    {
                        args[0] = c_off;
                    }
                    _ => {}
                }
                new_ops.push(op);
                continue;
            }
            new_ops.push(op);
        }
        func.blocks[bid].plain_ops = new_ops;
    }

    // 4. Materialize `s_mat` lazily in each cold exit block outside `scc`.
    let emit_mat_ops = |func: &mut Func, origin: OriginId| -> (Vec<Op>, ValueId) {
        let raw_slice_ty = plan.raw_slice_ty.expect("checked raw_slice_ty");
        let elem_ptr_ty = plan.elem_ptr_ty.expect("checked elem_ptr_ty");
        let m_raw = fresh_with_type(func, raw_slice_ty, origin);
        let m_ptr = fresh_with_type(func, elem_ptr_ty, origin);
        let m_off = fresh_with_type(func, elem_ptr_ty, origin);
        let s_mat = fresh_with_type(func, plan.slice_ref_ty, origin);
        let ops = vec![
            Op {
                result: Some(m_raw),
                origin,
                kind: OpKind::RawView {
                    root: Root::Value(plan.base_slice),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
            },
            Op {
                result: Some(m_ptr),
                origin,
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: m_raw,
                    from: raw_slice_ty,
                    to: elem_ptr_ty,
                },
            },
            Op {
                result: Some(m_off),
                origin,
                kind: OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: m_ptr,
                    r: pos,
                    ty: elem_ptr_ty,
                },
            },
            Op {
                result: Some(s_mat),
                origin,
                kind: OpKind::SliceView {
                    ptr: m_off,
                    len: cur_len,
                },
            },
        ];
        (ops, s_mat)
    };

    for &cold_blk in &plan.cold_mat_blocks {
        let (mut mat_ops, s_mat) = emit_mat_ops(func, origin);
        func.blocks[cold_blk].visit_values_mut(|v| {
            if plan.slice_aliases.contains(v) {
                *v = s_mat;
            }
        });
        let rest = std::mem::take(&mut func.blocks[cold_blk].plain_ops);
        mat_ops.extend(rest);
        func.blocks[cold_blk].plain_ops = mat_ops;
    }

    // 5. Split any cold exit edge out of `scc` that forwards `slice_aliases` to an outside merge block.
    for &(pred_blk, target_edge_idx) in &plan.cold_exit_edges {
        let (mat_ops, s_mat) = emit_mat_ops(func, origin);
        let split_blk = RBlockId(func.blocks.len() as u32);
        let mut orig_target: Option<BlockTarget> = None;
        let mut cur_idx = 0usize;
        match &mut func.blocks[pred_blk].term {
            RTerm::Goto(t) => {
                if cur_idx == target_edge_idx {
                    orig_target = Some(std::mem::replace(t, BlockTarget::bare(split_blk)));
                }
            }
            RTerm::Switch { cases, default, .. } => {
                for c in cases {
                    if cur_idx == target_edge_idx {
                        orig_target = Some(std::mem::replace(
                            &mut c.target,
                            BlockTarget::bare(split_blk),
                        ));
                        break;
                    }
                    cur_idx += 1;
                }
                if orig_target.is_none() && cur_idx == target_edge_idx {
                    orig_target = Some(std::mem::replace(default, BlockTarget::bare(split_blk)));
                }
            }
            RTerm::Invoke { normal, .. } => {
                if cur_idx == target_edge_idx {
                    orig_target = Some(std::mem::replace(normal, BlockTarget::bare(split_blk)));
                }
            }
            RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
        }
        if let Some(mut tgt) = orig_target {
            for a in &mut tgt.args {
                if plan.slice_aliases.contains(a) {
                    *a = s_mat;
                }
            }
            func.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: mat_ops,
                term: RTerm::Goto(tgt),
            });
        }
    }

    // 6. Rewrite every incoming edge to `plan.header`: outside entry edges get `zero`, backedges
    //    get `pos` or `pos + step`.
    for bi in 0..block_count {
        let bid = RBlockId(bi as u32);
        // First collect any backedge increments needed in `bid`.
        let header_edge_indices: Vec<usize> = func.blocks[bid]
            .term
            .edges()
            .into_iter()
            .enumerate()
            .filter_map(|(edge_idx, (target, _))| (target == plan.header).then_some(edge_idx))
            .collect();
        let mut edge_replacements: Vec<(usize, ValueId)> = Vec::new();
        for edge_idx in header_edge_indices {
            if let Some(step_kind) = plan.backedge_steps.get(&(bid, edge_idx)) {
                let next_val = match step_kind {
                    TailBackedgeStep::Zero => pos,
                    TailBackedgeStep::Dynamic { step, .. } => {
                        let next_p = fresh_with_type(func, usize_ty, origin);
                        func.blocks[bid].plain_ops.push(Op {
                            result: Some(next_p),
                            origin,
                            kind: OpKind::Binary {
                                op: BinaryOp::Add,
                                l: pos,
                                r: *step,
                                ty: usize_ty,
                            },
                        });
                        next_p
                    }
                    TailBackedgeStep::Const { step: 0, .. } => pos,
                    TailBackedgeStep::Const { step, .. } => {
                        let k_v = fresh_with_type(func, usize_ty, origin);
                        func.blocks[bid].plain_ops.push(Op {
                            result: Some(k_v),
                            origin,
                            kind: OpKind::Const(ConstTree::Scalar {
                                bits: u128::from(*step),
                                width: IntWidth::W32,
                            }),
                        });
                        let next_p = fresh_with_type(func, usize_ty, origin);
                        func.blocks[bid].plain_ops.push(Op {
                            result: Some(next_p),
                            origin,
                            kind: OpKind::Binary {
                                op: BinaryOp::Add,
                                l: pos,
                                r: k_v,
                                ty: usize_ty,
                            },
                        });
                        next_p
                    }
                };
                edge_replacements.push((edge_idx, next_val));
            } else {
                edge_replacements.push((edge_idx, zero));
            }
        }
        if !edge_replacements.is_empty() {
            let mut cur_idx = 0usize;
            func.blocks[bid].term.edges_mut(|target, args| {
                if *target == plan.header {
                    if let Some(&(_, repl)) =
                        edge_replacements.iter().find(|&&(ei, _)| ei == cur_idx)
                    {
                        args[plan.p_idx] = repl;
                    }
                }
                cur_idx += 1;
            });
        }
    }

    // 7. Insert `cur_len` (and optional `cur_elem_ptr`) at the start of `plan.header.plain_ops`.
    let mut header_prefix = vec![Op {
        result: Some(cur_len),
        origin,
        kind: OpKind::Binary {
            op: BinaryOp::Sub,
            l: base_len,
            r: pos,
            ty: usize_ty,
        },
    }];
    if let Some((_, elem_ptr_ty, _, base_ptr, cur_ptr)) = live_ptr_info {
        header_prefix.push(Op {
            result: Some(cur_ptr),
            origin,
            kind: OpKind::Binary {
                op: BinaryOp::Offset,
                l: base_ptr,
                r: pos,
                ty: elem_ptr_ty,
            },
        });
    }
    let header_rest = std::mem::take(&mut func.blocks[plan.header].plain_ops);
    header_prefix.extend(header_rest);
    func.blocks[plan.header].plain_ops = header_prefix;

    // 8. Insert `base_len` (and optional `base_raw`/`base_ptr`) right after `base_slice`'s def.
    let mut base_ops = vec![Op {
        result: Some(base_len),
        origin,
        kind: OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: plan.base_slice,
            ty: plan.slice_ref_ty,
        },
    }];
    if let Some((raw_slice_ty, elem_ptr_ty, base_raw, base_ptr, _)) = live_ptr_info {
        base_ops.push(Op {
            result: Some(base_raw),
            origin,
            kind: OpKind::RawView {
                root: Root::Value(plan.base_slice),
                path: vec![Proj::Deref],
                mutable: false,
            },
        });
        base_ops.push(Op {
            result: Some(base_ptr),
            origin,
            kind: OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: base_raw,
                from: raw_slice_ty,
                to: elem_ptr_ty,
            },
        });
    }
    let ins_pos = plan
        .base_insert_pos
        .min(func.blocks[plan.base_insert_block].plain_ops.len());
    func.blocks[plan.base_insert_block]
        .plain_ops
        .splice(ins_pos..ins_pos, base_ops);

    // 9. Insert `zero = Const(0)` at index `0` of ENTRY (`RBlockId(0)`).
    func.blocks[RBlockId(0)].plain_ops.insert(
        0,
        Op {
            result: Some(zero),
            origin,
            kind: OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
        },
    );

    let _ = (table, interns);
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod mut_tests {
    use super::*;
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, CastKind, DefinitionId, ItemId, Signature, UnaryOp};
    use crate::jir::types::{IntFacts, JsFacts, JsShape, LayoutFacts, TypeDescriptor};

    const BOOL: TypeId = TypeId(1);
    const U8: TypeId = TypeId(2);
    const USIZE: TypeId = TypeId(3);
    const ISIZE: TypeId = TypeId(4);
    const SLICE_U8: TypeId = TypeId(5);
    const MUT_REF_SLICE: TypeId = TypeId(6);
    const MUT_PTR_SLICE: TypeId = TypeId(7);
    const MUT_PTR_U8: TypeId = TypeId(8);
    const MUT_REF_U8: TypeId = TypeId(9);
    const O: OriginId = OriginId(1);

    #[derive(Clone, Copy)]
    enum MutCase {
        BorrowViewReadModifyWrite,
        DirectStoreThrough,
        Enumerate,
        AliasedSourceInLoop,
        RawMutSliceSource,
    }

    fn mut_table() -> TypeTable {
        let mut tbl = TypeTable::new();
        let mk =
            |id, kind, int: Option<IntFacts>, size: Option<u64>, byte_element| TypeDescriptor {
                id,
                name: None,
                kind,
                layout: match size {
                    Some(sz) => LayoutFacts::sized(sz, std::num::NonZeroU64::MIN),
                    None => LayoutFacts::unknown(false),
                },
                js: JsFacts {
                    shape: int.map_or(JsShape::Plain, JsShape::Int),
                    byte_element,
                    ..JsFacts::plain(id)
                },
            };
        let int_f = |signed, bits: u32| {
            Some(IntFacts {
                signed,
                width: mires_object::jir::types::IntWidth::from_bits(bits).unwrap(),
            })
        };
        tbl.insert(mk(BOOL, TypeKind::Bool, None, Some(1), false));
        tbl.insert(mk(
            U8,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            int_f(false, 8),
            Some(1),
            true,
        ));
        tbl.insert(mk(
            USIZE,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            int_f(false, 32),
            Some(4),
            false,
        ));
        tbl.insert(mk(
            ISIZE,
            TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            },
            int_f(true, 32),
            Some(4),
            false,
        ));
        tbl.insert(mk(SLICE_U8, TypeKind::Slice(U8), None, None, false));
        tbl.insert(mk(
            MUT_REF_SLICE,
            TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: true,
            },
            None,
            Some(8),
            false,
        ));
        tbl.insert(mk(
            MUT_PTR_SLICE,
            TypeKind::RawPointer {
                pointee: SLICE_U8,
                mutable: true,
            },
            None,
            Some(8),
            false,
        ));
        tbl.insert(mk(
            MUT_PTR_U8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: true,
            },
            None,
            Some(4),
            false,
        ));
        tbl.insert(mk(
            MUT_REF_U8,
            TypeKind::Reference {
                pointee: U8,
                mutable: true,
            },
            None,
            Some(4),
            false,
        ));
        tbl
    }

    #[expect(
        clippy::too_many_lines,
        reason = "test fixture builder parameterized across all mutable slice iterator loop shapes"
    )]
    fn build_mut_loop(case: MutCase) -> (Func, TypeTable, Vec<SliceIteratorLoop>) {
        let tbl = mut_table();
        let src_ty = if matches!(case, MutCase::RawMutSliceSource) {
            MUT_PTR_SLICE
        } else {
            MUT_REF_SLICE
        };
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 901,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![src_ty],
                result: USIZE,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let driver = b.block();
        let exit = b.block();
        let slice = b.param(src_ty, O);

        let raw_slice = if matches!(case, MutCase::RawMutSliceSource) {
            slice
        } else {
            b.op(
                entry,
                OpKind::RawView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                MUT_PTR_SLICE,
                O,
            )
        };
        let start_ptr = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_slice,
                from: MUT_PTR_SLICE,
                to: MUT_PTR_U8,
            },
            MUT_PTR_U8,
            O,
        );
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: src_ty,
            },
            USIZE,
            O,
        );
        let end_ptr = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: start_ptr,
                r: len,
                ty: MUT_PTR_U8,
            },
            MUT_PTR_U8,
            O,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            USIZE,
            O,
        );
        let cur_param = b.block_param(header, MUT_PTR_U8, O);
        let idx_param = matches!(case, MutCase::Enumerate).then(|| b.block_param(header, USIZE, O));
        let init_args = match idx_param {
            Some(_) => vec![start_ptr, zero],
            None => vec![start_ptr],
        };
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, init_args)));

        let eq = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: cur_param,
                r: end_ptr,
                ty: MUT_PTR_U8,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: eq,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, driver)],
                default: BlockTarget::bare(exit),
            },
        );

        let one = b.op(
            driver,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            USIZE,
            O,
        );
        let next_ptr = b.op(
            driver,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: cur_param,
                r: one,
                ty: MUT_PTR_U8,
            },
            MUT_PTR_U8,
            O,
        );
        let one_u8 = b.op(
            driver,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            U8,
            O,
        );
        match case {
            MutCase::DirectStoreThrough => {
                b.effect(
                    driver,
                    OpKind::StoreThrough {
                        ptr: cur_param,
                        v: one_u8,
                    },
                    O,
                );
            }
            MutCase::Enumerate => {
                let item_ref = b.op(
                    driver,
                    OpKind::BorrowView {
                        root: Root::Value(cur_param),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    MUT_REF_U8,
                    O,
                );
                let idx_v = idx_param.expect("enumerate has index param");
                let idx_u8 = b.op(
                    driver,
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: idx_v,
                        from: USIZE,
                        to: U8,
                    },
                    U8,
                    O,
                );
                b.effect(
                    driver,
                    OpKind::StoreThrough {
                        ptr: item_ref,
                        v: idx_u8,
                    },
                    O,
                );
            }
            MutCase::BorrowViewReadModifyWrite
            | MutCase::AliasedSourceInLoop
            | MutCase::RawMutSliceSource => {
                let item_ref = b.op(
                    driver,
                    OpKind::BorrowView {
                        root: Root::Value(cur_param),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    MUT_REF_U8,
                    O,
                );
                let cur_val = b.op(driver, OpKind::Deref(item_ref), U8, O);
                let bumped = b.op(
                    driver,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: cur_val,
                        r: one_u8,
                        ty: U8,
                    },
                    U8,
                    O,
                );
                b.effect(
                    driver,
                    OpKind::StoreThrough {
                        ptr: item_ref,
                        v: bumped,
                    },
                    O,
                );
                if matches!(case, MutCase::AliasedSourceInLoop) {
                    let _ = b.op(
                        driver,
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            v: slice,
                            ty: src_ty,
                        },
                        USIZE,
                        O,
                    );
                }
            }
        }
        let back_args = match idx_param {
            Some(idx_v) => {
                let next_idx = b.op(
                    driver,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: idx_v,
                        r: one,
                        ty: USIZE,
                    },
                    USIZE,
                    O,
                );
                vec![next_ptr, next_idx]
            }
            None => vec![next_ptr],
        };
        b.terminate(driver, RTerm::Goto(BlockTarget::new(header, back_args)));
        b.terminate(exit, RTerm::Return(Some(len)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-pass Func::verify");
        let loops = run(&mut func, &tbl);
        (func, tbl, loops)
    }

    #[test]
    fn mutable_slice_iter_lowers_borrow_store_enumerate_and_rejects_aliased_or_raw() {
        for (label, case, expected_adapter) in [
            (
                "iter_mut_rmw",
                MutCase::BorrowViewReadModifyWrite,
                IteratorIdentity::Slice,
            ),
            (
                "iter_mut_direct_store",
                MutCase::DirectStoreThrough,
                IteratorIdentity::Slice,
            ),
            (
                "iter_mut_enumerate",
                MutCase::Enumerate,
                IteratorIdentity::Enumerate,
            ),
        ] {
            let (mut func, tbl, loops) = build_mut_loop(case);
            assert_eq!(loops.len(), 1, "{label} must lower");
            assert_eq!(loops[0].adapter, expected_adapter);
            assert_eq!(loops[0].cursor_ty, ISIZE);
            assert!(
                loops[0].byte.is_none(),
                "{label} must NOT hoist Deref ahead of mutable body stores"
            );
            let direct_ops = &func.blocks[loops[0].direct].plain_ops;
            assert!(
                direct_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::BorrowView { mutable: true, .. })),
                "{label} must emit mutable BorrowView in direct block"
            );
            crate::opt::dce::run(&mut func, &tbl);
            func.verify(&tbl).expect("post-dce Func::verify");
            assert!(
                func.blocks.iter().any(|blk| blk
                    .all_ops()
                    .any(|op| matches!(op.kind, OpKind::StoreThrough { .. }))),
                "{label} must preserve StoreThrough after DCE"
            );
        }

        for (label, case) in [
            ("aliased_source_in_loop", MutCase::AliasedSourceInLoop),
            ("raw_mut_slice_source", MutCase::RawMutSliceSource),
        ] {
            let (_func, _tbl, loops) = build_mut_loop(case);
            assert!(loops.is_empty(), "{label} must NOT lower");
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests radix-trie tail-subslice cursor promotion (with cold exit materialization + utf16_str compatibility) and fail-closed negatives"
    )]
    fn tail_subslice_cursor_promotion_elides_hot_loop_slice_and_fails_closed() {
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::types::PointerForm;

        const U16: TypeId = TypeId(10);
        const SLICE_U16: TypeId = TypeId(11);
        const REF_SLICE_U16: TypeId = TypeId(12);
        const RAW_SLICE_U16: TypeId = TypeId(13);
        const RAW_U16: TypeId = TypeId(14);
        const REF_U16: TypeId = TypeId(15);
        const UNIT: TypeId = TypeId(16);

        let mut interns = Interns::new();
        let sym_sink = interns.intern_str("sink_u16_slice");
        let tbl = &mut interns.types;
        let mk = |id, kind, int: Option<IntFacts>, size: Option<u64>, ptr_form| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: match size {
                Some(sz) => LayoutFacts::sized(sz, std::num::NonZeroU64::MIN),
                None => LayoutFacts::unknown(false),
            },
            js: JsFacts {
                shape: if let Some(i) = int {
                    JsShape::Int(i)
                } else if let Some(p) = ptr_form {
                    JsShape::Pointer(p)
                } else {
                    JsShape::Plain
                },
                ..JsFacts::plain(id)
            },
        };
        let int_f = |signed, bits: u32| {
            Some(IntFacts {
                signed,
                width: IntWidth::from_bits(bits).unwrap(),
            })
        };
        tbl.insert(mk(BOOL, TypeKind::Bool, None, Some(1), None));
        tbl.insert(mk(
            USIZE,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            int_f(false, 32),
            Some(4),
            None,
        ));
        tbl.insert(mk(
            U16,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            int_f(false, 16),
            Some(2),
            None,
        ));
        tbl.insert(mk(UNIT, TypeKind::Tuple(Vec::new()), None, Some(0), None));
        tbl.insert(mk(SLICE_U16, TypeKind::Slice(U16), None, None, None));
        tbl.insert(mk(
            REF_SLICE_U16,
            TypeKind::Reference {
                pointee: SLICE_U16,
                mutable: false,
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        ));
        tbl.insert(mk(
            RAW_SLICE_U16,
            TypeKind::RawPointer {
                pointee: SLICE_U16,
                mutable: false,
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        ));
        tbl.insert(mk(
            RAW_U16,
            TypeKind::RawPointer {
                pointee: U16,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        tbl.insert(mk(
            REF_U16,
            TypeKind::Reference {
                pointee: U16,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));

        #[derive(Clone, Copy)]
        enum TailCase {
            SubUncheckedColdEscape,
            GuardedSubColdSubslice,
            UnguardedSubReject,
            HotLoopCallEscapeReject,
        }

        let build_case = |case: TailCase| -> Func {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 950,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![REF_SLICE_U16, USIZE],
                    result: U16,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let step_blk = b.block();
            let cold_exit = b.block();
            let done_exit = b.block();

            let orig_key = b.param(REF_SLICE_U16, O);
            let step = b.param(USIZE, O);
            let zero_u16 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W16,
                }),
                U16,
                O,
            );
            b.terminate(
                entry,
                RTerm::Goto(BlockTarget::new(header, vec![orig_key, zero_u16])),
            );

            let key = b.block_param(header, REF_SLICE_U16, O);
            let acc = b.block_param(header, U16, O);
            let len = b.op(
                header,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: key,
                    ty: REF_SLICE_U16,
                },
                USIZE,
                O,
            );
            let z = b.op(
                header,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                USIZE,
                O,
            );
            let has_more = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Gt,
                    l: len,
                    r: z,
                    ty: USIZE,
                },
                BOOL,
                O,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: has_more,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::new(1, BlockTarget::bare(body))],
                    default: BlockTarget::new(done_exit, vec![acc]),
                },
            );

            // Body reads `key[0]`, optionally escapes in hot loop, and checks `step <= len`.
            let elem_ref = b.op(
                body,
                OpKind::BorrowView {
                    root: Root::Value(key),
                    path: vec![Proj::Deref, Proj::Index(z)],
                    mutable: false,
                },
                REF_U16,
                O,
            );
            let ch = b.op(body, OpKind::Deref(elem_ref), U16, O);
            let next_acc = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: ch,
                    ty: U16,
                },
                U16,
                O,
            );
            if matches!(case, TailCase::HotLoopCallEscapeReject) {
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
                            link_name: sym_sink,
                        },
                        args: vec![key],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
            }
            let raw_s = b.op(
                body,
                OpKind::RawView {
                    root: Root::Value(key),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                RAW_SLICE_U16,
                O,
            );
            let elem_p = b.op(
                body,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_s,
                    from: RAW_SLICE_U16,
                    to: RAW_U16,
                },
                RAW_U16,
                O,
            );
            let can_step = b.op(
                body,
                OpKind::Binary {
                    op: if matches!(case, TailCase::UnguardedSubReject) {
                        BinaryOp::Ne
                    } else {
                        BinaryOp::Le
                    },
                    l: step,
                    r: len,
                    ty: USIZE,
                },
                BOOL,
                O,
            );
            b.terminate(
                body,
                RTerm::Switch {
                    scrut: can_step,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::new(1, BlockTarget::bare(step_blk))],
                    default: BlockTarget::bare(cold_exit),
                },
            );

            // Hot backedge: `next_key = &key[step..]`
            let next_ptr = b.op(
                step_blk,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: elem_p,
                    r: step,
                    ty: RAW_U16,
                },
                RAW_U16,
                O,
            );
            let sub_op = if matches!(case, TailCase::SubUncheckedColdEscape) {
                BinaryOp::SubUnchecked
            } else {
                BinaryOp::Sub
            };
            let next_len = b.op(
                step_blk,
                OpKind::Binary {
                    op: sub_op,
                    l: len,
                    r: step,
                    ty: USIZE,
                },
                USIZE,
                O,
            );
            let next_key = b.op(
                step_blk,
                OpKind::SliceView {
                    ptr: next_ptr,
                    len: next_len,
                },
                REF_SLICE_U16,
                O,
            );
            b.terminate(
                step_blk,
                RTerm::Goto(BlockTarget::new(header, vec![next_key, next_acc])),
            );

            // Cold exit: either passes `key` directly (`Box::from(key)`), or constructs a cold
            // subslice `&key[1..]` from `elem_p`.
            if matches!(case, TailCase::GuardedSubColdSubslice) {
                let one = b.op(
                    cold_exit,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    USIZE,
                    O,
                );
                let cold_p = b.op(
                    cold_exit,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: elem_p,
                        r: one,
                        ty: RAW_U16,
                    },
                    RAW_U16,
                    O,
                );
                let cold_len = b.op(
                    cold_exit,
                    OpKind::Binary {
                        op: BinaryOp::SubUnchecked,
                        l: len,
                        r: one,
                        ty: USIZE,
                    },
                    USIZE,
                    O,
                );
                let cold_sub = b.op(
                    cold_exit,
                    OpKind::SliceView {
                        ptr: cold_p,
                        len: cold_len,
                    },
                    REF_SLICE_U16,
                    O,
                );
                b.effect(
                    cold_exit,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 0,
                                    local_hash: 999,
                                },
                                instantiation: 0,
                            },
                            link_name: sym_sink,
                        },
                        args: vec![cold_sub],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
            } else {
                b.effect(
                    cold_exit,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 0,
                                    local_hash: 999,
                                },
                                instantiation: 0,
                            },
                            link_name: sym_sink,
                        },
                        args: vec![key],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
            }
            b.terminate(
                cold_exit,
                RTerm::Goto(BlockTarget::new(done_exit, vec![next_acc])),
            );

            let ret_v = b.block_param(done_exit, U16, O);
            b.terminate(done_exit, RTerm::Return(Some(ret_v)));
            b.finish()
        };

        // Positive 1: SubUnchecked + cold exit materialization.
        let mut f1 = build_case(TailCase::SubUncheckedColdEscape);
        f1.verify(&interns.types).expect("pre-pass verify f1");
        let _ = run_with_interns(&mut f1, &interns.types, Some(&interns));
        f1.verify(&interns.types).expect("post-pass verify f1");
        assert_eq!(
            f1.values[f1.blocks[RBlockId(1)].params[0]].ty,
            USIZE,
            "header slice param must be promoted to usize offset cursor"
        );
        // Hot loop (`bb1`, `bb2`, `bb3`) must have ZERO `SliceView` ops!
        for hot_blk in [RBlockId(1), RBlockId(2), RBlockId(3)] {
            assert!(
                !f1.blocks[hot_blk]
                    .all_ops()
                    .any(|op| matches!(op.kind, OpKind::SliceView { .. })),
                "hot loop block {hot_blk:?} must have zero SliceView allocations"
            );
        }
        // Cold exit (`bb4`) materializes `SliceView` lazily AND passes `utf16_str` chain analysis!
        assert!(
            f1.blocks[RBlockId(4)]
                .all_ops()
                .any(|op| matches!(op.kind, OpKind::SliceView { .. })),
            "cold exit block must lazily materialize tail SliceView"
        );
        let chains1 =
            crate::analysis::utf16_str::analyze_func_utf16_chains(&f1, &interns.types, &interns);
        assert!(
            chains1.illegal_reason.is_none(),
            "promoted tail-subslice loop must remain 100% legal under Utf16StrPlan, got {:?}",
            chains1.illegal_reason
        );
        assert!(
            !chains1.subslice_chains.is_empty(),
            "cold materialized SliceView must be recognized by utf16_str::subslice_chains"
        );

        // Positive 2: Guarded wrapping Sub + cold `&key[1..]` single-Offset rewrite.
        let mut f2 = build_case(TailCase::GuardedSubColdSubslice);
        f2.verify(&interns.types).expect("pre-pass verify f2");
        let _ = run_with_interns(&mut f2, &interns.types, Some(&interns));
        f2.verify(&interns.types).expect("post-pass verify f2");
        assert_eq!(
            f2.values[f2.blocks[RBlockId(1)].params[0]].ty,
            USIZE,
            "guarded Sub tail-subslice must promote to usize offset cursor"
        );
        let chains2 =
            crate::analysis::utf16_str::analyze_func_utf16_chains(&f2, &interns.types, &interns);
        assert!(
            chains2.illegal_reason.is_none(),
            "cold single-Offset subslice rewrite must remain legal under Utf16StrPlan, got {:?}",
            chains2.illegal_reason
        );
        assert!(
            !chains2.subslice_chains.is_empty(),
            "cold rewritten SliceView must produce single-Offset subslice_chain"
        );

        // Negative 1 (fail-closed): unguarded wrapping Sub MUST NOT promote.
        let mut f_bad_sub = build_case(TailCase::UnguardedSubReject);
        f_bad_sub
            .verify(&interns.types)
            .expect("pre-pass verify f_bad_sub");
        let _ = run_with_interns(&mut f_bad_sub, &interns.types, Some(&interns));
        assert_eq!(
            f_bad_sub.values[f_bad_sub.blocks[RBlockId(1)].params[0]].ty,
            REF_SLICE_U16,
            "unguarded wrapping Sub MUST fail closed and keep slice param"
        );

        // Negative 2 (fail-closed): hot-loop Call escape MUST NOT promote.
        let mut f_bad_esc = build_case(TailCase::HotLoopCallEscapeReject);
        f_bad_esc
            .verify(&interns.types)
            .expect("pre-pass verify f_bad_esc");
        let _ = run_with_interns(&mut f_bad_esc, &interns.types, Some(&interns));
        assert_eq!(
            f_bad_esc.values[f_bad_esc.blocks[RBlockId(1)].params[0]].ty,
            REF_SLICE_U16,
            "slice escaping to a Call inside the hot loop MUST fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "synthetic JIR loop fixture testing canonical usize selection over u32 and both SubUnchecked and unchecked_sub backedges"
    )]
    fn tail_subslice_cursor_promotion_handles_u32_before_usize_and_unchecked_sub_intrinsic() {
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::types::PointerForm;

        // Place `U32_TY` BEFORE `USIZE_TY` in `TypeTable` (reproducing wasm32 TypeTable order
        // where both `u32` and `usize` have `int_info == Some((false, 32))`).
        const U32_TY: TypeId = TypeId(1);
        const USIZE_TY: TypeId = TypeId(2);
        const BOOL_TY: TypeId = TypeId(3);
        const U16_TY: TypeId = TypeId(4);
        const SLICE_U16: TypeId = TypeId(5);
        const REF_SLICE_U16: TypeId = TypeId(6);
        const RAW_SLICE_U16: TypeId = TypeId(7);
        const RAW_U16: TypeId = TypeId(8);
        const REF_U16: TypeId = TypeId(9);
        const UNIT_TY: TypeId = TypeId(10);

        let mut interns = Interns::new();
        let sym_sink = interns.intern_str("box_from_slice");
        let sym_unchecked_sub = interns.intern_str("unchecked_sub");
        let sym_offset = interns.intern_str("offset");
        let sym_agg_ptr = interns.intern_str("aggregate_raw_ptr");
        let s_u32 = interns.intern_str("u32");
        let s_usize = interns.intern_str("usize");

        let mk =
            |id, name, kind, int: Option<IntFacts>, size: Option<u64>, ptr_form| TypeDescriptor {
                id,
                name,
                kind,
                layout: match size {
                    Some(sz) => LayoutFacts::sized(sz, std::num::NonZeroU64::MIN),
                    None => LayoutFacts::unknown(false),
                },
                js: JsFacts {
                    shape: if let Some(i) = int {
                        JsShape::Int(i)
                    } else if let Some(p) = ptr_form {
                        JsShape::Pointer(p)
                    } else {
                        JsShape::Plain
                    },
                    ..JsFacts::plain(id)
                },
            };
        let u32_f = Some(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        let u16_f = Some(IntFacts {
            signed: false,
            width: IntWidth::W16,
        });
        let tbl = &mut interns.types;
        tbl.insert(mk(
            U32_TY,
            Some(s_u32),
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            u32_f,
            Some(4),
            None,
        ));
        tbl.insert(mk(
            USIZE_TY,
            Some(s_usize),
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            u32_f,
            Some(4),
            None,
        ));
        tbl.insert(mk(BOOL_TY, None, TypeKind::Bool, None, Some(1), None));
        tbl.insert(mk(
            U16_TY,
            None,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            u16_f,
            Some(2),
            None,
        ));
        tbl.insert(mk(
            SLICE_U16,
            None,
            TypeKind::Slice(U16_TY),
            None,
            None,
            None,
        ));
        tbl.insert(mk(
            REF_SLICE_U16,
            None,
            TypeKind::Reference {
                pointee: SLICE_U16,
                mutable: false,
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        ));
        tbl.insert(mk(
            RAW_SLICE_U16,
            None,
            TypeKind::RawPointer {
                pointee: SLICE_U16,
                mutable: false,
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        ));
        tbl.insert(mk(
            RAW_U16,
            None,
            TypeKind::RawPointer {
                pointee: U16_TY,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        tbl.insert(mk(
            REF_U16,
            None,
            TypeKind::Reference {
                pointee: U16_TY,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        tbl.insert(mk(
            UNIT_TY,
            None,
            TypeKind::Tuple(Vec::new()),
            None,
            Some(0),
            None,
        ));

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 88,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![REF_SLICE_U16, USIZE_TY],
                result: UNIT_TY,
            },
        );
        let key0 = b.param(REF_SLICE_U16, O);
        let step = b.param(USIZE_TY, O);
        let e = FuncBuilder::ENTRY;
        let hdr = b.block();
        let body = b.block();
        let cold_exit = b.block();
        let be1 = b.block();
        let be2 = b.block();
        let ret_blk = b.block();

        b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![key0])));
        let s = b.block_param(hdr, REF_SLICE_U16, O);
        let len = b.op(
            hdr,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s,
                ty: REF_SLICE_U16,
            },
            USIZE_TY,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: len,
                scrut_ty: USIZE_TY,
                cases: vec![SwitchCase::new(0, BlockTarget::bare(ret_blk))],
                default: BlockTarget::bare(body),
            },
        );

        let r0 = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 1,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U16,
            O,
        );
        let c0 = b.op(body, OpKind::Deref(r0), U16_TY, O);
        let k0 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W16,
            }),
            U16_TY,
            O,
        );
        let k1 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W16,
            }),
            U16_TY,
            O,
        );
        let eq0 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: c0,
                r: k0,
                ty: U16_TY,
            },
            BOOL_TY,
            O,
        );
        let branch = b.block();
        b.terminate(
            body,
            RTerm::Switch {
                scrut: eq0,
                scrut_ty: BOOL_TY,
                cases: vec![SwitchCase::new(1, BlockTarget::bare(cold_exit))],
                default: BlockTarget::bare(branch),
            },
        );
        let eq1 = b.op(
            branch,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: c0,
                r: k1,
                ty: U16_TY,
            },
            BOOL_TY,
            O,
        );
        b.terminate(
            branch,
            RTerm::Switch {
                scrut: eq1,
                scrut_ty: BOOL_TY,
                cases: vec![SwitchCase::new(1, BlockTarget::bare(be1))],
                default: BlockTarget::bare(be2),
            },
        );

        // Backedge 1: `BinaryOp::SubUnchecked` + `SliceView` + `BorrowView([Deref])` (matches `create_path`).
        let rem1 = b.op(
            be1,
            OpKind::Binary {
                op: BinaryOp::SubUnchecked,
                l: len,
                r: step,
                ty: USIZE_TY,
            },
            USIZE_TY,
            O,
        );
        let raw1 = b.op(
            be1,
            OpKind::RawView {
                root: Root::Value(s),
                path: vec![Proj::Deref],
                mutable: false,
            },
            RAW_SLICE_U16,
            O,
        );
        let p1 = b.op(
            be1,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw1,
                from: RAW_SLICE_U16,
                to: RAW_U16,
            },
            RAW_U16,
            O,
        );
        let off1 = b.op(
            be1,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: p1,
                r: step,
                ty: RAW_U16,
            },
            RAW_U16,
            O,
        );
        let sv1 = b.op(
            be1,
            OpKind::SliceView {
                ptr: off1,
                len: rem1,
            },
            RAW_SLICE_U16,
            O,
        );
        let next1 = b.op(
            be1,
            OpKind::BorrowView {
                root: Root::Value(sv1),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_SLICE_U16,
            O,
        );
        b.terminate(be1, RTerm::Goto(BlockTarget::new(hdr, vec![next1])));

        // Backedge 2: `Intrinsic("unchecked_sub")` + `Intrinsic("offset")` + `Intrinsic("aggregate_raw_ptr")`.
        let rem2 = b.op(
            be2,
            OpKind::Intrinsic {
                name: sym_unchecked_sub,
                types: vec![USIZE_TY],
                args: vec![len, step],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            USIZE_TY,
            O,
        );
        let p2 = b.op(
            be2,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: s,
                from: REF_SLICE_U16,
                to: RAW_U16,
            },
            RAW_U16,
            O,
        );
        let off2 = b.op(
            be2,
            OpKind::Intrinsic {
                name: sym_offset,
                types: vec![RAW_U16],
                args: vec![p2, step],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            RAW_U16,
            O,
        );
        let sv2 = b.op(
            be2,
            OpKind::Intrinsic {
                name: sym_agg_ptr,
                types: vec![RAW_SLICE_U16],
                args: vec![off2, rem2],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            RAW_SLICE_U16,
            O,
        );
        let next2 = b.op(
            be2,
            OpKind::BorrowView {
                root: Root::Value(sv2),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_SLICE_U16,
            O,
        );
        b.terminate(be2, RTerm::Goto(BlockTarget::new(hdr, vec![next2])));

        // Cold exit block: escapes `s` to a call (must materialize lazily outside the loop).
        b.effect(
            cold_exit,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 89,
                        },
                        instantiation: 0,
                    },
                    link_name: sym_sink,
                },
                args: vec![s],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.terminate(cold_exit, RTerm::Return(None));
        b.terminate(ret_blk, RTerm::Return(None));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-pass verify");
        let _ = run_with_interns(&mut func, &interns.types, Some(&interns));
        func.verify(&interns.types).expect("post-pass verify");

        assert_eq!(
            func.values[func.blocks[hdr].params[0]].ty, USIZE_TY,
            "must pick canonical USIZE_TY (not earlier U32_TY) and promote create_path-shaped loop"
        );
        for loop_blk in [hdr, body, branch, be1, be2] {
            assert!(
                !func.blocks[loop_blk].all_ops().any(|op| matches!(
                    op.kind,
                    OpKind::SliceView { .. }
                ) || matches!(
                    op.kind,
                    OpKind::Intrinsic { name, .. } if name == sym_agg_ptr || name == sym_offset
                )),
                "hot loop block {loop_blk:?} must have zero SliceView/aggregate_raw_ptr/offset allocations"
            );
        }
        assert!(
            func.blocks[cold_exit]
                .all_ops()
                .any(|op| matches!(op.kind, OpKind::SliceView { .. })),
            "cold exit block must lazily materialize &base[pos..]"
        );
        let chains =
            crate::analysis::utf16_str::analyze_func_utf16_chains(&func, &interns.types, &interns);
        assert!(
            chains.illegal_reason.is_none(),
            "promoted loop must remain legal under Utf16StrPlan, got {:?}",
            chains.illegal_reason
        );
    }
}
