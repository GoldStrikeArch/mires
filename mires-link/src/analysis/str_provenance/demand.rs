//! Phase 2 origin-sensitive demand detection and owned-`String` provenance tracking.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{Func, Op, OpKind, RBlockId, RCallee, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, CallSemantic, CastKind, ConstTree, GlobalReference, StandardOperation,
    VtableMethod,
};
use mires_object::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};

use crate::analysis::dataflow::{solve_ssa_dataflow, DataflowState, ValueTransfer};
use crate::analysis::graph::Lattice;
use crate::analysis::std_index::{visit_const_fn_names, visit_const_tree};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;

use super::summary::{
    classify_exposed_addr_uses, ActiveFunc, AddrUseOutcome, FuncFacts, SummaryTable,
};
use super::taint::{
    dispatch_op_sinks, propagate_taint, DemandTaintPolicy, OpSite, ProvenanceOpSink,
};
use super::{is_const_str_ref, is_owned_string, is_string_or_ref_string};

// ============================================================================
// Phase 2: Origin-Sensitive Demand Detection (Non-Stdlib Functions Only)
// ============================================================================

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StrOrigin {
    /// Direct raw pointer from `&str` (or `String::as_ptr`).
    StrRaw(OpSite),
    /// Byte slice `&[u8]` derived from one specific `str::as_bytes()` / `String::as_bytes()` site.
    StrBytes(OpSite),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum DemandTaint {
    #[default]
    None,
    One(StrOrigin),
    Multi,
}

impl DemandTaint {
    pub(super) fn is_tainted(self) -> bool {
        !matches!(self, Self::None)
    }

    pub(super) fn is_str_raw_or_multi(self) -> bool {
        matches!(self, Self::One(StrOrigin::StrRaw(_)) | Self::Multi)
    }

    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, x) | (x, Self::None) => x,
            (Self::One(a), Self::One(b)) if a == b => Self::One(a),
            _ => Self::Multi,
        }
    }
}

impl Lattice for DemandTaint {
    fn bottom() -> Self {
        Self::None
    }

    fn join(&mut self, other: &Self) -> bool {
        let next = DemandTaint::join(*self, *other);
        if next != *self {
            *self = next;
            true
        } else {
            false
        }
    }
}

fn same_single_str_bytes(a: DemandTaint, b: DemandTaint) -> bool {
    matches!(
        (a, b),
        (
            DemandTaint::One(StrOrigin::StrBytes(s1)),
            DemandTaint::One(StrOrigin::StrBytes(s2))
        ) if s1 == s2
    )
}

pub(super) struct DemandHit {
    pub(super) reason: String,
    pub(super) may_observe_string: bool,
    pub(super) monotone: bool,
    pub(super) sink_callee: Option<String>,
}

/// Lazily-evaluated per-value boolean flags queried by [`check_demand_op`] only when a demand hit
/// needs to check `from_string` or `const_or_static_str` origin.
pub(super) enum LazyFlags<'a, 'b> {
    Fixed(&'a IndexVec<ValueId, bool>),
    FromString {
        af: &'a ActiveFunc<'b>,
        summaries: &'a SummaryTable<'b>,
        computed: Option<IndexVec<ValueId, bool>>,
    },
}

impl LazyFlags<'_, '_> {
    fn get(&mut self, v: ValueId) -> bool {
        match self {
            Self::Fixed(flags) => flags[v],
            Self::FromString {
                af,
                summaries,
                computed,
            } => {
                let flags =
                    computed.get_or_insert_with(|| propagate_from_string(af, &af.facts, summaries));
                flags[v]
            }
        }
    }
}

pub(super) fn detect_func_demands<'a>(
    af: &ActiveFunc<'a>,
    std_crate_ids: &BTreeSet<u64>,
    summaries: &SummaryTable<'a>,
) -> (Vec<DemandHit>, Option<IndexVec<ValueId, bool>>) {
    let func = af.func;
    let interns = af.interns;
    let ty_table = &interns.types;
    let facts = &af.facts;
    let (val_taint, addr_taint) = propagate_demand_taint(af, facts, std_crate_ids, summaries);
    let mut flags = LazyFlags::FromString {
        af,
        summaries,
        computed: None,
    };

    let mut hits = Vec::new();
    // Check demand sinks across all reachable blocks of this non-stdlib function.
    for &b_idx in facts.flow.reached_blocks() {
        let block = &func.blocks[b_idx];
        for (o_idx, op) in block.all_ops().enumerate() {
            if let Some(hit) = check_demand_op(
                func,
                interns,
                ty_table,
                facts,
                &val_taint,
                &addr_taint,
                &mut flags,
                summaries,
                b_idx,
                o_idx,
                op,
            ) {
                hits.push(hit);
            }
        }
    }

    if hits.is_empty() {
        if let Some(hit) = detect_byte_loop_str_demand(af) {
            hits.push(hit);
        }
    }

    let from_string = match flags {
        LazyFlags::FromString { computed, .. } => computed,
        LazyFlags::Fixed(_) => None,
    };
    (hits, from_string)
}

/// Runs demand detection treating absent summaries as empty (never triggering
/// `on_unsummarized_direct_call`) and returns only strictly monotone hits.
///
/// Sound for verifying minimal witness subsets and cold probes because `DemandTaintPolicy` is
/// monotone in callee summaries: adding more taint or observations from omitted callees cannot
/// disable a monotone hit.
pub(super) fn detect_func_monotone_demands<'a>(
    af: &ActiveFunc<'a>,
    std_crate_ids: &BTreeSet<u64>,
    summaries: &SummaryTable<'a>,
) -> Vec<DemandHit> {
    let func = af.func;
    let interns = af.interns;
    let ty_table = &interns.types;
    let facts = &af.facts;
    let (val_taint, addr_taint) = propagate_demand_taint(af, facts, std_crate_ids, summaries);
    let mut flags = LazyFlags::FromString {
        af,
        summaries,
        computed: None,
    };
    let mut hits = Vec::new();
    for &b_idx in facts.flow.reached_blocks() {
        let block = &func.blocks[b_idx];
        for (o_idx, op) in block.all_ops().enumerate() {
            if let Some(hit) = check_demand_op_with_policy(
                func,
                interns,
                ty_table,
                facts,
                &val_taint,
                &addr_taint,
                &mut flags,
                summaries,
                b_idx,
                o_idx,
                op,
                true,
            ) {
                if hit.monotone {
                    hits.push(hit);
                }
            }
        }
    }
    if hits.is_empty() {
        if let Some(hit) = detect_byte_loop_str_demand(af) {
            hits.push(hit);
        }
    }
    hits
}

fn is_u8_slice_ref_or_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let pointee = match value::kind(table, table.peeled(ty)) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => return false,
    };
    matches!(
        value::kind(table, table.peeled(pointee)),
        Some(TypeKind::Slice(elem))
            if matches!(
                value::kind(table, table.peeled(*elem)),
                Some(TypeKind::Integer {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W8,
                })
            )
    )
}

fn is_str_ref_or_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let pointee = match value::kind(table, table.peeled(ty)) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => return false,
    };
    matches!(
        value::kind(table, table.peeled(pointee)),
        Some(TypeKind::Str)
    )
}

/// Iterative Tarjan SCC over reachable CFG blocks returning which blocks belong to a cycle.
fn compute_loop_blocks(func: &Func, reached: &[RBlockId]) -> Vec<bool> {
    let n = func.blocks.len();
    let mut is_reached = vec![false; n];
    for &b in reached {
        if (b.0 as usize) < n {
            is_reached[b.0 as usize] = true;
        }
    }
    let mut index = vec![u32::MAX; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut in_loop = vec![false; n];
    let mut next_index = 0u32;

    // Iterative DFS frame: `(block_idx, succs, next_succ_pos)`.
    let mut dfs: Vec<(usize, Vec<usize>, usize)> = Vec::new();
    for &start_b in reached {
        let start = start_b.0 as usize;
        if start >= n || index[start] != u32::MAX {
            continue;
        }
        index[start] = next_index;
        lowlink[start] = next_index;
        next_index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        let succs: Vec<usize> = func.blocks[start_b]
            .term
            .edges()
            .into_iter()
            .map(|(t, _)| t.0 as usize)
            .filter(|&t| t < n && is_reached[t])
            .collect();
        dfs.push((start, succs, 0));

        while let Some((v, succs, pos)) = dfs.last_mut() {
            let v = *v;
            if *pos < succs.len() {
                let w = succs[*pos];
                *pos += 1;
                if w == v {
                    in_loop[v] = true;
                }
                if index[w] == u32::MAX {
                    index[w] = next_index;
                    lowlink[w] = next_index;
                    next_index += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    let w_succs: Vec<usize> = func.blocks[RBlockId(w as u32)]
                        .term
                        .edges()
                        .into_iter()
                        .map(|(t, _)| t.0 as usize)
                        .filter(|&t| t < n && is_reached[t])
                        .collect();
                    dfs.push((w, w_succs, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(index[w]);
                }
            } else {
                if lowlink[v] == index[v] {
                    let mut scc = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        scc.push(w);
                        if w == v {
                            break;
                        }
                    }
                    if scc.len() > 1 {
                        for w in scc {
                            in_loop[w] = true;
                        }
                    }
                }
                let child_low = lowlink[v];
                dfs.pop();
                if let Some((parent, _, _)) = dfs.last() {
                    lowlink[*parent] = lowlink[*parent].min(child_low);
                }
            }
        }
    }
    in_loop
}

/// Detects non-stdlib byte-oriented `&str` parsers/scanners that perform both dynamic `&str`
/// subslicing and `&str -> &[u8]` (`str::as_bytes`) conversions across a loop, where primitive
/// JS-string `&str` lowering incurs quadratic byte-copying / `SlicedString` comparison overhead.
///
/// Emits a strictly monotone `FatDecoupled` hit (`may_observe_string: false`) so universal
/// `NativeString` remains enabled and `FatStrRegion` scopes fat `&str` to the parser region.
fn detect_byte_loop_str_demand(af: &ActiveFunc<'_>) -> Option<DemandHit> {
    let func = af.func;
    let ty_table = &af.interns.types;
    let reached = af.facts.flow.reached_blocks();
    let in_loop = compute_loop_blocks(func, reached);
    let mut has_loop_as_bytes = false;
    let mut has_str_subslice = false;

    for &b_idx in reached {
        let b_in_loop = in_loop.get(b_idx.0 as usize).copied().unwrap_or(false);
        for op in func.blocks[b_idx].all_ops() {
            match &op.kind {
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Transmute,
                    from,
                    to,
                    ..
                } => {
                    if b_in_loop
                        && is_const_str_ref(ty_table, *from)
                        && is_u8_slice_ref_or_ptr(ty_table, *to)
                    {
                        has_loop_as_bytes = true;
                    }
                    if is_u8_slice_ref_or_ptr(ty_table, *from) && is_str_ref_or_ptr(ty_table, *to) {
                        has_str_subslice = true;
                    }
                }
                OpKind::SliceView { .. } => {
                    if let Some(res) = op.result {
                        if let Some(r_ty) = func.ty(res) {
                            if is_str_ref_or_ptr(ty_table, r_ty) {
                                has_str_subslice = true;
                            }
                        }
                    }
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::StrIndex
                            | StandardOperation::StrGet
                            | StandardOperation::StrSliceUnchecked
                            | StandardOperation::StrTrim
                            | StandardOperation::StrTrimStart
                            | StandardOperation::StrTrimEnd
                            | StandardOperation::StrStripPrefix
                            | StandardOperation::StrStripSuffix,
                        ),
                    ..
                } => {
                    has_str_subslice = true;
                }
                _ => {}
            }
            if has_loop_as_bytes && has_str_subslice {
                return Some(DemandHit {
                    reason: "loop-carried &str -> &[u8] with dynamic &str subslice".to_owned(),
                    may_observe_string: false,
                    monotone: true,
                    sink_callee: None,
                });
            }
        }
    }
    None
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum BoolOriginMode {
    FromString,
    ConstOrStaticStr,
}

struct BoolOriginTransfer<'a> {
    interns: &'a Interns,
    summaries: &'a SummaryTable<'a>,
    mode: BoolOriginMode,
}

impl ValueTransfer<bool> for BoolOriginTransfer<'_> {
    fn seed(&mut self, func: &Func, state: &mut DataflowState<bool>) {
        if self.mode != BoolOriginMode::FromString {
            return;
        }
        let ty_table = &self.interns.types;
        for (val_id, val) in func.values.iter_enumerated() {
            if is_string_or_ref_string(ty_table, val.ty) {
                state.join_val(val_id, &true);
            }
        }
        for (cell_id, cell) in func.cells.iter_enumerated() {
            if is_string_or_ref_string(ty_table, cell.ty) {
                state.join_cell(cell_id, &true);
            }
        }
    }

    fn transfer_op(
        &mut self,
        _func: &Func,
        _block_idx: RBlockId,
        _op_idx: usize,
        op: &Op,
        _res: ValueId,
        state: &DataflowState<bool>,
    ) -> bool {
        match &op.kind {
            OpKind::Const(tree) if self.mode == BoolOriginMode::ConstOrStaticStr => {
                tree_has_const_or_static_str(tree)
            }
            OpKind::Copy(v)
            | OpKind::Move(v)
            | OpKind::Deref(v)
            | OpKind::Field { base: v, .. }
            | OpKind::SliceView { ptr: v, .. }
            | OpKind::Cast { v, .. } => *state.val(*v),
            OpKind::CellLoad(c) => *state.cell(*c),
            OpKind::BorrowView { root, .. } | OpKind::RawView { root, .. } => *state.root(*root),
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                ..
            } => *state.val(*l),
            OpKind::Aggregate { fields, .. } => fields.iter().any(|f| *state.val(*f)),
            OpKind::Intrinsic { name, args, .. } => {
                let name_ok = self.mode == BoolOriginMode::ConstOrStaticStr
                    || matches!(
                        self.interns.str(*name),
                        Some("offset" | "arith_offset" | "slice_get_unchecked" | "transmute")
                    );
                name_ok && args.first().is_some_and(|a| *state.val(*a))
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                if self.mode == BoolOriginMode::FromString
                    && matches!(
                        semantic,
                        CallSemantic::Standard(
                            StandardOperation::StringAsStr | StandardOperation::NativeStrAsStr
                        )
                    )
                {
                    return true;
                }
                let RCallee::Direct { link_name, .. } = callee else {
                    return false;
                };
                self.interns
                    .str(*link_name)
                    .and_then(|s| self.summaries.get(s))
                    .is_some_and(|csum| {
                        let mask = csum.param_ret_passthrough
                            | csum.param_ret_str_raw
                            | csum.param_ret_str_bytes
                            | csum.param_ret_addr;
                        mask != 0
                            && args
                                .iter()
                                .enumerate()
                                .take(64)
                                .any(|(i, a)| (mask & (1u64 << i)) != 0 && *state.val(*a))
                    })
            }
            _ => false,
        }
    }
}

pub(super) fn propagate_bool_origin(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    summaries: &SummaryTable<'_>,
    mode: BoolOriginMode,
) -> IndexVec<ValueId, bool> {
    let mut transfer = BoolOriginTransfer {
        interns: af.interns,
        summaries,
        mode,
    };
    solve_ssa_dataflow(af.func, &facts.flow, &mut transfer).into_values()
}

fn propagate_from_string(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    summaries: &SummaryTable<'_>,
) -> IndexVec<ValueId, bool> {
    propagate_bool_origin(af, facts, summaries, BoolOriginMode::FromString)
}

fn tree_has_const_or_static_str(tree: &ConstTree) -> bool {
    visit_const_tree(tree, &mut |node| {
        if matches!(
            node,
            ConstTree::Str(_)
                | ConstTree::Global {
                    target: GlobalReference::Static(_),
                    ..
                }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. }
        ) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })
    .is_break()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StrLeafCount {
    Zero,
    One,
    Many,
}

impl StrLeafCount {
    fn add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Zero, x) | (x, Self::Zero) => x,
            _ => Self::Many,
        }
    }

    pub(super) fn is_many(self) -> bool {
        self == Self::Many
    }
}

fn count_type_str_leaves(
    table: &TypeTable,
    ty: TypeId,
    seen: &mut BTreeSet<TypeId>,
) -> StrLeafCount {
    let peeled = table.peeled(ty);
    if is_const_str_ref(table, peeled) {
        return StrLeafCount::One;
    }
    if !seen.insert(peeled) {
        return StrLeafCount::Zero;
    }
    let count = match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Str) => StrLeafCount::One,
        Some(TypeKind::Reference { pointee, mutable }) => {
            if *mutable && value::is_str(table, *pointee) {
                StrLeafCount::Zero
            } else {
                count_type_str_leaves(table, *pointee, seen)
            }
        }
        Some(TypeKind::RawPointer { pointee, .. }) => {
            if count_type_str_leaves(table, *pointee, seen) == StrLeafCount::Zero {
                StrLeafCount::Zero
            } else {
                StrLeafCount::Many
            }
        }
        Some(TypeKind::Closure { upvars, .. }) => {
            upvars.iter().fold(StrLeafCount::Zero, |acc, &u| {
                acc.add(count_type_str_leaves(table, u, seen))
            })
        }
        Some(TypeKind::Dynamic { .. }) => StrLeafCount::Many,
        Some(TypeKind::Slice(elem)) => {
            if count_type_str_leaves(table, *elem, seen) == StrLeafCount::Zero {
                StrLeafCount::Zero
            } else {
                StrLeafCount::Many
            }
        }
        Some(TypeKind::Array { element, length }) => {
            if *length == 0 {
                StrLeafCount::Zero
            } else {
                let inner = count_type_str_leaves(table, *element, seen);
                if inner == StrLeafCount::Zero {
                    StrLeafCount::Zero
                } else if *length == 1 {
                    inner
                } else {
                    StrLeafCount::Many
                }
            }
        }
        Some(TypeKind::Tuple(elems)) => elems.iter().fold(StrLeafCount::Zero, |acc, &e| {
            acc.add(count_type_str_leaves(table, e, seen))
        }),
        Some(TypeKind::Adt { kind, args, .. }) => {
            if is_owned_string(table, peeled) {
                StrLeafCount::Zero
            } else {
                match kind {
                    AdtKind::Opaque => args.iter().fold(StrLeafCount::Zero, |acc, &a| {
                        if count_type_str_leaves(table, a, seen) == StrLeafCount::Zero {
                            acc
                        } else {
                            StrLeafCount::Many
                        }
                    }),
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        fields.iter().fold(StrLeafCount::Zero, |acc, f| {
                            acc.add(count_type_str_leaves(table, f.ty, seen))
                        })
                    }
                    AdtKind::Enum { variants, .. } if variants.is_empty() => {
                        args.iter().fold(StrLeafCount::Zero, |acc, &a| {
                            if count_type_str_leaves(table, a, seen) == StrLeafCount::Zero {
                                acc
                            } else {
                                StrLeafCount::Many
                            }
                        })
                    }
                    AdtKind::Enum { variants, .. } => {
                        let mut worst = StrLeafCount::Zero;
                        for v in variants {
                            let v_count = v.fields.iter().fold(StrLeafCount::Zero, |acc, f| {
                                acc.add(count_type_str_leaves(table, f.ty, seen))
                            });
                            worst = match (worst, v_count) {
                                (StrLeafCount::Many, _) | (_, StrLeafCount::Many) => {
                                    StrLeafCount::Many
                                }
                                (StrLeafCount::One, _) | (_, StrLeafCount::One) => {
                                    StrLeafCount::One
                                }
                                (StrLeafCount::Zero, StrLeafCount::Zero) => StrLeafCount::Zero,
                            };
                        }
                        worst
                    }
                }
            }
        }
        _ => StrLeafCount::Zero,
    };
    seen.remove(&peeled);
    count
}

pub(super) fn func_param_str_leaves(af: &ActiveFunc<'_>) -> StrLeafCount {
    let table = &af.interns.types;
    af.func
        .params()
        .iter()
        .fold(StrLeafCount::Zero, |acc, &param| {
            let mut seen = BTreeSet::new();
            acc.add(count_type_str_leaves(
                table,
                af.func.values[param].ty,
                &mut seen,
            ))
        })
}

fn collect_table_address_taken_funcs(table: &BTreeMap<JsName, LinkItem>) -> HashSet<&str> {
    let mut taken = HashSet::new();
    for item in table.values() {
        let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) else {
            continue;
        };
        match body {
            Body::Vtable(vtable) => {
                if let Some(d) = &vtable.drop_in_place {
                    if let Some(name) = interns.str(d.link_name) {
                        taken.insert(name);
                    }
                }
                for entry in &vtable.methods {
                    if let VtableMethod::Method(d) = entry {
                        if let Some(name) = interns.str(d.link_name) {
                            taken.insert(name);
                        }
                    }
                }
            }
            Body::Static(static_body) => {
                visit_const_fn_names(&static_body.init, interns, &mut |name| {
                    taken.insert(name);
                });
            }
            Body::Function(_) => {}
        }
    }
    taken
}

/// Checks whether any `String`-derived `&str` flows into a multi-`&str`-leaf provenance cone
/// (e.g. `Pair(s1.as_str(), s2.as_str())` passed to a helper that compares `p.0` and `p.1`),
/// or whether any function in that cone is address-taken / indirectly callable.
pub(super) fn check_multi_leaf_string_provenance<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    active_funcs: &[ActiveFunc<'a>],
    summaries: &SummaryTable<'a>,
    trigger_funcs: &BTreeSet<JsName>,
    func_from_string: &HashMap<&str, IndexVec<ValueId, bool>>,
) -> bool {
    let by_name: HashMap<&'a str, &ActiveFunc<'a>> = active_funcs
        .iter()
        .map(|af| (af.name.as_str(), af))
        .collect();
    let mut address_taken = collect_table_address_taken_funcs(table);

    let per_func = crate::par::map(active_funcs, |af| {
        let ty_table = &af.interns.types;
        let mut direct_callees: Vec<&'a str> = Vec::new();
        let mut fn_ptrs: Vec<&'a str> = Vec::new();
        for &b_idx in af.facts.flow.reached_blocks() {
            for op in af.func.blocks[b_idx].all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } => {
                        if let Some(callee) = af.interns.str(*link_name) {
                            direct_callees.push(callee);
                        }
                    }
                    OpKind::Const(tree) => {
                        visit_const_fn_names(tree, af.interns, &mut |name| {
                            fn_ptrs.push(name);
                        });
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v,
                        ..
                    } => {
                        let ty = ty_table.peeled(af.func.values[*v].ty);
                        if let Some(TypeKind::FnDef {
                            instance: Some(d), ..
                        }) = ty_table.get(ty).map(|d| &d.kind)
                        {
                            if let Some(name) = af.interns.str(d.link_name) {
                                fn_ptrs.push(name);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        direct_callees.sort_unstable();
        direct_callees.dedup();
        (direct_callees, fn_ptrs)
    });

    let mut callers_of: HashMap<&'a str, Vec<&ActiveFunc<'a>>> = HashMap::new();
    for (af, (direct_callees, fn_ptrs)) in active_funcs.iter().zip(per_func) {
        for callee in direct_callees {
            callers_of.entry(callee).or_default().push(af);
        }
        address_taken.extend(fn_ptrs);
    }

    // Collect every function in the upward provenance cone where parameters can carry multiple
    // `&str` leaves or observed provenance across arguments.
    let mut multi_leaf_cone: HashSet<&str> = HashSet::new();
    let mut queue: VecDeque<&str> = VecDeque::new();
    for name in trigger_funcs {
        if let Some(&af) = by_name.get(name.as_str()) {
            let sum = summaries.get(name.as_str());
            let needs_caller = func_param_str_leaves(af).is_many()
                || sum.is_some_and(|s| s.param_solo_obs != 0 || !s.param_pair_obs.is_empty());
            if needs_caller {
                if address_taken.contains(af.name.as_str()) {
                    return true;
                }
                if multi_leaf_cone.insert(af.name.as_str()) {
                    queue.push_back(af.name.as_str());
                }
            }
        }
    }
    let mut from_string_cache: HashMap<&str, IndexVec<ValueId, bool>> = HashMap::new();
    while let Some(callee_name) = queue.pop_front() {
        if let Some(callers) = callers_of.get(callee_name) {
            for &caller in callers {
                let fs: &IndexVec<ValueId, bool> = if let Some(v) =
                    func_from_string.get(caller.name.as_str())
                {
                    v
                } else {
                    from_string_cache
                        .entry(caller.name.as_str())
                        .or_insert_with(|| propagate_from_string(caller, &caller.facts, summaries))
                };
                // Check if `caller` passes a `from_string` value into `callee_name`.
                for &b_idx in caller.facts.flow.reached_blocks() {
                    for op in caller.func.blocks[b_idx].all_ops() {
                        if let OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            args,
                            ..
                        } = &op.kind
                        {
                            if caller.interns.str(*link_name) == Some(callee_name)
                                && args.iter().any(|&a| fs[a])
                            {
                                return true;
                            }
                        }
                    }
                }
                let sum = summaries.get(caller.name.as_str());
                let needs_caller = func_param_str_leaves(caller).is_many()
                    || sum.is_some_and(|s| s.param_solo_obs != 0 || !s.param_pair_obs.is_empty());
                if needs_caller {
                    if address_taken.contains(caller.name.as_str()) {
                        return true;
                    }
                    if multi_leaf_cone.insert(caller.name.as_str()) {
                        queue.push_back(caller.name.as_str());
                    }
                }
            }
        }
    }

    false
}

pub(super) fn propagate_demand_taint(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    std_crate_ids: &BTreeSet<u64>,
    summaries: &SummaryTable<'_>,
) -> (Vec<DemandTaint>, Vec<DemandTaint>) {
    propagate_taint::<DemandTaintPolicy>(af, facts, std_crate_ids, Some(summaries))
}

struct DemandSink<'a, 'b, 'c> {
    func: &'a Func,
    ty_table: &'a TypeTable,
    facts: &'a FuncFacts,
    val_taint: &'a [DemandTaint],
    addr_taint: &'a [DemandTaint],
    flags: &'a mut LazyFlags<'b, 'c>,
    b_num: u32,
    o_idx: usize,
    ignore_unsummarized_calls: bool,
}

impl DemandSink<'_, '_, '_> {
    #[expect(
        clippy::too_many_arguments,
        reason = "checks one demand pair with optional null-pointer guards, label, and sink callee"
    )]
    fn check_pair(
        &mut self,
        a: DemandTaint,
        b: DemandTaint,
        a_val: ValueId,
        b_val: ValueId,
        a_is_null: bool,
        b_is_null: bool,
        force_str_obs: bool,
        label: &str,
        sink_callee: Option<&str>,
    ) -> ControlFlow<DemandHit> {
        if a_is_null || b_is_null {
            return ControlFlow::Continue(());
        }
        if (a.is_tainted() || b.is_tainted()) && !same_single_str_bytes(a, b) {
            let may_observe_string = force_str_obs
                || a.is_str_raw_or_multi()
                || b.is_str_raw_or_multi()
                || self.flags.get(a_val)
                || self.flags.get(b_val);
            let monotone = a.is_str_raw_or_multi()
                || b.is_str_raw_or_multi()
                || (a.is_tainted() && b.is_tainted());
            return ControlFlow::Break(DemandHit {
                reason: format!(
                    "bb{}#op{}: {label} ({a:?} vs {b:?})",
                    self.b_num, self.o_idx
                ),
                may_observe_string,
                monotone,
                sink_callee: sink_callee.map(str::to_owned),
            });
        }
        ControlFlow::Continue(())
    }

    fn check_exposed_use(
        &mut self,
        vt: DemandTaint,
        ptr_val: ValueId,
        use_out: &AddrUseOutcome,
        solo_prefix: &str,
        pair_label: &str,
        sink_callee: Option<&str>,
    ) -> ControlFlow<DemandHit> {
        if use_out.escapes_or_solo || use_out.purely_returned {
            return ControlFlow::Break(DemandHit {
                reason: format!("bb{}#op{}: {solo_prefix} on {vt:?}", self.b_num, self.o_idx),
                may_observe_string: true,
                monotone: true,
                sink_callee: sink_callee.map(str::to_owned),
            });
        }
        for &partner in &use_out.pair_partners {
            self.check_pair(
                vt,
                self.addr_taint[partner.0 as usize],
                ptr_val,
                partner,
                false,
                self.facts.int_consts[partner.0 as usize] == Some(0),
                false,
                pair_label,
                sink_callee,
            )?;
        }
        ControlFlow::Continue(())
    }
}

impl ProvenanceOpSink for DemandSink<'_, '_, '_> {
    type Break = DemandHit;

    fn on_exposed_addr(
        &mut self,
        ptr_val: ValueId,
        exposed_res: ValueId,
    ) -> ControlFlow<DemandHit> {
        let vt = self.val_taint[ptr_val.0 as usize];
        if !vt.is_tainted() {
            return ControlFlow::Continue(());
        }
        let use_out = classify_exposed_addr_uses(self.func, self.facts, exposed_res);
        self.check_exposed_use(
            vt,
            ptr_val,
            &use_out,
            "PointerExposeProvenance",
            "exposed-address arithmetic/comparison",
            None,
        )
    }

    fn on_pair(
        &mut self,
        a: ValueId,
        b: ValueId,
        check_null: bool,
        force_str_obs: bool,
        label: &str,
    ) -> ControlFlow<DemandHit> {
        self.check_pair(
            self.val_taint[a.0 as usize],
            self.val_taint[b.0 as usize],
            a,
            b,
            check_null && self.facts.null_ptrs[a.0 as usize],
            check_null && self.facts.null_ptrs[b.0 as usize],
            force_str_obs,
            label,
            None,
        )
    }

    fn on_unsummarized_direct_call(
        &mut self,
        callee_name: &str,
        args: &[ValueId],
    ) -> ControlFlow<DemandHit> {
        if self.ignore_unsummarized_calls {
            return ControlFlow::Continue(());
        }
        // External/missing body: trigger if a direct `StrRaw` pointer escapes.
        if args
            .iter()
            .any(|a| self.val_taint[a.0 as usize].is_str_raw_or_multi())
        {
            return ControlFlow::Break(DemandHit {
                reason: format!(
                    "bb{}#op{}: StrRaw passed to unsummarized `{callee_name}`",
                    self.b_num, self.o_idx
                ),
                may_observe_string: true,
                monotone: false,
                sink_callee: Some(callee_name.to_owned()),
            });
        }
        ControlFlow::Continue(())
    }

    fn on_call_solo_arg(
        &mut self,
        callee_name: &str,
        arg_idx: usize,
        arg: ValueId,
    ) -> ControlFlow<DemandHit> {
        let at = self.val_taint[arg.0 as usize];
        if at.is_tainted() {
            return ControlFlow::Break(DemandHit {
                reason: format!(
                    "bb{}#op{}: call `{callee_name}` solo-observes arg{arg_idx} ({at:?})",
                    self.b_num, self.o_idx
                ),
                may_observe_string: true,
                monotone: true,
                sink_callee: Some(callee_name.to_owned()),
            });
        }
        ControlFlow::Continue(())
    }

    fn on_call_pair(
        &mut self,
        callee_name: &str,
        i: u8,
        ai: ValueId,
        j: u8,
        aj: ValueId,
    ) -> ControlFlow<DemandHit> {
        self.check_pair(
            self.val_taint[ai.0 as usize],
            self.val_taint[aj.0 as usize],
            ai,
            aj,
            self.facts.null_ptrs[ai.0 as usize],
            self.facts.null_ptrs[aj.0 as usize],
            false,
            &format!("call `{callee_name}` pair({i},{j})"),
            Some(callee_name),
        )?;
        // Also catch direct `(&str, &str)` provenance helpers like `str::substr_range`.
        if is_const_str_ref(self.ty_table, self.func.values[ai].ty)
            || is_const_str_ref(self.ty_table, self.func.values[aj].ty)
        {
            return ControlFlow::Break(DemandHit {
                reason: format!(
                    "bb{}#op{}: call `{callee_name}` compares `&str` provenance pair({i},{j})",
                    self.b_num, self.o_idx
                ),
                may_observe_string: self.flags.get(ai) || self.flags.get(aj),
                monotone: true,
                sink_callee: Some(callee_name.to_owned()),
            });
        }
        ControlFlow::Continue(())
    }

    fn on_call_ret_addr(
        &mut self,
        callee_name: &str,
        ret_addr_mask: u64,
        args: &[ValueId],
        res: ValueId,
    ) -> ControlFlow<DemandHit> {
        let any_tainted = args.iter().enumerate().take(64).any(|(i, a)| {
            (ret_addr_mask & (1u64 << i)) != 0 && self.val_taint[a.0 as usize].is_tainted()
        });
        if !any_tainted {
            return ControlFlow::Continue(());
        }
        let use_out = classify_exposed_addr_uses(self.func, self.facts, res);
        let solo_prefix = format!("exposed address from `{callee_name}`");
        let pair_label = format!("exposed address from `{callee_name}` pair");
        for (i, &a) in args.iter().enumerate().take(64) {
            if (ret_addr_mask & (1u64 << i)) == 0 {
                continue;
            }
            let at = self.val_taint[a.0 as usize];
            if at.is_tainted() {
                self.check_exposed_use(
                    at,
                    a,
                    &use_out,
                    &solo_prefix,
                    &pair_label,
                    Some(callee_name),
                )?;
            }
        }
        ControlFlow::Continue(())
    }

    fn on_other_op(&mut self, op: &Op) -> ControlFlow<DemandHit> {
        if let OpKind::Call {
            callee: RCallee::Indirect { .. } | RCallee::Virtual { .. } | RCallee::Foreign { .. },
            args,
            ..
        } = &op.kind
        {
            // Only `StrRaw` (an explicit raw pointer extracted from `&str`) escaping to an
            // indirect/foreign call triggers; `StrBytes` (`s.as_bytes()`) passed to `dyn
            // io::Write` / `Hasher::write` is ordinary byte I/O and must NOT trigger.
            if args
                .iter()
                .any(|a| self.val_taint[a.0 as usize].is_str_raw_or_multi())
            {
                return ControlFlow::Break(DemandHit {
                    reason: format!(
                        "bb{}#op{}: StrRaw passed to indirect/foreign callee",
                        self.b_num, self.o_idx
                    ),
                    may_observe_string: true,
                    monotone: true,
                    sink_callee: None,
                });
            }
        }
        ControlFlow::Continue(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-op demand sink check reads the enclosing function tables directly"
)]
pub(super) fn check_demand_op(
    func: &Func,
    interns: &Interns,
    ty_table: &TypeTable,
    facts: &FuncFacts,
    val_taint: &[DemandTaint],
    addr_taint: &[DemandTaint],
    flags: &mut LazyFlags<'_, '_>,
    summaries: &SummaryTable<'_>,
    b_idx: RBlockId,
    o_idx: usize,
    op: &Op,
) -> Option<DemandHit> {
    check_demand_op_with_policy(
        func, interns, ty_table, facts, val_taint, addr_taint, flags, summaries, b_idx, o_idx, op,
        false,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-op demand sink check reads the enclosing function tables directly"
)]
fn check_demand_op_with_policy(
    func: &Func,
    interns: &Interns,
    ty_table: &TypeTable,
    facts: &FuncFacts,
    val_taint: &[DemandTaint],
    addr_taint: &[DemandTaint],
    flags: &mut LazyFlags<'_, '_>,
    summaries: &SummaryTable<'_>,
    b_idx: RBlockId,
    o_idx: usize,
    op: &Op,
    ignore_unsummarized_calls: bool,
) -> Option<DemandHit> {
    let mut sink = DemandSink {
        func,
        ty_table,
        facts,
        val_taint,
        addr_taint,
        flags,
        b_num: b_idx.0,
        o_idx,
        ignore_unsummarized_calls,
    };
    match dispatch_op_sinks(interns, ty_table, Some(summaries), op, &mut sink) {
        ControlFlow::Break(hit) => Some(hit),
        ControlFlow::Continue(()) => None,
    }
}
