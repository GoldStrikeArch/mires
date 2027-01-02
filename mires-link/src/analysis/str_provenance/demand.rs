//! Phase 2 origin-sensitive demand detection and owned-`String` provenance tracking.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, CallSemantic, CastKind, ConstTree, GlobalReference, StandardOperation,
    VtableMethod,
};
use mires_object::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};

use crate::analysis::dataflow::{solve_ssa_dataflow, DataflowState, SsaFlowGraph, ValueTransfer};
use crate::analysis::graph::Lattice;
use crate::analysis::std_index::{visit_const_fn_names, visit_const_tree};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::ptr_key::TypeTableKey;

use super::summary::{
    classify_exposed_addr_uses, is_o1_non_materializing_byte_slice, ActiveFunc, AddrUseOutcome,
    FuncFacts, SummaryTable,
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
                af,
                (&val_taint, &addr_taint),
                &mut flags,
                summaries,
                (b_idx, o_idx),
                op,
            ) {
                hits.push(hit);
            }
        }
    }

    if hits.is_empty() {
        if let Some(hit) = detect_byte_loop_str_demand(af, summaries) {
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
                af,
                (&val_taint, &addr_taint),
                &mut flags,
                summaries,
                (b_idx, o_idx),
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
        if let Some(hit) = detect_byte_loop_str_demand(af, summaries) {
            hits.push(hit);
        }
    }
    hits
}

fn is_u8_slice_ref_or_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        value::kind(table, table.peeled(ty))
    else {
        return false;
    };
    matches!(
        value::kind(table, table.peeled(*pointee)),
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
    let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        value::kind(table, table.peeled(ty))
    else {
        return false;
    };
    matches!(
        value::kind(table, table.peeled(*pointee)),
        Some(TypeKind::Str)
    )
}

/// Iterative Tarjan SCC over reachable CFG blocks returning per-block loop SCC ids
/// (`Some(scc_idx)` iff the block belongs to a cycle of size > 1 or has a self-loop) together
/// with the total number of loop SCCs.
fn compute_loop_sccs(func: &Func, reached: &[RBlockId]) -> (Vec<Option<u32>>, u32) {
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
    let mut has_self_loop = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut scc_id: Vec<Option<u32>> = vec![None; n];
    let mut next_index = 0u32;
    let mut next_scc = 0u32;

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
        let mut succs = Vec::new();
        func.blocks[start_b].term.for_each_succ(|t| {
            let ti = t.0 as usize;
            if ti < n && is_reached[ti] {
                succs.push(ti);
            }
        });
        dfs.push((start, succs, 0));

        while let Some((v, succs, pos)) = dfs.last_mut() {
            let v = *v;
            if *pos < succs.len() {
                let w = succs[*pos];
                *pos += 1;
                if w == v {
                    has_self_loop[v] = true;
                }
                if index[w] == u32::MAX {
                    index[w] = next_index;
                    lowlink[w] = next_index;
                    next_index += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    let mut w_succs = Vec::new();
                    func.blocks[RBlockId(w as u32)].term.for_each_succ(|t| {
                        let ti = t.0 as usize;
                        if ti < n && is_reached[ti] {
                            w_succs.push(ti);
                        }
                    });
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
                    if scc.len() > 1 || (scc.len() == 1 && has_self_loop[scc[0]]) {
                        let id = next_scc;
                        next_scc += 1;
                        for w in scc {
                            scc_id[w] = Some(id);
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
    (scc_id, next_scc)
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
enum LoopStrSubslice {
    #[default]
    None,
    /// Derived from a dynamic `&str` subslice produced inside the loop within the current
    /// iteration.
    InLoop,
    /// Derived from an unbounded one-sided `&str` subslice (`&s[ix..]` / `&s[..ix]`) produced
    /// inside the loop, where converting to `&[u8]` in the same loop is quadratic (`O(N^2)`) on
    /// primitive JS strings.
    UnboundedInLoop,
    /// Carried across a loop back-edge (via a back-edge block parameter or a persistent
    /// `Cell`/`&mut` write reaching a read across a back-edge) into a subsequent iteration.
    LoopCarried,
}

impl LoopStrSubslice {
    fn join_from(&mut self, incoming: Self) -> bool {
        if incoming > *self {
            *self = incoming;
            true
        } else {
            false
        }
    }
}

fn root_key(root: Root) -> (u8, u32) {
    match root {
        Root::Cell(c) => (0, c.0),
        Root::Value(v) => (1, v.0),
    }
}

fn is_str_to_u8_slice_cast(op: &Op, ty_table: &TypeTable) -> Option<ValueId> {
    let OpKind::Cast {
        kind: CastKind::PtrToPtr | CastKind::Transmute,
        v,
        from,
        to,
    } = &op.kind
    else {
        return None;
    };
    (is_const_str_ref(ty_table, *from) && is_u8_slice_ref_or_ptr(ty_table, *to)).then_some(*v)
}

fn for_each_str_to_u8_sink<'a>(
    op: &Op,
    func: &Func,
    facts: &FuncFacts,
    interns: &'a Interns,
    ty_table: &TypeTable,
    summaries: &SummaryTable<'_>,
    mut f: impl FnMut(ValueId, Option<&'a str>),
) {
    if let Some(v) = is_str_to_u8_slice_cast(op, ty_table) {
        if !op
            .result
            .is_some_and(|res| is_o1_non_materializing_byte_slice(func, facts, res))
        {
            f(v, None);
        }
        return;
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        ..
    } = &op.kind
    {
        if let Some(callee_name) = interns.str(*link_name) {
            if let Some(csum) = summaries.get(callee_name) {
                let ret_o1 = csum.param_ret_str_bytes != 0
                    && op.result.is_some_and(|res| {
                        func.ty(res)
                            .is_some_and(|ty| is_u8_slice_ref_or_ptr(ty_table, ty))
                            && is_o1_non_materializing_byte_slice(func, facts, res)
                    });
                let ret_mask = if ret_o1 { 0 } else { csum.param_ret_str_bytes };
                let use_mask = csum.param_uses_str_bytes;
                if (ret_mask | use_mask) != 0 {
                    for (i, &a) in args.iter().enumerate().take(64) {
                        let bit = 1u64 << i;
                        if (use_mask & bit) != 0
                            || ((ret_mask & bit) != 0
                                && func.ty(a).is_some_and(|ty| is_const_str_ref(ty_table, ty)))
                        {
                            f(a, Some(callee_name));
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn is_unbounded_one_sided_str_range(
    op: &Op,
    func: &Func,
    interns: &Interns,
    ty_table: &TypeTable,
) -> bool {
    let OpKind::Call {
        args,
        semantic: CallSemantic::Standard(StandardOperation::StrIndex | StandardOperation::StrGet),
        ..
    } = &op.kind
    else {
        return false;
    };
    let Some(&range_arg) = args.get(1) else {
        return false;
    };
    let Some(range_ty) = func.ty(range_arg) else {
        return false;
    };
    let range_ty = ty_table.peeled(range_ty);
    let Some(fields) = ty_table.struct_fields(range_ty) else {
        return false;
    };
    let [field] = fields else {
        return false;
    };
    matches!(
        value::key_name(interns, field.key).as_deref(),
        Some("start" | "end")
    )
}

fn is_dynamic_str_subslice_op(
    op: &Op,
    func: &Func,
    interns: &Interns,
    ty_table: &TypeTable,
) -> bool {
    match &op.kind {
        OpKind::Cast { kind, from, to, .. } => {
            matches!(kind, CastKind::PtrToPtr | CastKind::Transmute)
                && is_u8_slice_ref_or_ptr(ty_table, *from)
                && is_str_ref_or_ptr(ty_table, *to)
        }
        OpKind::SliceView { .. } => op
            .result
            .and_then(|res| func.ty(res))
            .is_some_and(|r_ty| is_str_ref_or_ptr(ty_table, r_ty)),
        OpKind::Call { semantic, .. } => matches!(
            semantic,
            CallSemantic::Standard(
                StandardOperation::StrIndex
                    | StandardOperation::StrGet
                    | StandardOperation::StrSliceUnchecked
                    | StandardOperation::StrTrim
                    | StandardOperation::StrTrimStart
                    | StandardOperation::StrTrimEnd
                    | StandardOperation::StrStripPrefix
                    | StandardOperation::StrStripSuffix,
            )
        ),
        OpKind::Intrinsic { name, args, .. } => {
            interns.str(*name) == Some("transmute")
                && args
                    .first()
                    .and_then(|a| func.ty(*a))
                    .is_some_and(|a_ty| is_u8_slice_ref_or_ptr(ty_table, a_ty))
                && op
                    .result
                    .and_then(|res| func.ty(res))
                    .is_some_and(|r_ty| is_str_ref_or_ptr(ty_table, r_ty))
        }
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => false,
    }
}

pub(super) fn ty_carries_str_subslice(
    table: &TypeTable,
    ty: TypeId,
    cache: &mut BTreeMap<TypeId, bool>,
) -> bool {
    let root = table.peeled(ty);
    if let Some(&cached) = cache.get(&root) {
        return cached;
    }
    let mut visited = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        let peeled = table.peeled(cur);
        if let Some(&cached) = cache.get(&peeled) {
            if cached {
                cache.insert(root, true);
                return true;
            }
            continue;
        }
        if is_str_ref_or_ptr(table, peeled) {
            cache.insert(peeled, true);
            cache.insert(root, true);
            return true;
        }
        if !visited.insert(peeled) {
            continue;
        }
        let Some(desc) = table.get(peeled) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                stack.push(*pointee);
            }
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                stack.push(*element);
            }
            TypeKind::Adt { kind, .. } => {
                if !is_owned_string(table, peeled) {
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            stack.extend(fields.iter().map(|f| f.ty));
                        }
                        AdtKind::Enum { variants, .. } => {
                            for v in variants {
                                stack.extend(v.fields.iter().map(|f| f.ty));
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
    // Every node in `visited` was fully expanded without reaching `is_str_ref_or_ptr`.
    for v in visited {
        cache.insert(v, false);
    }
    false
}

struct ByteLoopAnalyzer<'a> {
    func: &'a Func,
    interns: &'a Interns,
    facts: &'a FuncFacts,
    flow: &'a SsaFlowGraph,
    scc_id: Vec<Option<u32>>,
    rpo_pos: Vec<u32>,
    copy_move_origin: Vec<ValueId>,
    def_cell_load: Vec<Option<CellId>>,
    whole_root_ptr: Vec<Option<Root>>,
    param_owner: Vec<Option<(RBlockId, usize)>>,
    ptr_is_offset: Vec<bool>,
    ty_str_cache: BTreeMap<TypeId, bool>,
    reach_cache: BTreeMap<(RBlockId, usize, u8, u32), bool>,
}

impl<'a> ByteLoopAnalyzer<'a> {
    fn new(af: &'a ActiveFunc<'a>, scc_id: Vec<Option<u32>>, rpo_pos: Vec<u32>) -> Self {
        let func = af.func;
        let facts = &af.facts;
        let flow = &facts.flow;
        let n_vals = func.values.len();
        let mut direct_copy: Vec<Option<ValueId>> = vec![None; n_vals];
        let mut raw_cell_load: Vec<Option<CellId>> = vec![None; n_vals];
        let mut raw_whole_ptr: Vec<Option<Root>> = vec![None; n_vals];
        let mut param_owner: Vec<Option<(RBlockId, usize)>> = vec![None; n_vals];
        let mut ptr_is_offset: Vec<bool> = vec![false; n_vals];

        for &b_idx in flow.reached_blocks() {
            let block = &func.blocks[b_idx];
            for (pi, &p) in block.params.iter().enumerate() {
                if let Some(slot) = param_owner.get_mut(p.0 as usize) {
                    *slot = Some((b_idx, pi));
                }
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                let r_i = res.0 as usize;
                if r_i >= n_vals {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) => direct_copy[r_i] = Some(*v),
                    OpKind::CellLoad(c) => raw_cell_load[r_i] = Some(*c),
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        if (path.is_empty() && matches!(root, Root::Cell(_)))
                            || (matches!(root, Root::Value(_)) && path.as_slice() == [Proj::Deref])
                        {
                            raw_whole_ptr[r_i] = Some(*root);
                        }
                    }
                    OpKind::Binary { op: bop, r, .. } => {
                        if *bop == BinaryOp::Offset
                            && facts.int_consts.get(r.0 as usize).copied().flatten() != Some(0)
                        {
                            ptr_is_offset[r_i] = true;
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        if matches!(af.interns.str(*name), Some("offset" | "arith_offset"))
                            && args
                                .get(1)
                                .and_then(|o| facts.int_consts.get(o.0 as usize).copied().flatten())
                                != Some(0)
                        {
                            ptr_is_offset[r_i] = true;
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellStore { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
        }

        loop {
            let mut changed = false;
            for &b_idx in flow.reached_blocks() {
                for op in func.blocks[b_idx].all_ops() {
                    let Some(res) = op.result else { continue };
                    let r_i = res.0 as usize;
                    if r_i >= n_vals || ptr_is_offset[r_i] {
                        continue;
                    }
                    let src = match &op.kind {
                        OpKind::Copy(v) | OpKind::Move(v) | OpKind::Cast { v, .. } => *v,
                        OpKind::Const(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::CellStore { .. }
                        | OpKind::BorrowView { .. }
                        | OpKind::RawView { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => continue,
                    };
                    if ptr_is_offset.get(src.0 as usize).copied().unwrap_or(false) {
                        ptr_is_offset[r_i] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut copy_move_origin: Vec<ValueId> = (0..n_vals).map(|i| ValueId(i as u32)).collect();
        for (i, origin) in copy_move_origin.iter_mut().enumerate() {
            let mut cur = ValueId(i as u32);
            for _ in 0..32 {
                match direct_copy.get(cur.0 as usize).copied().flatten() {
                    Some(next) if next != cur => cur = next,
                    Some(_) | None => break,
                }
            }
            *origin = cur;
        }

        let mut def_cell_load = vec![None; n_vals];
        let mut whole_root_ptr = vec![None; n_vals];
        for i in 0..n_vals {
            let orig = copy_move_origin[i].0 as usize;
            def_cell_load[i] = raw_cell_load.get(orig).copied().flatten();
            whole_root_ptr[i] = raw_whole_ptr.get(orig).copied().flatten().map(|r| match r {
                Root::Cell(c) => Root::Cell(c),
                Root::Value(v) => {
                    Root::Value(copy_move_origin.get(v.0 as usize).copied().unwrap_or(v))
                }
            });
        }

        Self {
            func,
            interns: af.interns,
            facts,
            flow,
            scc_id,
            rpo_pos,
            copy_move_origin,
            def_cell_load,
            whole_root_ptr,
            param_owner,
            ptr_is_offset,
            ty_str_cache: BTreeMap::new(),
            reach_cache: BTreeMap::new(),
        }
    }

    #[inline]
    fn canonical_val(&self, v: ValueId) -> ValueId {
        self.copy_move_origin
            .get(v.0 as usize)
            .copied()
            .unwrap_or(v)
    }

    fn resolve_root(&self, mut v: ValueId) -> Root {
        for _ in 0..32 {
            v = self.canonical_val(v);
            if let Some(c) = self.def_cell_load.get(v.0 as usize).copied().flatten() {
                return Root::Cell(c);
            }
            match self.flow.alias(v) {
                Some(Root::Cell(c)) => return Root::Cell(c),
                Some(Root::Value(next)) => {
                    let next = self.canonical_val(next);
                    if next == v {
                        return Root::Value(v);
                    }
                    v = next;
                }
                None => return Root::Value(v),
            }
        }
        Root::Value(v)
    }

    fn resolve_root_from_root(&self, root: Root) -> Root {
        match root {
            Root::Cell(c) => Root::Cell(c),
            Root::Value(v) => self.resolve_root(v),
        }
    }

    fn val_ty_carries_str(&mut self, v: ValueId) -> bool {
        let Some(ty) = self.func.ty(v) else {
            return false;
        };
        ty_carries_str_subslice(&self.interns.types, ty, &mut self.ty_str_cache)
    }

    fn ty_carries_str(&mut self, ty: TypeId) -> bool {
        ty_carries_str_subslice(&self.interns.types, ty, &mut self.ty_str_cache)
    }

    fn op_reads_root(&self, op: &Op, target_root: Root) -> bool {
        match &op.kind {
            OpKind::CellLoad(cell) => matches!(target_root, Root::Cell(c) if *cell == c),
            OpKind::Deref(ptr) => self.resolve_root(*ptr) == target_root,
            OpKind::Field { base, .. } => match target_root {
                Root::Cell(c) => {
                    self.def_cell_load.get(base.0 as usize).copied().flatten() == Some(c)
                }
                Root::Value(r) => {
                    self.canonical_val(*base) == r || self.resolve_root(*base) == Root::Value(r)
                }
            },
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => false,
        }
    }

    fn op_kills_root(&self, op: &Op, target_root: Root) -> bool {
        if matches!(target_root, Root::Value(r) if op.result == Some(r)) {
            return true;
        }
        match &op.kind {
            OpKind::CellAlloc(cell) | OpKind::CellStore { cell, .. } => {
                matches!(target_root, Root::Cell(c) if *cell == c)
            }
            OpKind::StoreThrough { ptr, .. } => match target_root {
                Root::Cell(c) => {
                    self.whole_root_ptr.get(ptr.0 as usize).copied().flatten()
                        == Some(Root::Cell(c))
                }
                Root::Value(r) => {
                    self.canonical_val(*ptr) == r
                        || self.whole_root_ptr.get(ptr.0 as usize).copied().flatten()
                            == Some(Root::Value(r))
                }
            },
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellLoad(_)
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => false,
        }
    }

    /// Returns whether a write to `target_root` at `(write_block, write_op_idx)` inside
    /// `target_scc` can reach a read of `target_root` inside `target_scc` after crossing a DFS
    /// back-edge (`rpo_pos[succ] <= rpo_pos[b]`) without first being killed by an unconditional
    /// overwrite or fresh allocation.
    fn write_reaches_read_across_back_edge(
        &mut self,
        target_scc: u32,
        write_block: RBlockId,
        write_op_idx: usize,
        target_root: Root,
    ) -> bool {
        let (rk_tag, rk_id) = root_key(target_root);
        let key = (write_block, write_op_idx, rk_tag, rk_id);
        if let Some(&cached) = self.reach_cache.get(&key) {
            return cached;
        }

        let target_param = match target_root {
            Root::Value(r) => self.param_owner.get(r.0 as usize).copied().flatten(),
            Root::Cell(_) => None,
        };
        let mut visited_whole = vec![[false; 2]; self.func.blocks.len()];
        let mut worklist: Vec<(RBlockId, usize, bool)> =
            vec![(write_block, write_op_idx + 1, false)];
        let mut reached_read = false;

        while let Some((b, start_op, crossed)) = worklist.pop() {
            let mut killed = false;
            for op in self.func.blocks[b].all_ops().skip(start_op) {
                if crossed && self.op_reads_root(op, target_root) {
                    reached_read = true;
                    break;
                }

                if self.op_kills_root(op, target_root) {
                    killed = true;
                    break;
                }
            }
            if reached_read {
                break;
            }
            if killed {
                continue;
            }

            let b_rpo = self.rpo_pos[b.0 as usize];
            self.func.blocks[b].term.for_each_target(|target| {
                let succ = target.block;
                let si = succ.0 as usize;
                if self.scc_id.get(si).copied().flatten() != Some(target_scc) {
                    return;
                }
                if let (Some((pb, pi)), Root::Value(r)) = (target_param, target_root) {
                    if succ == pb
                        && !target
                            .args
                            .get(pi)
                            .is_some_and(|&arg| self.canonical_val(arg) == r)
                    {
                        return;
                    }
                }
                let next_crossed = crossed || self.rpo_pos[si] <= b_rpo;
                let ci = usize::from(next_crossed);
                if !visited_whole[si][ci] {
                    visited_whole[si][ci] = true;
                    worklist.push((succ, 0, next_crossed));
                }
            });
        }

        self.reach_cache.insert(key, reached_read);
        reached_read
    }

    fn scc_has_loop_carried_subslice_as_bytes(
        &mut self,
        target_scc: u32,
        blocks: &[RBlockId],
        summaries: &SummaryTable<'_>,
    ) -> Option<Option<String>> {
        let mut val_state = vec![LoopStrSubslice::None; self.func.values.len()];
        let mut cell_state = vec![LoopStrSubslice::None; self.func.cells.len()];

        loop {
            let mut changed = false;
            for &b_idx in blocks {
                let block = &self.func.blocks[b_idx];
                for (o_idx, op) in block.all_ops().enumerate() {
                    // 1. Propagate writes into cells and external `&mut`/indirect roots.
                    match &op.kind {
                        OpKind::CellStore { cell, v } => {
                            let incoming = val_state[v.0 as usize];
                            if incoming >= LoopStrSubslice::InLoop {
                                let next = if incoming == LoopStrSubslice::LoopCarried
                                    || self.write_reaches_read_across_back_edge(
                                        target_scc,
                                        b_idx,
                                        o_idx,
                                        Root::Cell(*cell),
                                    ) {
                                    LoopStrSubslice::LoopCarried
                                } else {
                                    incoming
                                };
                                changed |= cell_state[cell.0 as usize].join_from(next);
                            }
                        }
                        OpKind::StoreThrough { ptr, v } => {
                            let incoming = val_state[v.0 as usize];
                            if incoming >= LoopStrSubslice::InLoop {
                                let root = self.resolve_root(*ptr);
                                let next = if incoming == LoopStrSubslice::LoopCarried
                                    || self.write_reaches_read_across_back_edge(
                                        target_scc, b_idx, o_idx, root,
                                    ) {
                                    LoopStrSubslice::LoopCarried
                                } else {
                                    incoming
                                };
                                match root {
                                    Root::Cell(c) => {
                                        changed |= cell_state[c.0 as usize].join_from(next);
                                    }
                                    Root::Value(r) => {
                                        changed |= val_state[r.0 as usize].join_from(next);
                                    }
                                }
                            }
                        }
                        OpKind::SetField { base, v, .. } => {
                            let incoming = val_state[v.0 as usize];
                            if incoming >= LoopStrSubslice::InLoop && self.val_ty_carries_str(*base)
                            {
                                let canon = self.canonical_val(*base);
                                let val_root = Root::Value(canon);
                                let next_val = if incoming == LoopStrSubslice::LoopCarried
                                    || self.write_reaches_read_across_back_edge(
                                        target_scc, b_idx, o_idx, val_root,
                                    ) {
                                    LoopStrSubslice::LoopCarried
                                } else {
                                    incoming
                                };
                                changed |= val_state[canon.0 as usize].join_from(next_val);
                                if let Some(c) =
                                    self.def_cell_load.get(base.0 as usize).copied().flatten()
                                {
                                    let next_cell = if incoming == LoopStrSubslice::LoopCarried
                                        || self.write_reaches_read_across_back_edge(
                                            target_scc,
                                            b_idx,
                                            o_idx,
                                            Root::Cell(c),
                                        ) {
                                        LoopStrSubslice::LoopCarried
                                    } else {
                                        incoming
                                    };
                                    changed |= cell_state[c.0 as usize].join_from(next_cell);
                                }
                            }
                        }
                        OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::BorrowView { .. }
                        | OpKind::RawView { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => {}
                    }

                    // 2. Compute op result taint.
                    if let Some(res) = op.result {
                        let produced = self.transfer_op_result(op, res, &val_state, &cell_state);
                        changed |= val_state[res.0 as usize].join_from(produced);
                    }

                    // 3. Sink: `&str -> &[u8]` (inline or interprocedural) inside `target_scc`
                    //    consuming a loop-carried or unbounded one-sided dynamic `&str` subslice.
                    let mut hit_sink: Option<Option<String>> = None;
                    for_each_str_to_u8_sink(
                        op,
                        self.func,
                        self.facts,
                        self.interns,
                        &self.interns.types,
                        summaries,
                        |src, sink_callee| {
                            if hit_sink.is_none()
                                && val_state[src.0 as usize] >= LoopStrSubslice::UnboundedInLoop
                            {
                                hit_sink = Some(sink_callee.map(str::to_owned));
                            }
                        },
                    );
                    if let Some(sink_callee) = hit_sink {
                        return Some(sink_callee);
                    }
                }

                // 4. Propagate block-parameter edges within `target_scc`; ONLY DFS back-edges
                //    (`rpo_pos[dst] <= rpo_pos[b_idx]`) promote `InLoop -> LoopCarried`.
                let b_rpo = self.rpo_pos[b_idx.0 as usize];
                block.term.for_each_target(|target| {
                    let dst = target.block;
                    let di = dst.0 as usize;
                    if self.scc_id.get(di).copied().flatten() != Some(target_scc)
                        || target.args.is_empty()
                    {
                        return;
                    }
                    let is_back_edge = self.rpo_pos[di] <= b_rpo;
                    for (&param, &arg) in
                        self.func.blocks[dst].params.iter().zip(target.args.iter())
                    {
                        let incoming = val_state[arg.0 as usize];
                        if incoming >= LoopStrSubslice::InLoop {
                            let next = if is_back_edge {
                                LoopStrSubslice::LoopCarried
                            } else {
                                incoming
                            };
                            changed |= val_state[param.0 as usize].join_from(next);
                        }
                    }
                });
            }
            if !changed {
                break;
            }
        }

        None
    }

    fn transfer_op_result(
        &mut self,
        op: &Op,
        res: ValueId,
        val_state: &[LoopStrSubslice],
        cell_state: &[LoopStrSubslice],
    ) -> LoopStrSubslice {
        let root_state = |root: Root| match root {
            Root::Cell(c) => cell_state[c.0 as usize],
            Root::Value(v) => val_state[v.0 as usize],
        };
        if is_dynamic_str_subslice_op(op, self.func, self.interns, &self.interns.types) {
            let mut produced = if is_unbounded_one_sided_str_range(
                op,
                self.func,
                self.interns,
                &self.interns.types,
            ) {
                LoopStrSubslice::UnboundedInLoop
            } else {
                LoopStrSubslice::InLoop
            };
            if let OpKind::SliceView { ptr, .. } = &op.kind {
                if self.ptr_is_offset[ptr.0 as usize] {
                    produced = produced.max(val_state[ptr.0 as usize]);
                }
            } else if let OpKind::Call { args, .. } = &op.kind {
                for &a in args {
                    if self.val_ty_carries_str(a) {
                        produced = produced.max(val_state[a.0 as usize]);
                    }
                }
            }
            return produced;
        }
        match &op.kind {
            OpKind::Copy(v) | OpKind::Move(v) => val_state[v.0 as usize],
            OpKind::CellLoad(c) => {
                if self.val_ty_carries_str(res) {
                    cell_state[c.0 as usize]
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::Deref(v) => {
                if self.val_ty_carries_str(res) {
                    let root = self.resolve_root(*v);
                    val_state[v.0 as usize].max(root_state(root))
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::BorrowView { root, .. } | OpKind::RawView { root, .. } => {
                if self.val_ty_carries_str(res) {
                    root_state(self.resolve_root_from_root(*root))
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::Field { base, .. } => {
                if self.val_ty_carries_str(res) {
                    let mut st = val_state[base.0 as usize];
                    let canon = self.canonical_val(*base);
                    st = st.max(val_state[canon.0 as usize]);
                    if let Some(c) = self.def_cell_load.get(base.0 as usize).copied().flatten() {
                        st = st.max(cell_state[c.0 as usize]);
                    }
                    st
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::Aggregate { ty, fields, .. } => {
                if self.ty_carries_str(*ty) {
                    fields.iter().fold(LoopStrSubslice::None, |acc, &f| {
                        acc.max(val_state[f.0 as usize])
                    })
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::Repeat { v, .. } => {
                if self.val_ty_carries_str(res) {
                    val_state[v.0 as usize]
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::Cast { v, to, .. } => {
                if self.ty_carries_str(*to) {
                    val_state[v.0 as usize]
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::Call { args, .. } => {
                if self.val_ty_carries_str(res) {
                    let mut produced = LoopStrSubslice::None;
                    for &a in args {
                        if self.val_ty_carries_str(a) {
                            produced = produced.max(val_state[a.0 as usize]);
                        }
                    }
                    produced
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::Binary { op: bop, l, .. } => {
                if *bop == BinaryOp::Offset && self.val_ty_carries_str(res) {
                    val_state[l.0 as usize]
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::Intrinsic { name, args, .. } => {
                if matches!(
                    self.interns.str(*name),
                    Some("transmute" | "offset" | "arith_offset")
                ) && self.val_ty_carries_str(res)
                {
                    args.first()
                        .copied()
                        .map_or(LoopStrSubslice::None, |a| val_state[a.0 as usize])
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::NativeRc(rc) => {
                if self.val_ty_carries_str(res) {
                    let mut produced = LoopStrSubslice::None;
                    rc.for_each_use(|a| {
                        if self.val_ty_carries_str(a) {
                            produced = produced.max(val_state[a.0 as usize]);
                        }
                    });
                    produced
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::NativeVec(nv) => {
                if self.val_ty_carries_str(res) {
                    let mut produced = LoopStrSubslice::None;
                    nv.action.for_each_use(|a| {
                        if self.val_ty_carries_str(a) {
                            produced = produced.max(val_state[a.0 as usize]);
                        }
                    });
                    produced
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::SoaVec(soa) => {
                if self.val_ty_carries_str(res) {
                    let mut produced = LoopStrSubslice::None;
                    soa.action.for_each_use(|a| {
                        if self.val_ty_carries_str(a) {
                            produced = produced.max(val_state[a.0 as usize]);
                        }
                    });
                    produced
                } else {
                    LoopStrSubslice::None
                }
            }
            OpKind::Const(_)
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::SliceView { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Unary { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => LoopStrSubslice::None,
        }
    }
}

/// Detects non-stdlib byte-oriented `&str` parsers/scanners where a dynamic `&str` subslice
/// produced inside a loop is loop-carried across a back-edge (via block parameter, persistent
/// `Cell`, or `&mut` storage) into a `&str -> &[u8]` (`str::as_bytes`) conversion in the same
/// loop, where primitive JS-string `&str` lowering incurs quadratic byte-copying / `SlicedString`
/// comparison overhead.
///
/// Emits a strictly monotone `FatDecoupled` hit (`may_observe_string: false`) so universal
/// `NativeString` remains enabled and `FatStrRegion` scopes fat `&str` to the parser region.
fn detect_byte_loop_str_demand(
    af: &ActiveFunc<'_>,
    summaries: &SummaryTable<'_>,
) -> Option<DemandHit> {
    let func = af.func;
    let ty_table = &af.interns.types;
    let reached = af.facts.flow.reached_blocks();
    let (scc_id, scc_count) = compute_loop_sccs(func, reached);
    if scc_count == 0 {
        return None;
    }

    let mut rpo_pos = vec![u32::MAX; func.blocks.len()];
    let mut scc_blocks: Vec<Vec<RBlockId>> = vec![Vec::new(); scc_count as usize];
    let mut scc_has_as_bytes = vec![false; scc_count as usize];
    let mut scc_has_subslice = vec![false; scc_count as usize];

    for (pos, &b_idx) in reached.iter().enumerate() {
        let bi = b_idx.0 as usize;
        if bi >= rpo_pos.len() {
            continue;
        }
        rpo_pos[bi] = pos as u32;
        let Some(scc) = scc_id[bi] else { continue };
        let si = scc as usize;
        scc_blocks[si].push(b_idx);
        for op in func.blocks[b_idx].all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } = &op.kind
            {
                if let Some(callee_name) = af.interns.str(*link_name) {
                    if summaries
                        .get(callee_name)
                        .is_some_and(|s| s.has_unbounded_subslice_as_bytes)
                    {
                        return Some(DemandHit {
                            reason: "loop calling unbounded &str subslice -> &[u8] helper"
                                .to_owned(),
                            may_observe_string: false,
                            monotone: true,
                            sink_callee: Some(callee_name.to_owned()),
                        });
                    }
                }
            }
            for_each_str_to_u8_sink(
                op,
                func,
                &af.facts,
                af.interns,
                ty_table,
                summaries,
                |_, _| {
                    scc_has_as_bytes[si] = true;
                },
            );
            if is_dynamic_str_subslice_op(op, func, af.interns, ty_table) {
                scc_has_subslice[si] = true;
            }
        }
    }

    let candidate_sccs: Vec<u32> = (0..scc_count)
        .filter(|&s| scc_has_as_bytes[s as usize] && scc_has_subslice[s as usize])
        .collect();
    if candidate_sccs.is_empty() {
        return None;
    }

    let mut analyzer = ByteLoopAnalyzer::new(af, scc_id, rpo_pos);
    for target_scc in candidate_sccs {
        if let Some(sink_callee) = analyzer.scc_has_loop_carried_subslice_as_bytes(
            target_scc,
            &scc_blocks[target_scc as usize],
            summaries,
        ) {
            return Some(DemandHit {
                reason: "loop &str -> &[u8] with dynamic &str subslice".to_owned(),
                may_observe_string: false,
                monotone: true,
                sink_callee,
            });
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
            OpKind::Const(tree) => {
                self.mode == BoolOriginMode::ConstOrStaticStr && tree_has_const_or_static_str(tree)
            }
            OpKind::Copy(v)
            | OpKind::Move(v)
            | OpKind::Deref(v)
            | OpKind::Field { base: v, .. }
            | OpKind::SliceView { ptr: v, .. }
            | OpKind::Cast { v, .. } => *state.val(*v),
            OpKind::CellLoad(c) => *state.cell(*c),
            OpKind::BorrowView { root, .. } | OpKind::RawView { root, .. } => *state.root(*root),
            OpKind::Binary { op: bop, l, .. } => *bop == BinaryOp::Offset && *state.val(*l),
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
            OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Unary { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => false,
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

pub(super) fn propagate_from_string(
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

    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Many, _) | (_, Self::Many) => Self::Many,
            (Self::One, _) | (_, Self::One) => Self::One,
            (Self::Zero, Self::Zero) => Self::Zero,
        }
    }

    fn many_if_nonzero(self) -> Self {
        if self == Self::Zero {
            Self::Zero
        } else {
            Self::Many
        }
    }

    pub(super) fn is_many(self) -> bool {
        self == Self::Many
    }
}

#[derive(Default)]
pub(super) struct StrLeafCache<'a> {
    by_table: BTreeMap<TypeTableKey<'a>, BTreeMap<TypeId, StrLeafCount>>,
}

fn for_each_str_leaf_child(table: &TypeTable, peeled: TypeId, mut visit: impl FnMut(TypeId)) {
    if is_const_str_ref(table, peeled) {
        return;
    }
    let Some(kind) = table.get(peeled).map(|d| &d.kind) else {
        return;
    };
    match kind {
        TypeKind::Reference { pointee, mutable } => {
            if !(*mutable && value::is_str(table, *pointee)) {
                visit(table.peeled(*pointee));
            }
        }
        TypeKind::RawPointer { pointee, .. } => visit(table.peeled(*pointee)),
        TypeKind::Closure { upvars, .. } => {
            for &u in upvars {
                visit(table.peeled(u));
            }
        }
        TypeKind::Slice(elem) => visit(table.peeled(*elem)),
        TypeKind::Array { element, length } => {
            if *length > 0 {
                visit(table.peeled(*element));
            }
        }
        TypeKind::Tuple(elems) => {
            for &e in elems {
                visit(table.peeled(e));
            }
        }
        TypeKind::Adt { kind, args, .. } => {
            if is_owned_string(table, peeled) {
                return;
            }
            match kind {
                AdtKind::Opaque => {
                    for &a in args {
                        visit(table.peeled(a));
                    }
                }
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for f in fields {
                        visit(table.peeled(f.ty));
                    }
                }
                AdtKind::Enum { variants, .. } if variants.is_empty() => {
                    for &a in args {
                        visit(table.peeled(a));
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            visit(table.peeled(f.ty));
                        }
                    }
                }
            }
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => {}
    }
}

fn eval_str_leaf_count(
    table: &TypeTable,
    peeled: TypeId,
    mut lookup: impl FnMut(TypeId) -> StrLeafCount,
) -> StrLeafCount {
    if is_const_str_ref(table, peeled) {
        return StrLeafCount::One;
    }
    let Some(kind) = table.get(peeled).map(|d| &d.kind) else {
        return StrLeafCount::Zero;
    };
    match kind {
        TypeKind::Str => StrLeafCount::One,
        TypeKind::Reference { pointee, mutable } => {
            if *mutable && value::is_str(table, *pointee) {
                StrLeafCount::Zero
            } else {
                lookup(table.peeled(*pointee))
            }
        }
        TypeKind::RawPointer { pointee, .. } => lookup(table.peeled(*pointee)).many_if_nonzero(),
        TypeKind::Closure { upvars, .. } => {
            let mut acc = StrLeafCount::Zero;
            for &u in upvars {
                acc = acc.add(lookup(table.peeled(u)));
                if acc.is_many() {
                    break;
                }
            }
            acc
        }
        TypeKind::Dynamic { .. } => StrLeafCount::Many,
        TypeKind::Slice(elem) => lookup(table.peeled(*elem)).many_if_nonzero(),
        TypeKind::Array { element, length } => {
            if *length == 0 {
                StrLeafCount::Zero
            } else {
                let inner = lookup(table.peeled(*element));
                if *length == 1 {
                    inner
                } else {
                    inner.many_if_nonzero()
                }
            }
        }
        TypeKind::Tuple(elems) => {
            let mut acc = StrLeafCount::Zero;
            for &e in elems {
                acc = acc.add(lookup(table.peeled(e)));
                if acc.is_many() {
                    break;
                }
            }
            acc
        }
        TypeKind::Adt { kind, args, .. } => {
            if is_owned_string(table, peeled) {
                StrLeafCount::Zero
            } else {
                match kind {
                    AdtKind::Opaque => {
                        for &a in args {
                            if lookup(table.peeled(a)) != StrLeafCount::Zero {
                                return StrLeafCount::Many;
                            }
                        }
                        StrLeafCount::Zero
                    }
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        let mut acc = StrLeafCount::Zero;
                        for f in fields {
                            acc = acc.add(lookup(table.peeled(f.ty)));
                            if acc.is_many() {
                                break;
                            }
                        }
                        acc
                    }
                    AdtKind::Enum { variants, .. } if variants.is_empty() => {
                        for &a in args {
                            if lookup(table.peeled(a)) != StrLeafCount::Zero {
                                return StrLeafCount::Many;
                            }
                        }
                        StrLeafCount::Zero
                    }
                    AdtKind::Enum { variants, .. } => {
                        let mut worst = StrLeafCount::Zero;
                        for v in variants {
                            let mut v_count = StrLeafCount::Zero;
                            for f in &v.fields {
                                v_count = v_count.add(lookup(table.peeled(f.ty)));
                                if v_count.is_many() {
                                    break;
                                }
                            }
                            worst = worst.join(v_count);
                            if worst.is_many() {
                                break;
                            }
                        }
                        worst
                    }
                }
            }
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => StrLeafCount::Zero,
    }
}

/// Computes the least fixed point of `StrLeafCount` on the finite monotone lattice
/// `Zero < One < Many` over the closed uncached reachable subgraph of `ty`.
///
/// Using an iterative worklist over reverse edges guarantees $O(|V| + |E|)$ time and zero stack
/// recursion even on mutually recursive AST enums (e.g. `sqlparser::ast::Statement`).
pub(super) fn count_type_str_leaves_cached(
    table: &TypeTable,
    ty: TypeId,
    cache: &mut BTreeMap<TypeId, StrLeafCount>,
) -> StrLeafCount {
    let root = table.peeled(ty);
    if let Some(&cached) = cache.get(&root) {
        return cached;
    }

    // 1. Collect the closed uncached reachable subgraph and its reverse edges iteratively.
    let mut nodes: Vec<TypeId> = vec![root];
    let mut node_idx: BTreeMap<TypeId, usize> = BTreeMap::new();
    node_idx.insert(root, 0);
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new()];

    let mut cursor = 0;
    while cursor < nodes.len() {
        let cur = nodes[cursor];
        for_each_str_leaf_child(table, cur, |child| {
            if cache.contains_key(&child) {
                return;
            }
            let ci = match node_idx.get(&child) {
                Some(&idx) => idx,
                None => {
                    let idx = nodes.len();
                    nodes.push(child);
                    dependents.push(Vec::new());
                    node_idx.insert(child, idx);
                    idx
                }
            };
            if dependents[ci].last() != Some(&cursor) {
                dependents[ci].push(cursor);
            }
        });
        cursor += 1;
    }

    // 2. Compute the least fixed point starting from `Zero`. Each node can increase at most twice
    //    (`Zero -> One -> Many`), so every edge is traversed at most twice.
    let n = nodes.len();
    let mut values = vec![StrLeafCount::Zero; n];
    let mut in_queue = vec![false; n];
    let mut worklist: VecDeque<usize> = VecDeque::new();

    for i in (0..n).rev() {
        let next = eval_str_leaf_count(table, nodes[i], |c| {
            cache.get(&c).copied().unwrap_or_else(|| {
                node_idx
                    .get(&c)
                    .map_or(StrLeafCount::Zero, |&ci| values[ci])
            })
        });
        if next != values[i] {
            values[i] = next;
            for &dep in &dependents[i] {
                if values[dep] != StrLeafCount::Many && !in_queue[dep] {
                    in_queue[dep] = true;
                    worklist.push_back(dep);
                }
            }
        }
    }

    while let Some(i) = worklist.pop_front() {
        in_queue[i] = false;
        if values[i] == StrLeafCount::Many {
            continue;
        }
        let next = eval_str_leaf_count(table, nodes[i], |c| {
            cache.get(&c).copied().unwrap_or_else(|| {
                node_idx
                    .get(&c)
                    .map_or(StrLeafCount::Zero, |&ci| values[ci])
            })
        });
        if next != values[i] {
            values[i] = next;
            for &dep in &dependents[i] {
                if values[dep] != StrLeafCount::Many && !in_queue[dep] {
                    in_queue[dep] = true;
                    worklist.push_back(dep);
                }
            }
        }
    }

    for (ty_id, val) in nodes.into_iter().zip(values) {
        cache.insert(ty_id, val);
    }
    cache[&root]
}

pub(super) fn func_param_str_leaves_cached<'a>(
    af: &ActiveFunc<'a>,
    cache: &mut StrLeafCache<'a>,
) -> StrLeafCount {
    let table = &af.interns.types;
    let table_cache = cache.by_table.entry(TypeTableKey::of(table)).or_default();
    let mut acc = StrLeafCount::Zero;
    for &param in af.func.params() {
        acc = acc.add(count_type_str_leaves_cached(
            table,
            af.func.values[param].ty,
            table_cache,
        ));
        if acc.is_many() {
            break;
        }
    }
    acc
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
) -> (bool, BTreeSet<JsName>) {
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
                    OpKind::Call { callee, .. } => {
                        if let RCallee::Direct { link_name, .. } = callee {
                            if let Some(callee) = af.interns.str(*link_name) {
                                direct_callees.push(callee);
                            }
                        }
                    }
                    OpKind::Const(tree) => {
                        visit_const_fn_names(tree, af.interns, &mut |name| {
                            fn_ptrs.push(name);
                        });
                    }
                    OpKind::Cast { kind, v, .. } => {
                        if *kind == CastKind::PointerCoercion {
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
                    }
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {}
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
    let mut leaf_cache = StrLeafCache::default();
    let mut multi_leaf_cone: HashSet<&str> = HashSet::new();
    let mut queue: VecDeque<&str> = VecDeque::new();
    for name in trigger_funcs {
        if let Some(&af) = by_name.get(name.as_str()) {
            let sum = summaries.get(name.as_str());
            let needs_caller = func_param_str_leaves_cached(af, &mut leaf_cache).is_many()
                || sum.is_some_and(|s| s.param_solo_obs != 0 || !s.param_pair_obs.is_empty());
            if needs_caller {
                if address_taken.contains(af.name.as_str()) {
                    return (true, BTreeSet::new());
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
                                return (true, BTreeSet::new());
                            }
                        }
                    }
                }
                let sum = summaries.get(caller.name.as_str());
                let needs_caller = func_param_str_leaves_cached(caller, &mut leaf_cache).is_many()
                    || sum.is_some_and(|s| s.param_solo_obs != 0 || !s.param_pair_obs.is_empty());
                if needs_caller {
                    if address_taken.contains(caller.name.as_str()) {
                        return (true, BTreeSet::new());
                    }
                    if multi_leaf_cone.insert(caller.name.as_str()) {
                        queue.push_back(caller.name.as_str());
                    }
                }
            }
        }
    }

    let owned_cone: BTreeSet<JsName> = multi_leaf_cone
        .into_iter()
        .filter_map(|s| by_name.get(s).map(|af| af.name.clone()))
        .collect();
    (false, owned_cone)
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

#[derive(Clone, Copy)]
struct PairArg {
    taint: DemandTaint,
    val: ValueId,
    is_null: bool,
}

impl DemandSink<'_, '_, '_> {
    fn check_pair(
        &mut self,
        a: PairArg,
        b: PairArg,
        force_str_obs: bool,
        label: &str,
        sink_callee: Option<&str>,
    ) -> ControlFlow<DemandHit> {
        if a.is_null || b.is_null {
            return ControlFlow::Continue(());
        }
        if (a.taint.is_tainted() || b.taint.is_tainted())
            && !same_single_str_bytes(a.taint, b.taint)
        {
            let may_observe_string = force_str_obs
                || a.taint.is_str_raw_or_multi()
                || b.taint.is_str_raw_or_multi()
                || self.flags.get(a.val)
                || self.flags.get(b.val);
            let monotone = a.taint.is_str_raw_or_multi()
                || b.taint.is_str_raw_or_multi()
                || (a.taint.is_tainted() && b.taint.is_tainted());
            return ControlFlow::Break(DemandHit {
                reason: format!(
                    "bb{}#op{}: {label} ({:?} vs {:?})",
                    self.b_num, self.o_idx, a.taint, b.taint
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
                PairArg {
                    taint: vt,
                    val: ptr_val,
                    is_null: false,
                },
                PairArg {
                    taint: self.addr_taint[partner.0 as usize],
                    val: partner,
                    is_null: self.facts.int_consts[partner.0 as usize] == Some(0),
                },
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
            PairArg {
                taint: self.val_taint[a.0 as usize],
                val: a,
                is_null: check_null && self.facts.null_ptrs[a.0 as usize],
            },
            PairArg {
                taint: self.val_taint[b.0 as usize],
                val: b,
                is_null: check_null && self.facts.null_ptrs[b.0 as usize],
            },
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
            PairArg {
                taint: self.val_taint[ai.0 as usize],
                val: ai,
                is_null: self.facts.null_ptrs[ai.0 as usize],
            },
            PairArg {
                taint: self.val_taint[aj.0 as usize],
                val: aj,
                is_null: self.facts.null_ptrs[aj.0 as usize],
            },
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
        if let OpKind::NativeRc(rc) = &op.kind {
            let mut has_raw = false;
            rc.for_each_use(|a| {
                if self.val_taint[a.0 as usize].is_str_raw_or_multi() {
                    has_raw = true;
                }
            });
            if has_raw {
                return ControlFlow::Break(DemandHit {
                    reason: format!(
                        "bb{}#op{}: StrRaw passed to NativeRc op",
                        self.b_num, self.o_idx
                    ),
                    may_observe_string: true,
                    monotone: true,
                    sink_callee: None,
                });
            }
        }
        if let OpKind::NativeVec(nv) = &op.kind {
            let mut has_raw = false;
            nv.action.for_each_use(|a| {
                if self.val_taint[a.0 as usize].is_str_raw_or_multi() {
                    has_raw = true;
                }
            });
            if has_raw {
                return ControlFlow::Break(DemandHit {
                    reason: format!(
                        "bb{}#op{}: StrRaw passed to NativeVec op",
                        self.b_num, self.o_idx
                    ),
                    may_observe_string: true,
                    monotone: true,
                    sink_callee: None,
                });
            }
        }
        if let OpKind::SoaVec(soa) = &op.kind {
            let mut has_raw = false;
            soa.action.for_each_use(|a| {
                if self.val_taint[a.0 as usize].is_str_raw_or_multi() {
                    has_raw = true;
                }
            });
            if has_raw {
                return ControlFlow::Break(DemandHit {
                    reason: format!(
                        "bb{}#op{}: StrRaw passed to SoaVec op",
                        self.b_num, self.o_idx
                    ),
                    may_observe_string: true,
                    monotone: true,
                    sink_callee: None,
                });
            }
        }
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

pub(super) fn check_demand_op(
    af: &ActiveFunc<'_>,
    taint: (&[DemandTaint], &[DemandTaint]),
    flags: &mut LazyFlags<'_, '_>,
    summaries: &SummaryTable<'_>,
    site: (RBlockId, usize),
    op: &Op,
) -> Option<DemandHit> {
    check_demand_op_with_policy(af, taint, flags, summaries, site, op, false)
}

fn check_demand_op_with_policy(
    af: &ActiveFunc<'_>,
    (val_taint, addr_taint): (&[DemandTaint], &[DemandTaint]),
    flags: &mut LazyFlags<'_, '_>,
    summaries: &SummaryTable<'_>,
    (b_idx, o_idx): (RBlockId, usize),
    op: &Op,
    ignore_unsummarized_calls: bool,
) -> Option<DemandHit> {
    let ty_table = &af.interns.types;
    let mut sink = DemandSink {
        func: af.func,
        ty_table,
        facts: &af.facts,
        val_taint,
        addr_taint,
        flags,
        b_num: b_idx.0,
        o_idx,
        ignore_unsummarized_calls,
    };
    match dispatch_op_sinks(af.interns, ty_table, Some(summaries), op, &mut sink) {
        ControlFlow::Break(hit) => Some(hit),
        ControlFlow::Continue(()) => None,
    }
}
