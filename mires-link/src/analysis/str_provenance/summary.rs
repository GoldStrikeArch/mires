//! Interprocedural summary table, per-function scalar/use facts, and fixed-point summary solver.

use std::collections::{BTreeSet, HashMap, VecDeque};

use mires_jir_ssa::repr::{Func, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue, UnaryOp};
use mires_object::jir::types::TypeKind;

use crate::analysis::dataflow::SsaFlowGraph;
use crate::item::JsName;
use crate::lower::js::value;

use super::is_std_alignment_helper;
use super::taint::{collect_summary_obs, propagate_summary_taint, ParamTaint};

/// Dense summary table keyed by function link name in `O(1)` via `HashMap<&str, usize>` and
/// backed by a contiguous `Vec<FuncSummary>` indexed by `active_funcs` position.
pub(super) struct SummaryTable<'a> {
    name_to_idx: HashMap<&'a str, usize>,
    entries: Vec<FuncSummary>,
}

impl<'a> SummaryTable<'a> {
    pub(super) fn empty() -> Self {
        Self {
            name_to_idx: HashMap::new(),
            entries: Vec::new(),
        }
    }

    pub(super) fn new(active_funcs: &[ActiveFunc<'a>]) -> Self {
        let mut name_to_idx = HashMap::with_capacity(active_funcs.len());
        for (idx, af) in active_funcs.iter().enumerate() {
            name_to_idx.insert(af.name.as_str(), idx);
        }
        Self {
            name_to_idx,
            entries: vec![FuncSummary::default(); active_funcs.len()],
        }
    }

    #[inline]
    pub(super) fn idx_of(&self, name: &str) -> Option<usize> {
        self.name_to_idx.get(name).copied()
    }

    #[inline]
    pub(super) fn get(&self, name: &str) -> Option<&FuncSummary> {
        self.idx_of(name).map(|idx| &self.entries[idx])
    }

    #[inline]
    pub(super) fn get_idx(&self, idx: usize) -> &FuncSummary {
        &self.entries[idx]
    }

    pub(super) fn from_subset(entries: impl IntoIterator<Item = (&'a str, FuncSummary)>) -> Self {
        let mut name_to_idx = HashMap::new();
        let mut vec = Vec::new();
        for (name, summary) in entries {
            let idx = vec.len();
            name_to_idx.insert(name, idx);
            vec.push(summary);
        }
        Self {
            name_to_idx,
            entries: vec,
        }
    }

    #[inline]
    fn get_idx_mut(&mut self, idx: usize) -> &mut FuncSummary {
        &mut self.entries[idx]
    }

    pub(super) fn insert_default(&mut self, name: &'a str) {
        self.name_to_idx.entry(name).or_insert_with(|| {
            let idx = self.entries.len();
            self.entries.push(FuncSummary::default());
            idx
        });
    }
}

/// Extracts sorted, deduplicated direct callees and `CastKind::PointerCoercion` `FnDef` targets
/// in `af`'s reachable blocks — the exact interprocedural edges read by `compute_all_summaries`.
pub(super) fn collect_func_summary_deps<'a>(af: &ActiveFunc<'a>) -> (Vec<&'a str>, Vec<&'a str>) {
    let ty_table = &af.interns.types;
    let mut direct_callees: Vec<&'a str> = Vec::new();
    let mut coerced_fns: Vec<&'a str> = Vec::new();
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
                OpKind::Cast { kind, from, .. } => {
                    if *kind == CastKind::PointerCoercion {
                        if let Some(TypeKind::FnDef {
                            instance: Some(inst),
                            ..
                        }) = value::kind(ty_table, ty_table.peeled(*from))
                        {
                            if let Some(target) = af.interns.str(inst.link_name) {
                                coerced_fns.push(target);
                            }
                        }
                    }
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
    coerced_fns.sort_unstable();
    coerced_fns.dedup();
    (direct_callees, coerced_fns)
}

struct SummaryDependents {
    /// For each callee `idx`, sorted deduplicated caller indices that directly call `idx`.
    return_callers: Vec<Vec<usize>>,
    /// For each target `idx`, sorted deduplicated caller indices that either directly call `idx`
    /// or coerce `idx` via `CastKind::PointerCoercion` (`FnDef`), excluding functions that can
    /// never record parameter observations.
    obs_callers: Vec<Vec<usize>>,
}

fn build_summary_dependents(
    active_funcs: &[ActiveFunc<'_>],
    summaries: &SummaryTable<'_>,
) -> SummaryDependents {
    let n = active_funcs.len();
    let per_func = crate::par::map(active_funcs, |af| {
        let ty_table = &af.interns.types;
        let can_obs = !af.func.params().is_empty() && !is_std_alignment_helper(af.name, af.is_std);
        let mut direct_callees: Vec<usize> = Vec::new();
        let mut coerced_fns: Vec<usize> = Vec::new();
        for &b_idx in af.facts.flow.reached_blocks() {
            for op in af.func.blocks[b_idx].all_ops() {
                match &op.kind {
                    OpKind::Call { callee, .. } => {
                        if let RCallee::Direct { link_name, .. } = callee {
                            if let Some(callee_idx) =
                                af.interns.str(*link_name).and_then(|s| summaries.idx_of(s))
                            {
                                direct_callees.push(callee_idx);
                            }
                        }
                    }
                    OpKind::Cast { kind, from, .. } => {
                        if can_obs && *kind == CastKind::PointerCoercion {
                            if let Some(TypeKind::FnDef {
                                instance: Some(inst),
                                ..
                            }) = value::kind(ty_table, ty_table.peeled(*from))
                            {
                                if let Some(target_idx) = af
                                    .interns
                                    .str(inst.link_name)
                                    .and_then(|s| summaries.idx_of(s))
                                {
                                    coerced_fns.push(target_idx);
                                }
                            }
                        }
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
        coerced_fns.sort_unstable();
        coerced_fns.dedup();
        (can_obs, direct_callees, coerced_fns)
    });

    let mut return_callers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut obs_callers: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (caller_idx, (can_obs, direct_callees, coerced_fns)) in per_func.into_iter().enumerate() {
        for callee_idx in direct_callees {
            return_callers[callee_idx].push(caller_idx);
            if can_obs {
                obs_callers[callee_idx].push(caller_idx);
            }
        }
        if can_obs {
            for target_idx in coerced_fns {
                if obs_callers[target_idx].last().copied() != Some(caller_idx) {
                    obs_callers[target_idx].push(caller_idx);
                }
            }
        }
    }
    SummaryDependents {
        return_callers,
        obs_callers,
    }
}

pub(super) fn compute_all_summaries(
    active_funcs: &[ActiveFunc<'_>],
    std_crate_ids: &BTreeSet<u64>,
    summaries: &mut SummaryTable<'_>,
) {
    let n = active_funcs.len();
    if n == 0 {
        return;
    }

    let deps = build_summary_dependents(active_funcs, summaries);

    // Cache converged intra-function `(val_taint, addr_taint)` from Phase 1a so Phase 1b does not
    // re-run `propagate_summary_taint` (Phase 1b only mutates `param_solo_obs`/`param_pair_obs`,
    // which `propagate_summary_taint` never reads).
    let mut cached_taint: Vec<(Vec<ParamTaint>, Vec<ParamTaint>)> =
        vec![(Vec::new(), Vec::new()); n];

    // Phase 1a: Fixed-point over return-flow summaries (`param_ret_*`, `returns_str_raw`).
    // Return flow MUST converge before computing observations (`param_solo_obs`, `param_pair_obs`),
    // because an uninitialized `param_ret_passthrough == 0` on iteration 0 makes a same-origin
    // pair `(found, start)` look like `(empty, start)` and would falsely poison `param_solo_obs`.
    const MAX_SUMMARY_ITERS: usize = 32;
    let mut dirty: Vec<usize> = (0..n).collect();
    let mut in_next = vec![false; n];

    for iter in 0..MAX_SUMMARY_ITERS {
        let lookup = if iter == 0 { None } else { Some(&*summaries) };
        let results = crate::par::map(&dirty, |&idx| {
            let af = &active_funcs[idx];
            let (val_taint, addr_taint) =
                propagate_summary_taint(af, &af.facts, std_crate_ids, lookup);
            let (next, _) = collect_summary_obs(
                af,
                &af.facts,
                &val_taint,
                &addr_taint,
                std_crate_ids,
                lookup,
                false,
            );
            let keep_taint =
                !af.func.params().is_empty() && !is_std_alignment_helper(af.name, af.is_std);
            let taint = if keep_taint {
                (val_taint, addr_taint)
            } else {
                (Vec::new(), Vec::new())
            };
            (taint, next)
        });

        let mut next_dirty = Vec::new();
        for (&idx, (taint, next)) in dirty.iter().zip(results) {
            cached_taint[idx] = taint;
            if summaries.get_idx_mut(idx).merge_returns_from(&next) {
                for &caller in &deps.return_callers[idx] {
                    if !in_next[caller] {
                        in_next[caller] = true;
                        next_dirty.push(caller);
                    }
                }
            }
        }
        for &idx in &next_dirty {
            in_next[idx] = false;
        }
        next_dirty.sort_unstable();
        dirty = next_dirty;
        if dirty.is_empty() {
            break;
        }
    }

    // If Phase 1a hit `MAX_SUMMARY_ITERS` with remaining dirty callers, refresh their cached taint
    // against the final post-Phase-1a return summaries before Phase 1b reads them.
    if !dirty.is_empty() {
        let refresh_indices: Vec<usize> = dirty
            .into_iter()
            .filter(|&idx| {
                let af = &active_funcs[idx];
                !af.func.params().is_empty() && !is_std_alignment_helper(af.name, af.is_std)
            })
            .collect();
        let lookup = Some(&*summaries);
        let refreshed = crate::par::map(&refresh_indices, |&idx| {
            let af = &active_funcs[idx];
            propagate_summary_taint(af, &af.facts, std_crate_ids, lookup)
        });
        for (&idx, taint) in refresh_indices.iter().zip(refreshed) {
            cached_taint[idx] = taint;
        }
    }

    // Phase 1b: Fixed-point over observation summaries (`param_solo_obs`, `param_pair_obs`),
    // using the converged return-flow summaries and cached parameter taints from Phase 1a.
    let mut obs_dirty: Vec<usize> = (0..n)
        .filter(|&idx| {
            let af = &active_funcs[idx];
            !af.func.params().is_empty() && !is_std_alignment_helper(af.name, af.is_std)
        })
        .collect();

    for _ in 0..MAX_SUMMARY_ITERS {
        if obs_dirty.is_empty() {
            break;
        }
        let lookup = Some(&*summaries);
        let results = crate::par::map(&obs_dirty, |&idx| {
            let af = &active_funcs[idx];
            let (val_taint, addr_taint) = &cached_taint[idx];
            collect_summary_obs(
                af,
                &af.facts,
                val_taint,
                addr_taint,
                std_crate_ids,
                lookup,
                true,
            )
        });

        let mut next_dirty = Vec::new();
        for (&idx, (next, debug_line)) in obs_dirty.iter().zip(results) {
            if let Some(line) = debug_line {
                eprintln!("{line}");
            }
            if summaries.get_idx_mut(idx).merge_obs_from(&next) {
                for &caller in &deps.obs_callers[idx] {
                    if !in_next[caller] {
                        in_next[caller] = true;
                        next_dirty.push(caller);
                    }
                }
            }
        }
        for &idx in &next_dirty {
            in_next[idx] = false;
        }
        next_dirty.sort_unstable();
        obs_dirty = next_dirty;
    }
}

/// Precomputed metadata for one reachable JIR function analyzed by Phase 1 & Phase 2.
pub(super) struct ActiveFunc<'a> {
    pub(super) name: &'a JsName,
    pub(super) func: &'a Func,
    pub(super) interns: &'a Interns,
    pub(super) facts: FuncFacts,
    pub(super) is_std: bool,
}

/// Per-function interprocedural provenance summary.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct FuncSummary {
    /// Bit `i` (`i < 64`): parameter `i`'s pointer provenance/address is observed independently
    /// (not cancelled against the same parameter, and not a pure small-alignment/null check), or
    /// compared against a non-parameter pointer.
    pub(super) param_solo_obs: u64,
    /// Ordered pairs `(i, j)` (`i < j < 64`): parameters `i` and `j` have their pointers compared
    /// or subtracted (`offset_from*` or `(p_i as usize) - (p_j as usize)`) against each other.
    pub(super) param_pair_obs: BTreeSet<(u8, u8)>,
    /// Bit `i`: parameter `i` yields a `StrRaw` pointer in the return value (e.g. `str::as_ptr`).
    pub(super) param_ret_str_raw: u64,
    /// Bit `i`: parameter `i` yields a `StrBytes` slice in the return value (e.g. `str::as_bytes`).
    pub(super) param_ret_str_bytes: u64,
    /// Bit `i`: parameter `i` reaches a `&str -> &[u8]` conversion (inline or via transitive
    /// callee) inside this non-stdlib function.
    pub(super) param_uses_str_bytes: u64,
    /// Non-stdlib function (or a transitive non-stdlib callee) slices `&str` with an unbounded
    /// one-sided range (`&s[ix..]` / `&s[..ix]`) and converts that subslice to `&[u8]`.
    pub(super) has_unbounded_subslice_as_bytes: bool,
    /// Bit `i`: parameter `i` flows without subslicing (length-preserving) to the return value.
    pub(super) param_ret_whole_str: u64,
    /// Bit `i`: parameter `i`'s existing provenance taint passes through to the return value.
    pub(super) param_ret_passthrough: u64,
    /// Bit `i`: function returns the exposed integer address (`PointerExposeProvenance`) of
    /// parameter `i` without observing it directly (e.g. `core::ptr::addr`,
    /// `memchr::ext::Pointer::as_usize`).
    pub(super) param_ret_addr: u64,
    /// Function returns a `StrRaw` pointer created internally (e.g. from a `&'static str` const).
    pub(super) returns_str_raw: bool,
}

impl FuncSummary {
    #[inline]
    pub(super) fn has_return_flow(&self) -> bool {
        self.returns_str_raw
            || self.param_ret_str_raw != 0
            || self.param_ret_str_bytes != 0
            || self.param_ret_whole_str != 0
            || self.param_ret_passthrough != 0
            || self.param_ret_addr != 0
    }

    fn merge_returns_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let raw = self.param_ret_str_raw | other.param_ret_str_raw;
        if raw != self.param_ret_str_raw {
            self.param_ret_str_raw = raw;
            changed = true;
        }
        let bytes = self.param_ret_str_bytes | other.param_ret_str_bytes;
        if bytes != self.param_ret_str_bytes {
            self.param_ret_str_bytes = bytes;
            changed = true;
        }
        let whole = self.param_ret_whole_str | other.param_ret_whole_str;
        if whole != self.param_ret_whole_str {
            self.param_ret_whole_str = whole;
            changed = true;
        }
        let pass = self.param_ret_passthrough | other.param_ret_passthrough;
        if pass != self.param_ret_passthrough {
            self.param_ret_passthrough = pass;
            changed = true;
        }
        let addr = self.param_ret_addr | other.param_ret_addr;
        if addr != self.param_ret_addr {
            self.param_ret_addr = addr;
            changed = true;
        }
        if other.returns_str_raw && !self.returns_str_raw {
            self.returns_str_raw = true;
            changed = true;
        }
        changed
    }

    fn merge_obs_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let solo = self.param_solo_obs | other.param_solo_obs;
        if solo != self.param_solo_obs {
            self.param_solo_obs = solo;
            changed = true;
        }
        for pair in &other.param_pair_obs {
            if self.param_pair_obs.insert(*pair) {
                changed = true;
            }
        }
        let uses_bytes = self.param_uses_str_bytes | other.param_uses_str_bytes;
        if uses_bytes != self.param_uses_str_bytes {
            self.param_uses_str_bytes = uses_bytes;
            changed = true;
        }
        if other.has_unbounded_subslice_as_bytes && !self.has_unbounded_subslice_as_bytes {
            self.has_unbounded_subslice_as_bytes = true;
            changed = true;
        }
        changed
    }
}

/// Precomputed per-function scalar constants, null-pointer flags, SSA/cell alias flow graph, and
/// reverse use lists over reachable blocks.
pub(super) struct FuncFacts {
    pub(super) flow: SsaFlowGraph,
    pub(super) int_consts: Vec<Option<u128>>,
    pub(super) null_ptrs: Vec<bool>,
    /// For each `ValueId`, the reachable `(block_idx, op_idx)` sites reading it.
    pub(super) op_uses: Vec<Vec<(RBlockId, usize)>>,
    /// Whether each `ValueId` is read by any reachable block terminator (including `Return` or
    /// `Switch`).
    pub(super) term_uses: Vec<bool>,
    /// Whether each `ValueId` is returned directly (or via `Copy`/`Move`) by a reachable `Return`.
    pub(super) returned_vals: Vec<bool>,
}

impl FuncFacts {
    pub(super) fn build(func: &Func, reached: &BTreeSet<RBlockId>) -> Self {
        let flow = SsaFlowGraph::build(func, reached);
        let n = func.values.len();
        let mut int_consts: Vec<Option<u128>> = vec![None; n];
        let mut null_ptrs: Vec<bool> = vec![false; n];
        let mut op_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); n];
        let mut term_uses: Vec<bool> = vec![false; n];
        let mut returned_vals: Vec<bool> = vec![false; n];

        for &b_idx in flow.reached_blocks() {
            let block = &func.blocks[b_idx];
            for (o_idx, op) in block.all_ops().enumerate() {
                op.kind.for_each_use(|u| {
                    if let Some(list) = op_uses.get_mut(u.0 as usize) {
                        list.push((b_idx, o_idx));
                    }
                });
                if let Some(res) = op.result {
                    let r = res.0 as usize;
                    if let OpKind::Const(tree) = &op.kind {
                        match tree {
                            ConstTree::Scalar { bits, .. } => {
                                int_consts[r] = Some(*bits);
                                if *bits == 0 {
                                    null_ptrs[r] = true;
                                }
                            }
                            ConstTree::Address(0) => {
                                null_ptrs[r] = true;
                            }
                            ConstTree::Unit
                            | ConstTree::Str(_)
                            | ConstTree::Aggregate(_)
                            | ConstTree::Variant { .. }
                            | ConstTree::Reference(_)
                            | ConstTree::Slice(_)
                            | ConstTree::Global { .. }
                            | ConstTree::Address(_)
                            | ConstTree::Dyn { .. }
                            | ConstTree::SliceAddress { .. }
                            | ConstTree::StaticField { .. }
                            | ConstTree::StaticSlice { .. }
                            | ConstTree::ConstSlot { .. } => {}
                        }
                    }
                }
            }
            match &block.term {
                RTerm::Return(Some(v)) => {
                    term_uses[v.0 as usize] = true;
                    returned_vals[v.0 as usize] = true;
                }
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    term_uses[scrut.0 as usize] = true;
                    for case in cases {
                        for a in &case.target.args {
                            term_uses[a.0 as usize] = true;
                        }
                    }
                    for a in &default.args {
                        term_uses[a.0 as usize] = true;
                    }
                }
                RTerm::Goto(target) => {
                    for a in &target.args {
                        term_uses[a.0 as usize] = true;
                    }
                }
                RTerm::Throw(Some(v)) => {
                    term_uses[v.0 as usize] = true;
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    for a in &normal.args {
                        term_uses[a.0 as usize] = true;
                    }
                    for a in &unwind.args {
                        term_uses[a.0 as usize] = true;
                    }
                }
                RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
            }
        }

        // Propagate scalar constants and null pointers through copies/casts to exact convergence.
        loop {
            let mut changed = false;
            for &b_idx in flow.reached_blocks() {
                for op in func.blocks[b_idx].all_ops() {
                    let Some(res) = op.result else { continue };
                    let src = match &op.kind {
                        OpKind::Copy(v)
                        | OpKind::Move(v)
                        | OpKind::Cast {
                            kind:
                                CastKind::IntToInt
                                | CastKind::PtrToPtr
                                | CastKind::PointerWithExposedProvenance,
                            v,
                            ..
                        } => *v,
                        OpKind::Cast {
                            kind:
                                CastKind::PointerExposeProvenance
                                | CastKind::PointerCoercion
                                | CastKind::FloatToInt
                                | CastKind::FloatToFloat
                                | CastKind::IntToFloat
                                | CastKind::FnPtrToPtr
                                | CastKind::Transmute
                                | CastKind::Subtype
                                | CastKind::DynUpcast { .. },
                            ..
                        }
                        | OpKind::Const(_)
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
                    let r = res.0 as usize;
                    let vi = src.0 as usize;
                    if int_consts[r].is_none() && int_consts[vi].is_some() {
                        int_consts[r] = int_consts[vi];
                        changed = true;
                    }
                    if !null_ptrs[r] && null_ptrs[vi] {
                        null_ptrs[r] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        Self {
            flow,
            int_consts,
            null_ptrs,
            op_uses,
            term_uses,
            returned_vals,
        }
    }
}

/// Classification of how an exposed integer address (`PointerExposeProvenance` or `param_ret_addr`)
/// is consumed within a function.
pub(super) struct AddrUseOutcome {
    /// Whether the address escapes or is observed outside pure alignment/null checks and
    /// pair-comparison/subtraction ops (e.g. returned, passed to a call, stored, added, hashed).
    pub(super) escapes_or_solo: bool,
    /// Whether the address is directly returned via `RTerm::Return` (and nowhere else observed).
    pub(super) purely_returned: bool,
    /// Partner operands compared or subtracted against this address (`a - b`, `a < b`, etc.).
    pub(super) pair_partners: Vec<ValueId>,
}

pub(super) fn classify_exposed_addr_uses(
    func: &Func,
    facts: &FuncFacts,
    addr: ValueId,
) -> AddrUseOutcome {
    let mut escapes_or_solo = false;
    let mut purely_returned = false;
    let mut has_non_return_obs = false;
    let mut pair_partners = Vec::new();
    let mut visited = BTreeSet::new();
    let mut queue: VecDeque<(ValueId, bool)> = VecDeque::new();
    queue.push_back((addr, false));
    visited.insert((addr, false));

    while let Some((cur, must_mask)) = queue.pop_front() {
        let ci = cur.0 as usize;
        if facts.term_uses[ci] {
            if !must_mask && facts.returned_vals[ci] {
                purely_returned = true;
            } else {
                escapes_or_solo = true;
                has_non_return_obs = true;
            }
        }
        for &(b_idx, o_idx) in &facts.op_uses[ci] {
            let Some(op) = func.blocks[b_idx].op(o_idx) else {
                continue;
            };
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) => {
                    if *v == cur {
                        if let Some(res) = op.result {
                            if visited.insert((res, must_mask)) {
                                queue.push_back((res, must_mask));
                            }
                        }
                    } else {
                        escapes_or_solo = true;
                        has_non_return_obs = true;
                    }
                }
                OpKind::Cast { kind, v, .. } => {
                    if *kind == CastKind::IntToInt && *v == cur {
                        if let Some(res) = op.result {
                            if visited.insert((res, must_mask)) {
                                queue.push_back((res, must_mask));
                            }
                        }
                    } else {
                        escapes_or_solo = true;
                        has_non_return_obs = true;
                    }
                }
                OpKind::Unary { op: uop, v, .. } => {
                    if *uop == UnaryOp::Neg && *v == cur {
                        if let Some(res) = op.result {
                            if visited.insert((res, true)) {
                                queue.push_back((res, true));
                            }
                        }
                    } else {
                        escapes_or_solo = true;
                        has_non_return_obs = true;
                    }
                }
                OpKind::Binary { op: bop, l, r, .. } => match bop {
                    BinaryOp::BitAnd => {
                        let other = if *l == cur { *r } else { *l };
                        if facts.int_consts[other.0 as usize].is_some_and(|c| c <= 63) {
                            // Pure small-alignment mask (up to 64-byte alignment): destroys address
                            // provenance. Do not traverse further uses.
                        } else {
                            escapes_or_solo = true;
                            has_non_return_obs = true;
                        }
                    }
                    BinaryOp::Rem => {
                        if !must_mask
                            && *l == cur
                            && facts.int_consts[r.0 as usize]
                                .is_some_and(|c| (1..=64).contains(&c) && c.is_power_of_two())
                        {
                            // Pure power-of-two alignment modulo <= 64.
                        } else {
                            escapes_or_solo = true;
                            has_non_return_obs = true;
                        }
                    }
                    BinaryOp::Eq | BinaryOp::Ne => {
                        if !must_mask {
                            let other = if *l == cur { *r } else { *l };
                            if facts.int_consts[other.0 as usize] == Some(0) {
                                // Null check `(ptr as usize) == 0` / `!= 0`: not provenance.
                            } else {
                                has_non_return_obs = true;
                                pair_partners.push(other);
                            }
                        } else {
                            escapes_or_solo = true;
                            has_non_return_obs = true;
                        }
                    }
                    BinaryOp::Sub
                    | BinaryOp::SubUnchecked
                    | BinaryOp::SubWithOverflow
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::Cmp => {
                        if !must_mask {
                            let other = if *l == cur { *r } else { *l };
                            has_non_return_obs = true;
                            pair_partners.push(other);
                        } else {
                            escapes_or_solo = true;
                            has_non_return_obs = true;
                        }
                    }
                    BinaryOp::Add
                    | BinaryOp::AddUnchecked
                    | BinaryOp::AddWithOverflow
                    | BinaryOp::Mul
                    | BinaryOp::MulUnchecked
                    | BinaryOp::MulWithOverflow
                    | BinaryOp::Div
                    | BinaryOp::BitXor
                    | BinaryOp::BitOr
                    | BinaryOp::Shl
                    | BinaryOp::ShlUnchecked
                    | BinaryOp::Shr
                    | BinaryOp::ShrUnchecked
                    | BinaryOp::Offset => {
                        escapes_or_solo = true;
                        has_non_return_obs = true;
                    }
                },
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
                | OpKind::VtableEq { .. } => {
                    escapes_or_solo = true;
                    has_non_return_obs = true;
                }
            }
        }
    }

    if purely_returned && !has_non_return_obs && pair_partners.is_empty() {
        // Pure address-extraction wrapper (e.g. `core::ptr::addr`, `Pointer::as_usize`).
        return AddrUseOutcome {
            escapes_or_solo: false,
            purely_returned: true,
            pair_partners,
        };
    }

    if purely_returned {
        escapes_or_solo = true;
    }

    AddrUseOutcome {
        escapes_or_solo,
        purely_returned: false,
        pair_partners,
    }
}

fn is_o1_byte_elem_ref(func: &Func, facts: &FuncFacts, elem_ref: ValueId) -> bool {
    const MAX_VISITED: usize = 256;
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(elem_ref);
    queue.push_back(elem_ref);

    while let Some(cur) = queue.pop_front() {
        let ci = cur.0 as usize;
        if ci >= facts.op_uses.len() || facts.term_uses[ci] {
            return false;
        }
        for &(b_idx, o_idx) in &facts.op_uses[ci] {
            let Some(op) = func.blocks[b_idx].op(o_idx) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) => {
                    if *v != cur {
                        return false;
                    }
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert(res) {
                        if visited.len() > MAX_VISITED {
                            return false;
                        }
                        queue.push_back(res);
                    }
                }
                OpKind::Deref(v) => {
                    if *v != cur {
                        return false;
                    }
                }
                OpKind::Drop { root, path, glue } => {
                    if !matches!(
                        (root, glue),
                        (Root::Value(v), DropGlue::None)
                            if *v == cur
                                && !path
                                    .iter()
                                    .any(|p| matches!(p, Proj::Index(idx) if *idx == cur))
                    ) {
                        return false;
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
                | OpKind::CellLoad(_)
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
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return false,
            }
        }
    }
    true
}

/// Returns `true` iff `slice_val` (a `&[u8]` produced from `&str`) has at least one reachable use
/// and every transitive use through `Copy`/`Move` is strictly O(1) non-materializing on primitive
/// JS strings: `PtrMetadata` (`s.len()` -> `s.length`), immutable single-byte indexing read via
/// `Deref` (`s.as_bytes()[i]` -> `s.charCodeAt(i)`), or a no-op `Drop`.
pub(super) fn is_o1_non_materializing_byte_slice(
    func: &Func,
    facts: &FuncFacts,
    slice_val: ValueId,
) -> bool {
    const MAX_VISITED: usize = 256;
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    let mut has_use = false;
    visited.insert(slice_val);
    queue.push_back(slice_val);

    while let Some(cur) = queue.pop_front() {
        let ci = cur.0 as usize;
        if ci >= facts.op_uses.len() || facts.term_uses[ci] {
            return false;
        }
        for &(b_idx, o_idx) in &facts.op_uses[ci] {
            let Some(op) = func.blocks[b_idx].op(o_idx) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) => {
                    if *v != cur {
                        return false;
                    }
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert(res) {
                        if visited.len() > MAX_VISITED {
                            return false;
                        }
                        queue.push_back(res);
                    }
                }
                OpKind::Unary { op: uop, v, .. } => {
                    if *uop != UnaryOp::PtrMetadata || *v != cur {
                        return false;
                    }
                    has_use = true;
                }
                OpKind::BorrowView {
                    root,
                    path,
                    mutable,
                } => {
                    if *mutable || !matches!(root, Root::Value(v) if *v == cur) {
                        return false;
                    }
                    let is_elem_index = match path.as_slice() {
                        [Proj::Deref, Proj::Index(idx)] => *idx != cur,
                        [Proj::Deref, Proj::ConstantIndex { .. }] => true,
                        _ => false,
                    };
                    if !is_elem_index {
                        return false;
                    }
                    let Some(res) = op.result else {
                        return false;
                    };
                    if !is_o1_byte_elem_ref(func, facts, res) {
                        return false;
                    }
                    has_use = true;
                }
                OpKind::Drop { root, path, glue } => {
                    if !path.is_empty()
                        || !matches!((root, glue), (Root::Value(v), DropGlue::None) if *v == cur)
                    {
                        return false;
                    }
                    has_use = true;
                }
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
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return false,
            }
        }
    }
    has_use
}
