//! Analytical JIR-R cost model for Phase O inlining and Phase B2 physical ABI screening.
//!
//! Computes O(|blocks| + |ops|) compact minified-JS byte estimates, live symbol reference sets,
//! fast zero-String-allocation allocation counts, and direct/loop call sets directly over JIR-R
//! [`Func`]s without running CFG structurization or JS AST lowering. Controlled by
//! `MIRES_ANALYTICAL_COST` (`"exact"` | `"off"` | `"0"` selects exact lowering probes; default
//! [`AnalyticalCostMode::Analytical`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use crate::analysis::alloc_sites;
use crate::analysis::byte_views::intrinsic_never_uses_fallback;
use crate::item::JsName;
use crate::jir::interns::StrId;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{Carrier, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, TypeId, UnaryOp,
};
use crate::jir::types::{AdtKind, EnumRepr, FieldKey, IntRepr, PointerForm, TypeKind, TypeTable};
use crate::jir::Interns;
use crate::lower::fuse::{op_purity, Purity};
use crate::opts::{EcmaTarget, Opts};

/// Controls whether inliner sizing and Phase B2 ABI screening use the analytical JIR-R model or
/// fall back to exact JS lowering probes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AnalyticalCostMode {
    Analytical,
    Exact,
}

fn parse_cost_mode(raw: Option<&str>) -> AnalyticalCostMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("exact" | "off" | "0") => AnalyticalCostMode::Exact,
        _ => AnalyticalCostMode::Analytical,
    }
}

/// Reads `MIRES_ANALYTICAL_COST` (`"exact"` | `"off"` | `"0"` => `Exact`; default `Analytical`).
pub(crate) fn cost_mode() -> AnalyticalCostMode {
    static MODE: OnceLock<AnalyticalCostMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("MIRES_ANALYTICAL_COST").ok();
        parse_cost_mode(raw.as_deref())
    })
}

/// Compact analytical lowering estimate for Phase B2 ABI screening (`LocalAbiScreener`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct AbiIrEstimate {
    pub(crate) bytes: u64,
    pub(crate) alloc: (u64, u64, u64),
    pub(crate) direct_calls: BTreeSet<JsName>,
    pub(crate) loop_calls: BTreeSet<JsName>,
}

/// Fast O(|blocks| + |ops|) analytical minified-JS byte & live-reference estimate directly over
/// a JIR-R [`Func`].
pub(crate) fn estimate_inline_cost(
    func: &Func,
    interns: &Interns,
    renames: &BTreeMap<String, String>,
    opts: &Opts,
) -> (u64, BTreeSet<JsName>) {
    if func.blocks.is_empty() {
        return (15, BTreeSet::new());
    }
    let reachable = reachable_blocks(func);
    let uses = ValueUseSummary::analyze(func, &reachable);
    let cx = EstimateCx {
        func,
        interns,
        renames,
        opts,
        reachable: &reachable,
        uses: &uses,
        eliminated: None,
    };
    let mut refs = BTreeSet::new();
    let bytes = cx.estimate(&mut Some(&mut refs), &mut None);
    (bytes, refs)
}

/// Estimates compact JS bytes, allocation counts `(total, in_loop, weighted_term)`, and
/// direct/loop call sets directly over a verified JIR-R [`Func`] (`PreAbi` or `AbiRewritten`).
pub(crate) fn estimate_abi_cost(
    func: &Func,
    interns: &Interns,
    opts: &Opts,
    weight_alloc: u64,
) -> AbiIrEstimate {
    if func.blocks.is_empty() {
        return AbiIrEstimate::default();
    }
    let reachable = reachable_blocks(func);
    let uses = ValueUseSummary::analyze(func, &reachable);
    let escape = LocalEscapeSummary::analyze(func, &interns.types, &reachable);
    let empty_renames = BTreeMap::new();
    let cx = EstimateCx {
        func,
        interns,
        renames: &empty_renames,
        opts,
        reachable: &reachable,
        uses: &uses,
        eliminated: Some(&escape.eliminated),
    };
    let mut call_sites: Vec<(RBlockId, StrId)> = Vec::new();
    let bytes = cx.estimate(&mut None, &mut Some(&mut call_sites));

    let (mut total, mut in_loop, mut weighted) =
        alloc_sites::count_fast(func, &interns.types, weight_alloc);
    let mut direct_calls = BTreeSet::new();
    let mut loop_calls = BTreeSet::new();

    let need_depths =
        !call_sites.is_empty() || (!escape.eliminated_sites.is_empty() && in_loop > 0);
    if need_depths {
        let depths = alloc_sites::loop_depths_of(func);
        for &block_id in &escape.eliminated_sites {
            let depth = depths.get(block_id).copied().unwrap_or(0);
            total = total.saturating_sub(1);
            if depth > 0 {
                in_loop = in_loop.saturating_sub(1);
            }
            weighted = weighted.saturating_sub(
                weight_alloc.saturating_mul(alloc_sites::weighted_alloc_units(depth)),
            );
        }
        for (block_id, str_id) in call_sites {
            let Some(name_str) = interns.str(str_id) else {
                continue;
            };
            let in_cycle = depths.get(block_id).copied().unwrap_or(0) > 0;
            if !direct_calls.contains(name_str) {
                direct_calls.insert(JsName::new(name_str.to_owned()));
            }
            if in_cycle && !loop_calls.contains(name_str) {
                loop_calls.insert(JsName::new(name_str.to_owned()));
            }
        }
    } else if !escape.eliminated_sites.is_empty() {
        // `in_loop == 0` guarantees every eliminated reachable site sits at loop depth 0.
        let eliminated = escape.eliminated_sites.len() as u64;
        total = total.saturating_sub(eliminated);
        weighted = weighted.saturating_sub(weight_alloc.saturating_mul(eliminated));
    }

    AbiIrEstimate {
        bytes,
        alloc: (total, in_loop, weighted),
        direct_calls,
        loop_calls,
    }
}

/// Iterative reachability walk from entry block `RBlockId(0)`.
fn reachable_blocks(func: &Func) -> Vec<bool> {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    if n == 0 {
        return visited;
    }
    let mut stack = Vec::with_capacity(n.min(64));
    visited[0] = true;
    stack.push(RBlockId(0));
    while let Some(block_id) = stack.pop() {
        func.blocks[block_id].term.for_each_succ(|succ| {
            let idx = succ.0 as usize;
            if let Some(slot) = visited.get_mut(idx) {
                if !*slot {
                    *slot = true;
                    stack.push(succ);
                }
            }
        });
    }
    visited
}

/// Dense O(|values| + |ops|) use-count and same-block fusion summary over reachable blocks.
struct ValueUseSummary {
    use_count: Vec<u16>,
    cross_block_use: Vec<bool>,
    single_use_index: Vec<u32>,
}

impl ValueUseSummary {
    fn analyze(func: &Func, reachable: &[bool]) -> Self {
        let n = func.values.len();
        let mut def_block = vec![u32::MAX; n];
        for (block_id, block) in func.blocks.iter_enumerated() {
            if !reachable.get(block_id.0 as usize).copied().unwrap_or(false) {
                continue;
            }
            for &param in &block.params {
                if let Some(slot) = def_block.get_mut(param.0 as usize) {
                    *slot = block_id.0;
                }
            }
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    if let Some(slot) = def_block.get_mut(res.0 as usize) {
                        *slot = block_id.0;
                    }
                }
            }
        }

        let mut use_count = vec![0u16; n];
        let mut cross_block_use = vec![false; n];
        let mut single_use_index = vec![u32::MAX; n];

        let mut record_use = |v: ValueId, block_id: RBlockId, use_idx: u32| {
            let idx = v.0 as usize;
            if idx >= n {
                return;
            }
            use_count[idx] = use_count[idx].saturating_add(1);
            if def_block[idx] != block_id.0 {
                cross_block_use[idx] = true;
            }
            if use_count[idx] == 1 {
                single_use_index[idx] = use_idx;
            }
        };

        for (block_id, block) in func.blocks.iter_enumerated() {
            if !reachable.get(block_id.0 as usize).copied().unwrap_or(false) {
                continue;
            }
            for (op_idx, op) in block.all_ops().enumerate() {
                let pos = op_idx as u32;
                op.kind.for_each_use(|v| record_use(v, block_id, pos));
            }
            let term_pos = block.op_count() as u32;
            block
                .term
                .for_each_use(|v| record_use(v, block_id, term_pos));
        }

        Self {
            use_count,
            cross_block_use,
            single_use_index,
        }
    }

    #[inline]
    fn uses(&self, v: ValueId) -> u16 {
        self.use_count.get(v.0 as usize).copied().unwrap_or(0)
    }

    /// Whether `value` defined by `op` at `op_idx` in `block` fuses inline into its single use
    /// without a local `let` binding or assignment (`lower/fuse.rs`).
    #[inline]
    fn is_fused(&self, op: &Op, op_idx: usize, plain_len: usize, value: ValueId) -> bool {
        let idx = value.0 as usize;
        if self.use_count.get(idx).copied().unwrap_or(0) != 1 {
            return false;
        }
        if self.cross_block_use.get(idx).copied().unwrap_or(true) {
            return false;
        }
        if op_idx >= plain_len {
            // Protected `RTerm::Invoke` results are consumed in the `normal` successor block.
            return false;
        }
        match op_purity(&op.kind) {
            Purity::Const | Purity::Read => true,
            // An effectful op whose sole use is the immediately following op or terminator has
            // zero intervening ops and fuses directly (e.g., `return helper(a,b)`).
            Purity::Effect => {
                self.single_use_index.get(idx).copied().unwrap_or(u32::MAX) == (op_idx as u32 + 1)
            }
        }
    }
}

/// Linear-time local non-escape summary for `estimate_abi_cost`.
///
/// `abi_flat::rewrite` rebuilds flat aggregate parameters at callee entry, unpacks flat returns
/// through `Field` + `SpillWrite`, rebuilds flat call results after `SpillRead`, and wraps
/// `ScalarRef` parameters in local `CellAlloc` + `BorrowView` boxes; partial escape analysis
/// removes those non-escaping allocations before JS lowering. Tracking non-escaping aggregates
/// and views directly in O(|values| + |ops|) lets `estimate_abi_cost` report accurate `PreAbi`
/// vs `AbiRewritten` allocation and byte deltas both before and after probe optimization.
struct LocalEscapeSummary {
    eliminated: Vec<bool>,
    eliminated_sites: Vec<RBlockId>,
}

impl LocalEscapeSummary {
    fn analyze(func: &Func, table: &TypeTable, reachable: &[bool]) -> Self {
        let n = func.values.len();
        let mut alias_source: Vec<Option<ValueId>> = vec![None; n];
        let mut is_spill_read = vec![false; n];
        let mut escaped = vec![false; n];
        let mut has_decomposing_use = vec![false; n];

        let mark_escaped = |escaped: &mut [bool], v: ValueId| {
            if let Some(slot) = escaped.get_mut(v.0 as usize) {
                *slot = true;
            }
        };
        let mark_decomp = |decomp: &mut [bool], v: ValueId| {
            if let Some(slot) = decomp.get_mut(v.0 as usize) {
                *slot = true;
            }
        };

        for (block_id, block) in func.blocks.iter_enumerated() {
            if !reachable.get(block_id.0 as usize).copied().unwrap_or(false) {
                continue;
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::SpillRead(_) => {
                        if let Some(res) = op.result {
                            if let Some(slot) = is_spill_read.get_mut(res.0 as usize) {
                                *slot = true;
                            }
                        }
                    }
                    OpKind::Move(src) => {
                        if let Some(res) = op.result {
                            if let Some(slot) = alias_source.get_mut(res.0 as usize) {
                                *slot = Some(*src);
                            }
                        } else {
                            mark_escaped(&mut escaped, *src);
                        }
                    }
                    OpKind::Field { base, .. }
                    | OpKind::Discriminant(base)
                    | OpKind::SetDiscriminant { base, .. } => {
                        mark_decomp(&mut has_decomposing_use, *base);
                    }
                    OpKind::SetField { base, v, .. } => {
                        mark_decomp(&mut has_decomposing_use, *base);
                        mark_escaped(&mut escaped, *v);
                    }
                    OpKind::Deref(ptr) => {
                        mark_decomp(&mut has_decomposing_use, *ptr);
                        if let Some(res) = op.result {
                            let res_indirect = func
                                .values
                                .get(res)
                                .is_some_and(|def| table.is_indirect(def.ty));
                            if res_indirect {
                                if let Some(slot) = alias_source.get_mut(res.0 as usize) {
                                    *slot = Some(*ptr);
                                }
                            }
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        mark_decomp(&mut has_decomposing_use, *ptr);
                        mark_escaped(&mut escaped, *v);
                    }
                    OpKind::BorrowView { root, path, .. } => {
                        let field_only = path
                            .iter()
                            .all(|p| matches!(p, Proj::Field { .. } | Proj::Downcast { .. }));
                        if let Root::Value(src) = root {
                            if field_only {
                                if let Some(res) = op.result {
                                    if let Some(slot) = alias_source.get_mut(res.0 as usize) {
                                        *slot = Some(*src);
                                    }
                                } else {
                                    mark_escaped(&mut escaped, *src);
                                }
                            } else {
                                mark_escaped(&mut escaped, *src);
                            }
                        }
                        for proj in path {
                            if let Proj::Index(idx) = proj {
                                mark_escaped(&mut escaped, *idx);
                            }
                        }
                    }
                    OpKind::RawView { root, path, .. } => {
                        if let Root::Value(src) = root {
                            if path.is_empty() {
                                if let Some(res) = op.result {
                                    if let Some(slot) = alias_source.get_mut(res.0 as usize) {
                                        *slot = Some(*src);
                                    }
                                } else {
                                    mark_escaped(&mut escaped, *src);
                                }
                            } else {
                                mark_escaped(&mut escaped, *src);
                            }
                        }
                        for proj in path {
                            if let Proj::Index(idx) = proj {
                                mark_escaped(&mut escaped, *idx);
                            }
                        }
                    }
                    OpKind::Drop {
                        root, path, glue, ..
                    } => {
                        if !matches!(glue, DropGlue::None) {
                            if let Root::Value(src) = root {
                                mark_escaped(&mut escaped, *src);
                            }
                            for proj in path {
                                if let Proj::Index(idx) = proj {
                                    mark_escaped(&mut escaped, *idx);
                                }
                            }
                        }
                    }
                    other => {
                        other.for_each_use(|u| mark_escaped(&mut escaped, u));
                    }
                }
            }
            block.term.for_each_use(|u| mark_escaped(&mut escaped, u));
        }

        // Propagate escape and decomposing-use flags upward along single-parent alias chains.
        let mut escape_work: Vec<ValueId> = escaped
            .iter()
            .enumerate()
            .filter_map(|(idx, &is_esc)| is_esc.then_some(ValueId(idx as u32)))
            .collect();
        while let Some(v) = escape_work.pop() {
            if let Some(src) = alias_source.get(v.0 as usize).copied().flatten() {
                let sidx = src.0 as usize;
                if sidx < n && !escaped[sidx] {
                    escaped[sidx] = true;
                    escape_work.push(src);
                }
            }
        }

        let mut decomp_work: Vec<ValueId> = has_decomposing_use
            .iter()
            .enumerate()
            .filter_map(|(idx, &is_dec)| is_dec.then_some(ValueId(idx as u32)))
            .collect();
        while let Some(v) = decomp_work.pop() {
            if let Some(src) = alias_source.get(v.0 as usize).copied().flatten() {
                let sidx = src.0 as usize;
                if sidx < n && !has_decomposing_use[sidx] {
                    has_decomposing_use[sidx] = true;
                    decomp_work.push(src);
                }
            }
        }

        let mut eliminated = vec![false; n];
        let mut eliminated_sites = Vec::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            if !reachable.get(block_id.0 as usize).copied().unwrap_or(false) {
                continue;
            }
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                let ridx = res.0 as usize;
                if ridx >= n || escaped[ridx] {
                    continue;
                }
                let candidate = match &op.kind {
                    OpKind::Aggregate { ty, fields, .. } => {
                        let is_closure = matches!(
                            table.get(*ty).map(|d| &d.kind),
                            Some(TypeKind::Closure { .. })
                        );
                        let from_spill = fields
                            .iter()
                            .any(|f| is_spill_read.get(f.0 as usize).copied().unwrap_or(false));
                        !is_closure && (has_decomposing_use[ridx] || from_spill)
                    }
                    OpKind::BorrowView { .. } | OpKind::RawView { .. } => has_decomposing_use[ridx],
                    _ => false,
                };
                if candidate {
                    eliminated[ridx] = true;
                    if alloc_sites::classify(func, op, table).is_some() {
                        eliminated_sites.push(block_id);
                    }
                }
            }
        }

        Self {
            eliminated,
            eliminated_sites,
        }
    }
}

struct EstimateCx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    renames: &'a BTreeMap<String, String>,
    opts: &'a Opts,
    reachable: &'a [bool],
    uses: &'a ValueUseSummary,
    eliminated: Option<&'a [bool]>,
}

impl EstimateCx<'_> {
    #[inline]
    fn table(&self) -> &TypeTable {
        &self.interns.types
    }

    #[inline]
    fn is_eliminated(&self, v: ValueId) -> bool {
        self.eliminated
            .and_then(|bits| bits.get(v.0 as usize).copied())
            .unwrap_or(false)
    }

    #[inline]
    fn renamed_len(&self, name: StrId) -> u64 {
        let Some(raw) = self.interns.str(name) else {
            return 4;
        };
        self.renames.get(raw).map_or(raw.len(), String::len) as u64
    }

    #[inline]
    fn record_ref(refs: &mut Option<&mut BTreeSet<JsName>>, name: Option<&str>) {
        if let (Some(set), Some(s)) = (refs.as_deref_mut(), name) {
            if !s.is_empty() && !set.contains(s) {
                set.insert(JsName::new(s.to_owned()));
            }
        }
    }

    fn estimate(
        &self,
        refs: &mut Option<&mut BTreeSet<JsName>>,
        call_sites: &mut Option<&mut Vec<(RBlockId, StrId)>>,
    ) -> u64 {
        let table = self.table();
        let param_count =
            self.func.params().len() as u64 + u64::from(self.func.sig.abi.caller_location);
        // Function shell: `function $a(b,c){}` -> 15 + 2 * params.
        let mut bytes: u64 = 15 + 2 * param_count;
        let mut named_locals: u64 = 0;
        let mut needs_rt = false;
        let mut reachable_count: usize = 0;
        let mut used_cells = vec![false; self.func.cells.len()];

        for (block_id, block) in self.func.blocks.iter_enumerated() {
            if !self
                .reachable
                .get(block_id.0 as usize)
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            reachable_count += 1;
            if block_id != RBlockId(0) {
                for &param in &block.params {
                    let is_zst = self
                        .func
                        .values
                        .get(param)
                        .is_some_and(|def| table.is_zst(def.ty));
                    if !is_zst {
                        named_locals += 1;
                        bytes += 2;
                    }
                }
            }

            let plain_len = block.plain_ops.len();
            for (op_idx, op) in block.all_ops().enumerate() {
                if let OpKind::CellAlloc(cell) = op.kind {
                    if let Some(slot) = used_cells.get_mut(cell.0 as usize) {
                        *slot = true;
                    }
                }

                // Always collect live references and call sites even for ops discounted to 0 B.
                self.collect_op_refs(block_id, op, refs, call_sites, &mut needs_rt);

                if let Some(res) = op.result {
                    if self.is_eliminated(res) {
                        continue;
                    }
                    let res_ty = self.func.values.get(res).map(|def| def.ty);
                    let call_like = matches!(
                        op.kind,
                        OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. }
                    );
                    if !call_like && res_ty.is_some_and(|ty| table.is_zst(ty)) {
                        continue;
                    }
                    let use_cnt = self.uses.uses(res);
                    if use_cnt == 0 && op_purity(&op.kind) != Purity::Effect {
                        continue;
                    }
                    let op_bytes = self.op_bytes(op, res_ty);
                    bytes += op_bytes;
                    if use_cnt == 0 {
                        if op_bytes > 0 {
                            bytes += 1; // statement `;`
                        }
                    } else if !self.uses.is_fused(op, op_idx, plain_len, res) {
                        // Materialized local: `a,` in `let` + `a=...;`.
                        named_locals += 1;
                        bytes += 5;
                    }
                } else {
                    let op_bytes = self.op_bytes(op, None);
                    bytes += op_bytes;
                }
            }

            bytes += self.term_bytes(block_id, &block.term, reachable_count, &mut needs_rt);
        }

        // Cell prelude declarations (`let a=[],b;`).
        for (cell_id, used) in used_cells.into_iter().enumerate() {
            if !used {
                continue;
            }
            if let Some(cell) = self
                .func
                .cells
                .get(crate::jir::repr::CellId(cell_id as u32))
            {
                if !table.is_zst(cell.ty) {
                    named_locals += 1;
                    bytes += if cell.boxed { 5 } else { 2 };
                }
            }
        }
        if named_locals > 0 {
            bytes += 4; // `let ` ... `;`
        }
        if needs_rt {
            Self::record_ref(refs, Some("__rt"));
        }
        // Calibrate raw IR op sum to compact lowered JS bytes (accounting for structurizer
        // control-flow blocks, bounds/checked-op guards, and property/clone expressions).
        bytes.saturating_mul(3) / 2
    }

    fn collect_op_refs(
        &self,
        block_id: RBlockId,
        op: &Op,
        refs: &mut Option<&mut BTreeSet<JsName>>,
        call_sites: &mut Option<&mut Vec<(RBlockId, StrId)>>,
        needs_rt: &mut bool,
    ) {
        let table = self.table();
        match &op.kind {
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                match callee {
                    RCallee::Direct { link_name, .. } => {
                        Self::record_ref(refs, self.interns.str(*link_name));
                        if let Some(sites) = call_sites.as_deref_mut() {
                            sites.push((block_id, *link_name));
                        }
                    }
                    RCallee::Foreign { symbol, .. } => {
                        Self::record_ref(refs, self.interns.str(*symbol));
                        if let Some(sites) = call_sites.as_deref_mut() {
                            sites.push((block_id, *symbol));
                        }
                    }
                    RCallee::Runtime { .. } => {
                        *needs_rt = true;
                    }
                    RCallee::Indirect { .. } | RCallee::Virtual { .. } | RCallee::Nop => {}
                }
                match semantic {
                    CallSemantic::Host(payload) => {
                        *needs_rt = true;
                        for (_, helper) in payload.helpers() {
                            Self::record_ref(refs, self.interns.str(helper.link_name));
                        }
                        for &arg in args {
                            if let Some(def) = self.func.values.get(arg) {
                                self.collect_callable_type_ref(def.ty, refs);
                            }
                        }
                    }
                    CallSemantic::Standard(_)
                    | CallSemantic::GlobalAllocator
                    | CallSemantic::RawParts => {
                        *needs_rt = true;
                    }
                    CallSemantic::Ordinary => {}
                }
            }
            OpKind::Drop { glue, .. } => {
                if let DropGlue::Direct(target) = glue {
                    Self::record_ref(refs, self.interns.str(target.link_name));
                    if let Some(sites) = call_sites.as_deref_mut() {
                        sites.push((block_id, target.link_name));
                    }
                }
            }
            OpKind::Intrinsic {
                name,
                fallback,
                args,
                ..
            } => {
                *needs_rt = true;
                let intr_name = self.interns.str(*name);
                if intr_name == Some("const_eval_select") {
                    if let Some(&rt_arg) = args.get(2) {
                        if let Some(def) = self.func.values.get(rt_arg) {
                            self.collect_callable_type_ref(def.ty, refs);
                        }
                    }
                }
                if !intr_name.is_some_and(intrinsic_never_uses_fallback) {
                    if let Some(fb) = fallback {
                        Self::record_ref(refs, self.interns.str(fb.link_name));
                        if let Some(sites) = call_sites.as_deref_mut() {
                            sites.push((block_id, fb.link_name));
                        }
                    }
                }
            }
            OpKind::Host { payload, .. } => {
                *needs_rt = true;
                for (_, helper) in payload.helpers() {
                    Self::record_ref(refs, self.interns.str(helper.link_name));
                }
            }
            OpKind::Const(tree) => {
                self.collect_const_refs(tree, refs, needs_rt);
            }
            OpKind::Cast { kind, from, .. } => {
                if *kind == CastKind::PointerCoercion {
                    self.collect_callable_type_ref(*from, refs);
                }
                if matches!(
                    kind,
                    CastKind::FloatToInt
                        | CastKind::PointerExposeProvenance
                        | CastKind::PointerWithExposedProvenance
                        | CastKind::PtrToPtr
                        | CastKind::Transmute
                        | CastKind::PointerCoercion
                ) {
                    *needs_rt = true;
                }
            }
            OpKind::Assert { .. } | OpKind::Zombie(_) => {
                *needs_rt = true;
            }
            OpKind::BorrowView { .. } | OpKind::RawView { .. } | OpKind::SliceView { .. } => {
                if let Some(res) = op.result {
                    if let Some(def) = self.func.values.get(res) {
                        if matches!(
                            table.pointer_form(def.ty),
                            Some(
                                PointerForm::Slot
                                    | PointerForm::FatSlice
                                    | PointerForm::FatDyn
                                    | PointerForm::FatTail
                            )
                        ) {
                            *needs_rt = true;
                        }
                    }
                }
            }
            OpKind::Binary { op: bin, ty, .. } => {
                if matches!(
                    bin,
                    BinaryOp::Offset
                        | BinaryOp::AddWithOverflow
                        | BinaryOp::SubWithOverflow
                        | BinaryOp::MulWithOverflow
                ) || table.int_repr(*ty) == IntRepr::BigInt
                {
                    *needs_rt = true;
                }
            }
            OpKind::Unary { ty, .. } => {
                if table.int_repr(*ty) == IntRepr::BigInt {
                    *needs_rt = true;
                }
            }
            OpKind::Copy(v) => {
                if let Some(def) = self.func.values.get(*v) {
                    if !matches!(def.carrier, Carrier::HostString | Carrier::NativeMap)
                        && table.needs_clone(def.ty)
                    {
                        *needs_rt = true;
                    }
                }
            }
            OpKind::Repeat { count, .. } => {
                if *count > 16 {
                    *needs_rt = true;
                }
            }
            OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. } => {}
        }
    }

    fn collect_callable_type_ref(&self, ty: TypeId, refs: &mut Option<&mut BTreeSet<JsName>>) {
        let table = self.table();
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::FnDef {
                instance: Some(inst),
                ..
            }) => {
                Self::record_ref(refs, self.interns.str(inst.link_name));
            }
            Some(TypeKind::Closure {
                fn_pointer_shim: Some(shim),
                ..
            }) => {
                Self::record_ref(refs, self.interns.str(shim.link_name));
            }
            _ => {}
        }
    }

    fn collect_const_refs(
        &self,
        root: &ConstTree,
        refs: &mut Option<&mut BTreeSet<JsName>>,
        needs_rt: &mut bool,
    ) {
        let mut stack = vec![root];
        while let Some(node) = stack.pop() {
            match node {
                ConstTree::Global { target, .. } => {
                    if let Some(link_name) = target.link_name() {
                        Self::record_ref(refs, self.interns.str(link_name));
                    }
                }
                ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
                    Self::record_ref(refs, self.interns.str(target.link_name));
                }
                ConstTree::Dyn { data, vtable, .. } => {
                    Self::record_ref(refs, self.interns.str(*vtable));
                    stack.push(data.as_ref());
                }
                ConstTree::Reference(inner) => {
                    stack.push(inner.as_ref());
                }
                ConstTree::Aggregate(items)
                | ConstTree::Variant { fields: items, .. }
                | ConstTree::Slice(items)
                | ConstTree::ConstSlot {
                    elements: items, ..
                } => {
                    for item in items.iter().rev() {
                        stack.push(item);
                    }
                }
                ConstTree::SliceAddress { .. } => {
                    *needs_rt = true;
                }
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Address(_) => {}
            }
        }
    }

    fn op_bytes(&self, op: &Op, res_ty: Option<TypeId>) -> u64 {
        let table = self.table();
        match &op.kind {
            OpKind::Const(tree) => self.const_bytes(tree, res_ty),
            OpKind::Move(_) => 0,
            OpKind::Copy(v) => match self.func.values.get(*v) {
                Some(def)
                    if !matches!(def.carrier, Carrier::HostString | Carrier::NativeMap)
                        && table.needs_clone(def.ty) =>
                {
                    12
                }
                _ => 0,
            },
            OpKind::Aggregate { ty, fields, .. } => {
                if op.result.is_some_and(|v| {
                    self.func.values.get(v).is_some_and(|def| {
                        matches!(def.carrier, Carrier::HostString | Carrier::NativeMap)
                    })
                }) {
                    return 0;
                }
                if table.is_zst(*ty) || table.transparent_field(*ty).is_some() {
                    return 0;
                }
                if table.is_primitive_enum(*ty) {
                    return 2;
                }
                if table
                    .enum_repr(*ty)
                    .is_some_and(EnumRepr::is_null_or_sentinel_niche)
                {
                    return 4;
                }
                let n = fields.len() as u64;
                match table.get(*ty).map(|d| &d.kind) {
                    Some(
                        TypeKind::Tuple(_)
                        | TypeKind::Array { .. }
                        | TypeKind::Closure { .. }
                        | TypeKind::CoroutineClosure { .. },
                    ) => 2 + 3 * n,
                    Some(TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Union { .. },
                        ..
                    }) => 4 + 5 * n,
                    Some(TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    })
                    | Some(TypeKind::Coroutine(_)) => 8 + 5 * n,
                    Some(TypeKind::RawPointer { .. }) => 14,
                    _ => 4 + 4 * n,
                }
            }
            OpKind::Repeat { count, .. } => {
                if *count == 0 {
                    2
                } else {
                    16
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                if self.is_eliminated(*base) {
                    return 0;
                }
                self.field_access_bytes(*base, *variant, *field)
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                if self.func.values.get(*v).is_some_and(|d| table.is_zst(d.ty)) {
                    return 0;
                }
                if self.is_eliminated(*base) {
                    return 4;
                }
                self.field_access_bytes(*base, *variant, *field) + 4
            }
            OpKind::Discriminant(base) => {
                let base_ty = self.func.values.get(*base).map(|d| d.ty);
                match base_ty.and_then(|ty| table.enum_repr(ty)) {
                    Some(EnumRepr::Number { .. } | EnumRepr::IntTag { fieldless: true }) => 0,
                    Some(EnumRepr::NullNiche { .. } | EnumRepr::SentinelNiche { .. }) => 10,
                    _ => 5,
                }
            }
            OpKind::SetDiscriminant { base, .. } => {
                if self.is_eliminated(*base) {
                    4
                } else {
                    9
                }
            }
            OpKind::CellAlloc(cell) => match self.func.cells.get(*cell) {
                Some(def) if !def.boxed && table.is_indirect(def.ty) => 4,
                _ => 0,
            },
            OpKind::CellLoad(cell) => match self.func.cells.get(*cell) {
                Some(def) if table.is_zst(def.ty) => 0,
                Some(def) if def.boxed => 4,
                _ => 1,
            },
            OpKind::CellStore { cell, .. } => match self.func.cells.get(*cell) {
                Some(def) if table.is_zst(def.ty) => 0,
                Some(def) if def.boxed => 7,
                _ => 4,
            },
            OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                let path_bytes = 3 * path.len() as u64;
                match res_ty.and_then(|ty| table.pointer_form(ty)) {
                    Some(PointerForm::Thin | PointerForm::Str) => 2 + path_bytes,
                    Some(
                        PointerForm::Slot
                        | PointerForm::FatSlice
                        | PointerForm::FatDyn
                        | PointerForm::FatTail,
                    ) => 14 + path_bytes,
                    None => 8 + path_bytes,
                }
            }
            OpKind::SliceView { .. } => match res_ty.and_then(|ty| table.pointer_form(ty)) {
                Some(PointerForm::Thin | PointerForm::Str) => 4,
                _ => 14,
            },
            OpKind::Deref(ptr) => {
                if self.is_eliminated(*ptr) {
                    return 0;
                }
                let ptr_ty = self.func.values.get(*ptr).map(|d| d.ty);
                match ptr_ty.and_then(|ty| table.pointer_form(ty)) {
                    Some(PointerForm::Thin | PointerForm::Str) => 0,
                    Some(PointerForm::Slot | PointerForm::FatSlice) => 8,
                    Some(PointerForm::FatDyn | PointerForm::FatTail) => 5,
                    None => 6,
                }
            }
            OpKind::StoreThrough { ptr, v } => {
                if self.func.values.get(*v).is_some_and(|d| table.is_zst(d.ty)) {
                    return 0;
                }
                if self.is_eliminated(*ptr) {
                    return 4;
                }
                let ptr_ty = self.func.values.get(*ptr).map(|d| d.ty);
                match ptr_ty.and_then(|ty| table.pointer_form(ty)) {
                    Some(PointerForm::Thin) => 5,
                    Some(PointerForm::Slot | PointerForm::FatSlice) => 11,
                    _ => 10,
                }
            }
            OpKind::Binary { op: bin, ty, .. } => self.binary_bytes(*bin, *ty),
            OpKind::Unary { op: un, ty, .. } => self.unary_bytes(*un, *ty),
            OpKind::Cast { kind, from, to, .. } => self.cast_bytes(*kind, *from, *to),
            OpKind::Call {
                callee,
                args,
                track_caller,
                semantic,
            } => self.call_bytes(callee, args.len(), *track_caller, semantic),
            OpKind::Intrinsic { args, .. } => 14 + 2 * args.len() as u64,
            OpKind::Host { args, .. } => 16 + 2 * args.len() as u64,
            OpKind::Drop { glue, path, .. } => match glue {
                DropGlue::None => 0,
                DropGlue::Direct(target) => {
                    self.renamed_len(target.link_name) + 6 + 3 * path.len() as u64
                }
                DropGlue::Dynamic => 24 + 3 * path.len() as u64,
            },
            OpKind::Assert { track_caller, .. } => {
                20 + if matches!(track_caller, CallerLocation::Site(_)) {
                    16
                } else {
                    0
                }
            }
            OpKind::Zombie(msg) => 18 + self.interns.str(*msg).map_or(0, str::len).min(48) as u64,
            OpKind::SpillRead(_) => 3,
            OpKind::SpillWrite { .. } => 6,
        }
    }

    fn field_access_bytes(&self, base: ValueId, variant: Option<u32>, field: u32) -> u64 {
        let table = self.table();
        let Some(base_ty) = self.func.values.get(base).map(|d| d.ty) else {
            return 4;
        };
        match table.field(base_ty, variant, field).map(|desc| desc.key) {
            Some(FieldKey::Transparent) => 0,
            Some(FieldKey::Index(_)) => 4,
            Some(FieldKey::Name(name_id)) => {
                1 + self.interns.str(name_id).map_or(3, str::len) as u64
            }
            None => 4,
        }
    }

    fn binary_bytes(&self, op: BinaryOp, ty: TypeId) -> u64 {
        let table = self.table();
        let is_bigint = table.int_repr(ty) == IntRepr::BigInt;
        match op {
            BinaryOp::Offset => 14,
            BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow => {
                if is_bigint {
                    18
                } else {
                    14
                }
            }
            BinaryOp::Cmp => 12,
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                if is_bigint {
                    6
                } else {
                    5
                }
            }
            BinaryOp::Mul => {
                if is_bigint {
                    16
                } else if matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Float(_))
                ) {
                    4
                } else {
                    12
                }
            }
            BinaryOp::Div | BinaryOp::Rem => {
                if is_bigint {
                    16
                } else if matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Float(_))
                ) {
                    4
                } else {
                    9
                }
            }
            BinaryOp::Add
            | BinaryOp::AddUnchecked
            | BinaryOp::Sub
            | BinaryOp::SubUnchecked
            | BinaryOp::MulUnchecked
            | BinaryOp::BitXor
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::Shl
            | BinaryOp::ShlUnchecked
            | BinaryOp::Shr
            | BinaryOp::ShrUnchecked => {
                if is_bigint {
                    16
                } else if matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Float(_))
                ) {
                    4
                } else {
                    6
                }
            }
        }
    }

    fn unary_bytes(&self, op: UnaryOp, ty: TypeId) -> u64 {
        let table = self.table();
        match op {
            UnaryOp::PtrMetadata => 5,
            UnaryOp::Not | UnaryOp::Neg => {
                if table.int_repr(ty) == IntRepr::BigInt {
                    12
                } else if matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Bool)
                ) {
                    2
                } else {
                    5
                }
            }
        }
    }

    fn cast_bytes(&self, kind: CastKind, from: TypeId, to: TypeId) -> u64 {
        let table = self.table();
        match kind {
            CastKind::Subtype => 0,
            CastKind::IntToInt | CastKind::FloatToFloat | CastKind::IntToFloat => {
                if table.int_repr(from) == IntRepr::BigInt || table.int_repr(to) == IntRepr::BigInt
                {
                    12
                } else {
                    4
                }
            }
            CastKind::FloatToInt => 12,
            CastKind::PointerCoercion => match table.get(table.peeled(from)).map(|d| &d.kind) {
                Some(TypeKind::FnDef {
                    instance: Some(inst),
                    ..
                }) => self.renamed_len(inst.link_name),
                Some(TypeKind::Closure {
                    fn_pointer_shim: Some(shim),
                    ..
                }) => 12 + self.renamed_len(shim.link_name),
                _ => 14,
            },
            CastKind::DynUpcast { slot } => {
                if slot.is_some() {
                    14
                } else {
                    0
                }
            }
            CastKind::PtrToPtr
            | CastKind::FnPtrToPtr
            | CastKind::PointerExposeProvenance
            | CastKind::PointerWithExposedProvenance
            | CastKind::Transmute => 10,
        }
    }

    fn call_bytes(
        &self,
        callee: &RCallee,
        arg_count: usize,
        track_caller: CallerLocation,
        semantic: &CallSemantic,
    ) -> u64 {
        let arg_bytes = 2 * arg_count as u64;
        let tc_bytes = match track_caller {
            CallerLocation::Site(_) => 16,
            CallerLocation::Forward => 2,
            CallerLocation::None | CallerLocation::NotTracked => 0,
        };
        match semantic {
            CallSemantic::Standard(_) => 8 + arg_bytes,
            CallSemantic::Host(_) => 16 + arg_bytes,
            CallSemantic::Ordinary | CallSemantic::GlobalAllocator | CallSemantic::RawParts => {
                match callee {
                    RCallee::Direct { link_name, .. } => {
                        self.renamed_len(*link_name) + 3 + arg_bytes + tc_bytes
                    }
                    RCallee::Foreign { symbol, .. } => self.renamed_len(*symbol) + 3 + arg_bytes,
                    RCallee::Indirect { .. } => 6 + arg_bytes + tc_bytes,
                    RCallee::Virtual { .. } => 14 + arg_bytes + tc_bytes,
                    RCallee::Runtime { member, .. } => {
                        7 + self.interns.str(*member).map_or(6, str::len) as u64 + arg_bytes
                    }
                    RCallee::Nop => 0,
                }
            }
        }
    }

    fn const_bytes(&self, root: &ConstTree, root_ty: Option<TypeId>) -> u64 {
        let table = self.table();
        let es2018 = self.opts.link.ecma_target == EcmaTarget::Es2018;
        let mut total: u64 = 0;
        let mut stack: Vec<(&ConstTree, Option<TypeId>)> = vec![(root, root_ty)];

        while let Some((node, ty)) = stack.pop() {
            match node {
                ConstTree::Unit => {
                    if !ty.is_some_and(|t| table.is_zst(t)) {
                        total += 6;
                    }
                }
                ConstTree::Scalar { bits, bytes } => {
                    let is_bigint =
                        ty.map_or(*bytes >= 8, |t| table.int_repr(t) == IntRepr::BigInt);
                    if is_bigint {
                        let digits = decimal_digits_u128(*bits);
                        total += digits + if es2018 { 10 } else { 2 };
                    } else if ty.is_some_and(|t| {
                        matches!(
                            table.get(table.peeled(t)).map(|d| &d.kind),
                            Some(TypeKind::Bool)
                        )
                    }) {
                        total += 2;
                    } else {
                        total += decimal_digits_u128(*bits).min(10);
                    }
                }
                ConstTree::Str(id) => {
                    let len = self.interns.str(*id).map_or(0, str::len) as u64;
                    if len >= 32 {
                        // Long string literals are hoisted (`constant.rs::HOIST_STRING_BYTES`).
                        total += if self.renames.is_empty() { 20 } else { 4 };
                    } else {
                        total += len + 2;
                    }
                }
                ConstTree::Global { target, offset } => {
                    let name_len = target.link_name().map_or(4, |name| self.renamed_len(name));
                    total += name_len + if *offset != 0 { 12 } else { 0 };
                }
                ConstTree::StaticField { target, path } => {
                    total += self.renamed_len(target.link_name) + 4 * path.len() as u64;
                }
                ConstTree::StaticSlice { target, path, .. } => {
                    total += self.renamed_len(target.link_name) + 4 * path.len() as u64 + 18;
                }
                ConstTree::Address(addr) => {
                    total += decimal_digits_u128(u128::from(*addr));
                }
                ConstTree::SliceAddress { .. } => {
                    total += 20;
                }
                ConstTree::Dyn { data, vtable, .. } => {
                    total += 14 + self.renamed_len(*vtable);
                    stack.push((data.as_ref(), None));
                }
                ConstTree::Reference(inner) => {
                    total += 4;
                    stack.push((inner.as_ref(), None));
                }
                ConstTree::Aggregate(items) => {
                    if items.len() > 32
                        && items
                            .iter()
                            .all(|el| matches!(el, ConstTree::Scalar { .. }))
                    {
                        total += 22;
                    } else {
                        total += 2 + 3 * items.len() as u64;
                        for item in items.iter().rev() {
                            stack.push((item, None));
                        }
                    }
                }
                ConstTree::Variant { fields, .. } => {
                    total += 8 + 3 * fields.len() as u64;
                    for item in fields.iter().rev() {
                        stack.push((item, None));
                    }
                }
                ConstTree::Slice(items)
                | ConstTree::ConstSlot {
                    elements: items, ..
                } => {
                    if items.len() > 32
                        && items
                            .iter()
                            .all(|el| matches!(el, ConstTree::Scalar { .. }))
                    {
                        total += 22;
                    } else {
                        total += 14 + 2 * items.len() as u64;
                        for item in items.iter().rev() {
                            stack.push((item, None));
                        }
                    }
                }
            }
        }
        total
    }

    fn term_bytes(
        &self,
        block_id: RBlockId,
        term: &RTerm,
        reachable_seen: usize,
        needs_rt: &mut bool,
    ) -> u64 {
        let table = self.table();
        match term {
            RTerm::Goto(target) => {
                let jump = if target.block.0 == block_id.0 + 1 {
                    0
                } else {
                    4
                };
                jump + 4 * target.args.len() as u64
            }
            RTerm::Switch { cases, default, .. } => {
                let mut edge_args = default.args.len() as u64;
                for case in cases {
                    edge_args += case.target.args.len() as u64;
                }
                let branch = match cases.len() {
                    0 => 0,
                    1 => 12,
                    n => 10 + 10 * (n as u64 + 1),
                };
                branch + 4 * edge_args
            }
            RTerm::Return(val) => {
                let non_zst = val.is_some_and(|v| {
                    self.func
                        .values
                        .get(v)
                        .is_none_or(|def| !table.is_zst(def.ty))
                });
                if non_zst {
                    8
                } else if block_id.0 as usize + 1 == self.func.blocks.len() && reachable_seen == 1 {
                    0
                } else {
                    7
                }
            }
            RTerm::Unreachable | RTerm::Throw(_) => 8,
            RTerm::Invoke { normal, unwind, .. } => {
                *needs_rt = true;
                // Protected op bytes were already accounted for via `block.all_ops()`.
                18 + 4 * (normal.args.len() + unwind.args.len()) as u64
            }
        }
    }
}

#[inline]
fn decimal_digits_u128(mut n: u128) -> u64 {
    if n < 10 {
        return 1;
    }
    let mut digits = 0u64;
    while n > 0 {
        n /= 10;
        digits += 1;
    }
    digits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{BlockTarget, FuncBuilder, SwitchCase, ThrowingOpKind};
    use crate::jir::semantic::{
        AbiSignature, DefinitionId, DirectItemRef, GlobalReference, InlineHint, ItemId, Signature,
    };
    use crate::jir::types::{IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor};

    const U32: TypeId = TypeId(1);
    const PAIR: TypeId = TypeId(2);
    const UNIT: TypeId = TypeId(3);
    const FN_DEF: TypeId = TypeId(4);
    const FN_PTR: TypeId = TypeId(5);
    const SLOT_REF: TypeId = TypeId(6);
    const NO_ORIGIN: OriginId = OriginId(0);

    fn item(local_hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash,
            },
            instantiation: 0,
        }
    }

    fn int_desc(id: TypeId) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn test_interns() -> (Interns, StrId, StrId, StrId, StrId) {
        let mut interns = Interns::new();
        let long_callee = interns.intern_str("pkg$module$helper_fn$h0123456789abcdef");
        let global_stat = interns.intern_str("pkg$module$GLOBAL_TABLE$h0011223344556677");
        let reified_fn = interns.intern_str("pkg$module$callback$h8899aabbccddeeff");
        let loop_callee = interns.intern_str("pkg$module$hot_step$h1111222233334444");

        interns.types.insert(int_desc(U32));
        interns.types.insert(TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Tuple(vec![U32, U32]),
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: PAIR,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.types.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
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
        let sig_id = interns.intern_sig(rcgjs_object::jir::types::SigDescriptor {
            inputs: vec![U32],
            output: U32,
            abi: rcgjs_object::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.types.insert(TypeDescriptor {
            id: FN_DEF,
            name: None,
            kind: TypeKind::FnDef {
                def: item(99).definition,
                sig: sig_id,
                instance: Some(DirectItemRef {
                    item: item(99),
                    link_name: reified_fn,
                }),
            },
            layout: LayoutFacts::zst(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: FN_DEF,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.types.insert(TypeDescriptor {
            id: FN_PTR,
            name: None,
            kind: TypeKind::FnPtr { sig: sig_id },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: FN_PTR,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let mut slot_ref = int_desc(SLOT_REF);
        slot_ref.kind = TypeKind::Reference {
            pointee: U32,
            mutable: true,
        };
        slot_ref.js.int = None;
        slot_ref.js.pointer_form = Some(PointerForm::Slot);
        interns.types.insert(slot_ref);

        (interns, long_callee, global_stat, reified_fn, loop_callee)
    }

    fn fn_builder(args: Vec<TypeId>, result: TypeId) -> FuncBuilder {
        FuncBuilder::new(
            item(1),
            Signature {
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: args,
                result,
            },
        )
    }

    #[test]
    fn parse_cost_mode_recognizes_exact_overrides_and_defaults_to_analytical() {
        assert_eq!(parse_cost_mode(None), AnalyticalCostMode::Analytical);
        assert_eq!(parse_cost_mode(Some("")), AnalyticalCostMode::Analytical);
        assert_eq!(parse_cost_mode(Some("1")), AnalyticalCostMode::Analytical);
        assert_eq!(
            parse_cost_mode(Some("analytical")),
            AnalyticalCostMode::Analytical
        );
        assert_eq!(parse_cost_mode(Some("exact")), AnalyticalCostMode::Exact);
        assert_eq!(parse_cost_mode(Some("EXACT")), AnalyticalCostMode::Exact);
        assert_eq!(parse_cost_mode(Some(" off ")), AnalyticalCostMode::Exact);
        assert_eq!(parse_cost_mode(Some("0")), AnalyticalCostMode::Exact);
        // Exercise the cached `cost_mode()` entrypoint as well.
        let _ = cost_mode();
    }

    #[test]
    fn inline_cost_is_monotonic_excludes_unreachable_and_discounts_fused_single_use() {
        let (interns, long_callee, _, _, _) = test_interns();
        let opts = Opts::default();
        let empty = BTreeMap::new();

        // 1. Minimal identity vs extra arithmetic ops (monotonicity).
        let mut b_small = fn_builder(vec![U32, U32], U32);
        let p0 = b_small.param(U32, NO_ORIGIN);
        let _p1 = b_small.param(U32, NO_ORIGIN);
        b_small.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
        let f_small = b_small.finish();

        let mut b_fused = fn_builder(vec![U32, U32], U32);
        let a = b_fused.param(U32, NO_ORIGIN);
        let b = b_fused.param(U32, NO_ORIGIN);
        let sum = b_fused.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: b,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let prod = b_fused.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: sum,
                r: b,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b_fused.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(prod)));
        let f_fused = b_fused.finish();

        // 2. Multi-use local cannot fuse and pays local binding + assignment overhead.
        let mut b_multi = fn_builder(vec![U32, U32], U32);
        let a = b_multi.param(U32, NO_ORIGIN);
        let b = b_multi.param(U32, NO_ORIGIN);
        let sum = b_multi.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: b,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let prod = b_multi.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: sum,
                r: sum,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b_multi.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(prod)));
        let f_multi = b_multi.finish();

        // 3. Unreachable dead block with a call and ops must not change bytes or refs.
        let mut b_dead = fn_builder(vec![U32, U32], U32);
        let p0 = b_dead.param(U32, NO_ORIGIN);
        let _p1 = b_dead.param(U32, NO_ORIGIN);
        b_dead.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
        let dead = b_dead.block();
        let _dead_call = b_dead.op(
            dead,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: long_callee,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        b_dead.terminate(dead, RTerm::Unreachable);
        let f_dead = b_dead.finish();

        let (small_b, small_refs) = estimate_inline_cost(&f_small, &interns, &empty, &opts);
        let (fused_b, _) = estimate_inline_cost(&f_fused, &interns, &empty, &opts);
        let (multi_b, _) = estimate_inline_cost(&f_multi, &interns, &empty, &opts);
        let (dead_b, dead_refs) = estimate_inline_cost(&f_dead, &interns, &empty, &opts);

        assert!(
            fused_b > small_b,
            "more ops must increase bytes: {fused_b} vs {small_b}"
        );
        assert!(
            multi_b > fused_b,
            "materialized multi-use local must cost more than single-use fused expr: {multi_b} vs {fused_b}"
        );
        assert_eq!(dead_b, small_b, "unreachable block must not add bytes");
        assert_eq!(dead_refs, small_refs, "unreachable block must not add refs");
    }

    #[test]
    fn inline_cost_applies_renames_and_collects_direct_global_and_fndef_refs() {
        let (interns, long_callee, global_stat, reified_fn, _) = test_interns();
        let opts = Opts::default();

        let mut b = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let p0 = b.param(U32, NO_ORIGIN);
        let call_res = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: long_callee,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        let _global_const = b.op(
            e,
            OpKind::Const(ConstTree::Aggregate(vec![ConstTree::Global {
                target: GlobalReference::Static(rcgjs_object::jir::semantic::StaticRef {
                    definition: item(3).definition,
                    link_name: global_stat,
                }),
                offset: 0,
            }])),
            PAIR,
            NO_ORIGIN,
        );
        let fn_zst = b.op(e, OpKind::Const(ConstTree::Unit), FN_DEF, NO_ORIGIN);
        let _fn_ptr = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: fn_zst,
                from: FN_DEF,
                to: FN_PTR,
            },
            FN_PTR,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(call_res)));
        let func = b.finish();

        let (raw_bytes, refs) = estimate_inline_cost(&func, &interns, &BTreeMap::new(), &opts);
        let renames = BTreeMap::from([(
            interns.str(long_callee).unwrap().to_owned(),
            "$a".to_owned(),
        )]);
        let (renamed_bytes, refs_renamed) = estimate_inline_cost(&func, &interns, &renames, &opts);

        assert!(
            renamed_bytes < raw_bytes,
            "short rename should shrink callee call estimate: {renamed_bytes} vs {raw_bytes}"
        );
        assert_eq!(refs, refs_renamed);
        assert!(refs.contains(interns.str(long_callee).unwrap()));
        assert!(refs.contains(interns.str(global_stat).unwrap()));
        assert!(refs.contains(interns.str(reified_fn).unwrap()));
        assert!(refs.contains("__rt"));
    }

    #[test]
    fn abi_cost_separates_loop_calls_and_tracks_in_loop_alloc_reduction() {
        let (interns, outside_callee, _, _, loop_callee) = test_interns();
        let opts = Opts::default();
        let weight = 24;

        // PreAbi: calls `outside_callee` before loop, then inside loop builds escaping `Pair`
        // and passes it to `loop_callee`.
        let mut pre = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let header = pre.block();
        let body = pre.block();
        let exit = pre.block();
        let p0 = pre.param(U32, NO_ORIGIN);
        let _out = pre.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(10),
                    link_name: outside_callee,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        pre.terminate(e, RTerm::Goto(BlockTarget::bare(header)));
        pre.terminate(
            header,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let pair_val = pre.op(
            body,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![p0, p0],
            },
            PAIR,
            NO_ORIGIN,
        );
        let _loop_res = pre.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(11),
                    link_name: loop_callee,
                },
                args: vec![pair_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        pre.terminate(body, RTerm::Goto(BlockTarget::bare(header)));
        pre.terminate(exit, RTerm::Return(Some(p0)));
        let pre_func = pre.finish();

        // AbiRewritten: caller extracts fields from `Pair` and passes flat args to `loop_callee`
        // (even before PEA deletes the now-non-escaping `Pair` aggregate!).
        let mut flat = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let header = flat.block();
        let body = flat.block();
        let exit = flat.block();
        let p0 = flat.param(U32, NO_ORIGIN);
        let _out = flat.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(10),
                    link_name: outside_callee,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        flat.terminate(e, RTerm::Goto(BlockTarget::bare(header)));
        flat.terminate(
            header,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let pair_val = flat.op(
            body,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![p0, p0],
            },
            PAIR,
            NO_ORIGIN,
        );
        let f0 = flat.op(
            body,
            OpKind::Field {
                base: pair_val,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let f1 = flat.op(
            body,
            OpKind::Field {
                base: pair_val,
                variant: None,
                field: 1,
            },
            U32,
            NO_ORIGIN,
        );
        let _loop_res = flat.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(11),
                    link_name: loop_callee,
                },
                args: vec![f0, f1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        flat.terminate(body, RTerm::Goto(BlockTarget::bare(header)));
        flat.terminate(exit, RTerm::Return(Some(p0)));
        let flat_func = flat.finish();

        let pre_est = estimate_abi_cost(&pre_func, &interns, &opts, weight);
        let flat_est = estimate_abi_cost(&flat_func, &interns, &opts, weight);

        assert_eq!(pre_est.alloc, (1, 1, 4 * weight));
        assert_eq!(flat_est.alloc, (0, 0, 0));
        assert!(pre_est
            .direct_calls
            .contains(interns.str(outside_callee).unwrap()));
        assert!(pre_est
            .direct_calls
            .contains(interns.str(loop_callee).unwrap()));
        assert!(!pre_est
            .loop_calls
            .contains(interns.str(outside_callee).unwrap()));
        assert!(pre_est
            .loop_calls
            .contains(interns.str(loop_callee).unwrap()));
        assert_eq!(pre_est.direct_calls, flat_est.direct_calls);
        assert_eq!(pre_est.loop_calls, flat_est.loop_calls);
    }

    #[test]
    fn abi_cost_recognizes_scalar_ref_box_elimination_and_invoke_calls() {
        let (interns, outside_callee, _, _, loop_callee) = test_interns();
        let opts = Opts::default();
        let weight = 24;

        // PreAbi: Slot BorrowView escapes into an `Invoke` call inside a loop.
        let mut pre = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let header = pre.block();
        let body = pre.block();
        let normal = pre.block();
        let unwind = pre.block();
        let exit = pre.block();
        let p0 = pre.param(U32, NO_ORIGIN);
        let cell = pre.cell(U32, true, NO_ORIGIN);
        pre.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
        pre.effect(e, OpKind::CellStore { cell, v: p0 }, NO_ORIGIN);
        pre.terminate(e, RTerm::Goto(BlockTarget::bare(header)));
        pre.terminate(
            header,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let slot = pre.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let _inv = pre.invoke_op(
            body,
            ThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: item(12),
                    link_name: loop_callee,
                },
                args: vec![slot],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
            BlockTarget::bare(normal),
            BlockTarget::bare(unwind),
        );
        pre.terminate(normal, RTerm::Goto(BlockTarget::bare(header)));
        pre.terminate(unwind, RTerm::Throw(None));
        pre.terminate(exit, RTerm::Return(Some(p0)));
        let pre_func = pre.finish();

        // AbiRewritten: `slot` is only dereferenced and stored through around the flat call.
        let mut flat = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let header = flat.block();
        let body = flat.block();
        let exit = flat.block();
        let p0 = flat.param(U32, NO_ORIGIN);
        let cell = flat.cell(U32, true, NO_ORIGIN);
        flat.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
        flat.effect(e, OpKind::CellStore { cell, v: p0 }, NO_ORIGIN);
        flat.terminate(e, RTerm::Goto(BlockTarget::bare(header)));
        flat.terminate(
            header,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let slot = flat.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let loaded = flat.op(body, OpKind::Deref(slot), U32, NO_ORIGIN);
        let updated = flat.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(12),
                    link_name: outside_callee,
                },
                args: vec![loaded],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        flat.effect(
            body,
            OpKind::StoreThrough {
                ptr: slot,
                v: updated,
            },
            NO_ORIGIN,
        );
        flat.terminate(body, RTerm::Goto(BlockTarget::bare(header)));
        flat.terminate(exit, RTerm::Return(Some(p0)));
        let flat_func = flat.finish();

        let pre_est = estimate_abi_cost(&pre_func, &interns, &opts, weight);
        let flat_est = estimate_abi_cost(&flat_func, &interns, &opts, weight);

        assert_eq!(pre_est.alloc, (1, 1, 4 * weight));
        assert!(pre_est
            .loop_calls
            .contains(interns.str(loop_callee).unwrap()));
        assert_eq!(flat_est.alloc, (0, 0, 0));
        assert!(flat_est
            .loop_calls
            .contains(interns.str(outside_callee).unwrap()));
    }

    #[test]
    fn abi_cost_eliminates_flat_return_spill_rebuilds_on_callee_and_caller() {
        let (interns, _, _, _, loop_callee) = test_interns();
        let opts = Opts::default();
        let weight = 24;
        let slot1 = crate::jir::repr::SpillSlot::new(1).unwrap();

        // PreAbi callee: constructs `Pair` and returns it (escapes -> 1 alloc).
        let mut pre_callee = fn_builder(vec![U32], PAIR);
        let e = FuncBuilder::ENTRY;
        let x = pre_callee.param(U32, NO_ORIGIN);
        let p = pre_callee.op(
            e,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![x, x],
            },
            PAIR,
            NO_ORIGIN,
        );
        pre_callee.terminate(e, RTerm::Return(Some(p)));
        let pre_callee_func = pre_callee.finish();

        // AbiRewritten callee: constructs `Pair`, unpacks fields to `Return` + `SpillWrite(1)`.
        let mut flat_callee = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let x = flat_callee.param(U32, NO_ORIGIN);
        let p = flat_callee.op(
            e,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![x, x],
            },
            PAIR,
            NO_ORIGIN,
        );
        let f0 = flat_callee.op(
            e,
            OpKind::Field {
                base: p,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let f1 = flat_callee.op(
            e,
            OpKind::Field {
                base: p,
                variant: None,
                field: 1,
            },
            U32,
            NO_ORIGIN,
        );
        flat_callee.effect(
            e,
            OpKind::SpillWrite {
                index: slot1,
                v: f1,
            },
            NO_ORIGIN,
        );
        flat_callee.terminate(e, RTerm::Return(Some(f0)));
        let flat_callee_func = flat_callee.finish();

        // AbiRewritten caller: calls flat callee, reads `SpillRead(1)`, rebuilds `Pair`
        // (unused or field-only -> 0 allocs).
        let mut flat_caller = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let x = flat_caller.param(U32, NO_ORIGIN);
        let r0 = flat_caller.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(11),
                    link_name: loop_callee,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        let r1 = flat_caller.op(e, OpKind::SpillRead(slot1), U32, NO_ORIGIN);
        let rebuilt = flat_caller.op(
            e,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![r0, r1],
            },
            PAIR,
            NO_ORIGIN,
        );
        let sum_a = flat_caller.op(
            e,
            OpKind::Field {
                base: rebuilt,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let sum_b = flat_caller.op(
            e,
            OpKind::Field {
                base: rebuilt,
                variant: None,
                field: 1,
            },
            U32,
            NO_ORIGIN,
        );
        let sum = flat_caller.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: sum_a,
                r: sum_b,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        flat_caller.terminate(e, RTerm::Return(Some(sum)));
        let flat_caller_func = flat_caller.finish();

        let pre_est = estimate_abi_cost(&pre_callee_func, &interns, &opts, weight);
        let flat_callee_est = estimate_abi_cost(&flat_callee_func, &interns, &opts, weight);
        let flat_caller_est = estimate_abi_cost(&flat_caller_func, &interns, &opts, weight);

        assert_eq!(pre_est.alloc, (1, 0, weight));
        assert_eq!(flat_callee_est.alloc, (0, 0, 0));
        assert_eq!(flat_caller_est.alloc, (0, 0, 0));
    }
}
