//! Interprocedural byte-initialization analysis for escaping `DirectAllocKind::Alloc` pointers.
//!
//! Computes partition-local [`RawAllocFnSummary`] values per function and solves them identically
//! across whole-program (`byte_views::analyze_reachable`) and ThinLTO (`partition_facts`).
//! When every escaping fresh raw `Alloc` flows only through non-root, non-address-taken wrappers
//! into callers that execute a guaranteed `block.fresh = false` byte-init barrier on every CFG
//! path before any wide retype or escape (and no wide/scalar/sign/erased byte views exist), the
//! program selects [`super::ByteViewPlan::RawByteInitialized`] and omits `__rt._bv_enable`.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{CellId, Op, OpKind, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, DefinitionId};
use mires_object::jir::types::{AdtKind, IntWidth, TypeId, TypeKind, TypeTable};

use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef};
use crate::item::JsName;
use crate::lower::js::value;

use super::classify::{direct_alloc_callee_kind, is_byte_int, ByteViewFuncCx, DirectAllocKind};
use super::effects::{
    is_alloc_wrapper_ty, is_pure_metadata_ret, is_safe_std_drop, is_safe_std_drop_path,
    same_byte_ptr_or_slice_to_byte_ptr,
};
use super::flow::{is_same_byte_ptr_alloc_wrapper_transmute, same_byte_ptr_sign};
use super::origins::UseSite;

/// How a fresh (`block.fresh == true`) `DirectAllocKind::Alloc` pointer is returned by a function.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum RawAllocCarrier {
    /// Returned directly as a byte pointer (or wrapped in stdlib `NonNull`/`Unique`/`Option`/`Result`).
    DirectPtr,
    /// Returned in field `field_idx` of struct `adt_def` (directly or inside `Option`/`Result`).
    StructField {
        adt_def: DefinitionId,
        field_idx: u32,
    },
}

/// How a caller consumes a fresh raw allocation arriving from a call site.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CallSiteHandling {
    /// Every CFG path from this site executes a guaranteed `block.fresh = false` byte-init barrier
    /// (or discards/deallocates the pointer) before any wide retype or escape.
    ByteInitialized,
    /// Allocation never undergoes any wide retype or non-return escape, and is returned from this
    /// caller in the given carrier while still potentially `fresh`.
    Forwards(RawAllocCarrier),
    /// Allocation may escape or undergo a wide retype while still `fresh` (fail closed).
    EscapesUninitialized,
}

impl CallSiteHandling {
    pub(crate) fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::ByteInitialized, x) | (x, Self::ByteInitialized) => x,
            (Self::Forwards(a), Self::Forwards(b)) if a == b => Self::Forwards(a),
            _ => Self::EscapesUninitialized,
        }
    }
}

/// Caller summary for all direct call sites targeting one callee `JsName`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RawAllocCallSite {
    pub(crate) callee: JsName,
    pub(crate) if_direct_ptr: CallSiteHandling,
    pub(crate) if_struct_fields: Vec<(DefinitionId, u32, CallSiteHandling)>,
}

impl RawAllocCallSite {
    pub(crate) fn handling_for(&self, carrier: RawAllocCarrier) -> CallSiteHandling {
        match carrier {
            RawAllocCarrier::DirectPtr => self.if_direct_ptr,
            RawAllocCarrier::StructField { adt_def, field_idx } => self
                .if_struct_fields
                .iter()
                .find(|&&(d, f, _)| d == adt_def && f == field_idx)
                .map_or(CallSiteHandling::EscapesUninitialized, |&(_, _, h)| h),
        }
    }
}

/// Partition-local per-function summary for interprocedural raw-alloc initialization and
/// `js_catch_unwind` trampoline unscale solving.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct RawAllocFnSummary {
    /// Set when this function directly invokes `DirectAllocKind::Alloc` and returns the fresh
    /// pointer via this carrier without any non-return escape or wide cast.
    pub(crate) direct_return_carrier: Option<RawAllocCarrier>,
    /// Set when this function has a locally byte-initialized escaping `DirectAllocKind::Alloc`.
    pub(crate) has_locally_initialized_alloc: bool,
    /// Sorted, deduplicated per-callee summaries for direct calls whose return type can carry a
    /// raw byte pointer or struct containing a raw byte pointer.
    pub(crate) call_sites: Vec<RawAllocCallSite>,
    /// Functions whose address is taken inside this function (const refs, fn-ptr casts, closure
    /// coercions, host ops, intrinsic fallbacks, foreign calls).
    pub(crate) addr_taken_callees: Vec<JsName>,
    /// Set when this 1-parameter byte-pointer function ONLY casts param 0 back to a non-scalar
    /// pointer of exact byte size `S > 0` (never reading/writing/copying/escaping it as bytes).
    pub(crate) param0_non_scalar_unscale_size: Option<u64>,
    /// Deferred `(trampoline_name, expected_elem_size)` proofs from non-scalar scaled pointers
    /// passed as `arg` to `__rt.js_catch_unwind(trampoline, arg)`.
    pub(crate) catch_unwind_checks: Vec<(JsName, u64)>,
}

impl RawAllocFnSummary {
    pub(crate) fn is_empty(&self) -> bool {
        self.direct_return_carrier.is_none()
            && !self.has_locally_initialized_alloc
            && self.call_sites.is_empty()
            && self.addr_taken_callees.is_empty()
            && self.param0_non_scalar_unscale_size.is_none()
            && self.catch_unwind_checks.is_empty()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DerivedKind {
    BytePtr,
    StructWrap {
        adt_def: DefinitionId,
        field_idx: u32,
    },
}

impl DerivedKind {
    fn into_carrier(self) -> RawAllocCarrier {
        match self {
            Self::BytePtr => RawAllocCarrier::DirectPtr,
            Self::StructWrap { adt_def, field_idx } => {
                RawAllocCarrier::StructField { adt_def, field_idx }
            }
        }
    }
}

/// Where the defining op of a candidate raw-alloc value lives inside a function CFG.
#[derive(Clone, Copy)]
enum DefLoc {
    Plain { block: RBlockId, op_idx: usize },
    Invoke { block: RBlockId, normal: RBlockId },
}

impl DefLoc {
    fn block(self) -> RBlockId {
        match self {
            Self::Plain { block, .. } | Self::Invoke { block, .. } => block,
        }
    }
}

/// Result of analyzing one function's direct `Alloc` sites and forwarding call sites.
pub(super) struct RawAllocLocalScan {
    pub(super) summary: RawAllocFnSummary,
    /// True if any direct `Alloc`/`AllocZeroed`/`Realloc` site failed closed (forces `RawByteDerefs`).
    pub(super) hard_escape: bool,
    /// True if any direct `Alloc` escaped cleanly via `ByteInitialized` or `Forwards`.
    pub(super) has_candidate: bool,
}

pub(super) fn scan_func_raw_allocs(
    cx: &ByteViewFuncCx<'_>,
    direct_alloc_sites: &[(ValueId, DirectAllocKind, &[ValueId])],
    direct_alloc_escape_flags: &[bool],
) -> RawAllocLocalScan {
    let mut summary = RawAllocFnSummary::default();
    let mut hard_escape = false;
    let mut has_candidate = false;

    let def_locs = collect_def_locs(cx);
    let cell_store_counts = collect_cell_store_counts(cx);
    let block_in_deg = collect_block_in_degrees(cx);
    let param_blocks = collect_param_blocks(cx);

    // 1. Classify escaping direct allocator calls in this function.
    for (&(res, kind, _), &escaped) in direct_alloc_sites.iter().zip(direct_alloc_escape_flags) {
        if !escaped {
            continue;
        }
        // Only plain `Alloc` (unzeroed JS `Array`, `fresh = true`) is eligible; `AllocZeroed`
        // (`Uint8Array` -> `block.typed`) and `Realloc` always fail closed.
        if kind != DirectAllocKind::Alloc {
            hard_escape = true;
            continue;
        }
        let Some(loc) = def_locs[res] else {
            hard_escape = true;
            continue;
        };
        match classify_alloc_flow(
            cx,
            loc,
            res,
            RawAllocCarrier::DirectPtr,
            &cell_store_counts,
            &block_in_deg,
            &param_blocks,
        ) {
            CallSiteHandling::ByteInitialized => {
                summary.has_locally_initialized_alloc = true;
                has_candidate = true;
            }
            CallSiteHandling::Forwards(carrier) => {
                if let Some(prev) = summary.direct_return_carrier {
                    if prev != carrier {
                        hard_escape = true;
                        continue;
                    }
                }
                summary.direct_return_carrier = Some(carrier);
                has_candidate = true;
            }
            CallSiteHandling::EscapesUninitialized => {
                hard_escape = true;
            }
        }
    }

    // 2. Collect address-taken callees and summarize direct call sites whose return type can
    //    carry a raw byte pointer or struct containing a raw byte pointer.
    collect_raw_alloc_call_sites_and_addr_taken(
        cx,
        &def_locs,
        &cell_store_counts,
        &block_in_deg,
        &param_blocks,
        &mut summary,
    );

    RawAllocLocalScan {
        summary,
        hard_escape,
        has_candidate,
    }
}

fn collect_raw_alloc_call_sites_and_addr_taken(
    cx: &ByteViewFuncCx<'_>,
    def_locs: &IndexVec<ValueId, Option<DefLoc>>,
    cell_store_counts: &IndexVec<CellId, u32>,
    block_in_deg: &IndexVec<RBlockId, u32>,
    param_blocks: &BTreeMap<ValueId, RBlockId>,
    summary: &mut RawAllocFnSummary,
) {
    let mut addr_taken: BTreeSet<JsName> = BTreeSet::new();
    let mut has_closure_coercion = false;
    let mut has_host = false;
    type SiteAcc = (
        CallSiteHandling,
        BTreeMap<(DefinitionId, u32), CallSiteHandling>,
    );
    let mut site_map: BTreeMap<JsName, SiteAcc> = BTreeMap::new();

    for (block_id, block) in cx.func.blocks.iter_enumerated() {
        if !cx.reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(c) => {
                    let _cf = visit_const_tree_refs(c, &mut |r| {
                        if let ConstTreeRef::Global(target) = r {
                            if let Some(name) = target.link_name().and_then(|id| cx.interns.str(id))
                            {
                                addr_taken.insert(JsName::from(name));
                            }
                        }
                        ControlFlow::<()>::Continue(())
                    });
                }
                OpKind::Cast { from, .. } => {
                    if let Some(from_kind) = value::kind(cx.table, cx.table.peeled(*from)) {
                        if let TypeKind::FnDef {
                            instance: Some(d), ..
                        } = from_kind
                        {
                            if let Some(name) = cx.interns.str(d.link_name) {
                                addr_taken.insert(JsName::from(name));
                            }
                        } else if matches!(from_kind, TypeKind::Closure { .. }) {
                            has_closure_coercion = true;
                        }
                    }
                }
                OpKind::Host { .. } => {
                    has_host = true;
                }
                OpKind::Intrinsic {
                    name,
                    args,
                    fallback,
                    ..
                } => {
                    let intr_name = cx.interns.str(*name);
                    if intr_name == Some("const_eval_select") {
                        if let Some(rt_arg) = args.get(2) {
                            let ty = cx.func.values[*rt_arg].ty;
                            if let Some(TypeKind::FnDef {
                                instance: Some(d), ..
                            }) = value::kind(cx.table, cx.table.peeled(ty))
                            {
                                if let Some(s) = cx.interns.str(d.link_name) {
                                    addr_taken.insert(JsName::from(s));
                                }
                            }
                        }
                    }
                    if let Some(d) = fallback {
                        if let Some(s) = cx.interns.str(d.link_name) {
                            addr_taken.insert(JsName::from(s));
                        }
                    }
                }
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    if semantic.is_host() {
                        has_host = true;
                    }
                    match callee {
                        RCallee::Foreign { symbol, .. } => {
                            if let Some(s) = cx.interns.str(*symbol) {
                                addr_taken.insert(JsName::from(s));
                            }
                        }
                        RCallee::Direct { link_name, .. } => {
                            // Skip direct allocator callees themselves (handled in step 1 above).
                            if direct_alloc_callee_kind(callee, cx.interns, cx.items).is_some() {
                                continue;
                            }
                            let Some(callee_name) = cx.interns.str(*link_name) else {
                                continue;
                            };
                            let Some(res) = op.result else {
                                continue;
                            };
                            let res_ty = cx.func.values[res].ty;
                            let (may_direct, struct_fields) = type_may_carry_raw_alloc(
                                cx.table,
                                cx.interns,
                                res_ty,
                                cx.std_crate_ids,
                            );
                            if !may_direct && struct_fields.is_empty() {
                                continue;
                            }
                            let Some(loc) = def_locs[res] else {
                                continue;
                            };
                            let direct_h = if may_direct {
                                classify_alloc_flow(
                                    cx,
                                    loc,
                                    res,
                                    RawAllocCarrier::DirectPtr,
                                    cell_store_counts,
                                    block_in_deg,
                                    param_blocks,
                                )
                            } else {
                                CallSiteHandling::EscapesUninitialized
                            };
                            let entry =
                                site_map
                                    .entry(JsName::from(callee_name))
                                    .or_insert_with(|| {
                                        (CallSiteHandling::ByteInitialized, BTreeMap::new())
                                    });
                            entry.0 = entry.0.merge(direct_h);
                            for (adt_def, field_idx) in struct_fields {
                                let field_h = classify_alloc_flow(
                                    cx,
                                    loc,
                                    res,
                                    RawAllocCarrier::StructField { adt_def, field_idx },
                                    cell_store_counts,
                                    block_in_deg,
                                    param_blocks,
                                );
                                let slot = entry
                                    .1
                                    .entry((adt_def, field_idx))
                                    .or_insert(CallSiteHandling::ByteInitialized);
                                *slot = slot.merge(field_h);
                            }
                        }
                        RCallee::Indirect { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Runtime { .. }
                        | RCallee::Nop => {}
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

    if has_host || has_closure_coercion {
        for r in &cx.item.refs {
            if has_host || r.as_str().contains("closure") {
                addr_taken.insert(r.clone());
            }
        }
    }

    summary.addr_taken_callees = addr_taken.into_iter().collect();
    summary.call_sites = site_map
        .into_iter()
        .map(|(callee, (if_direct_ptr, fields))| RawAllocCallSite {
            callee,
            if_direct_ptr,
            if_struct_fields: fields.into_iter().map(|((d, f), h)| (d, f, h)).collect(),
        })
        .collect();
}

/// Whole-program & ThinLTO shared verification for `js_catch_unwind(trampoline, scaled_arg)`.
///
/// Returns `true` iff every deferred `(trampoline, expected_size)` check is matched by a reachable
/// trampoline whose parameter 0 ONLY unscales back to a non-scalar pointer of `expected_size`.
pub(crate) fn solve_catch_unwind_trampolines<'a, I>(summaries: I) -> bool
where
    I: IntoIterator<Item = (&'a JsName, &'a RawAllocFnSummary)>,
{
    let mut unscale_sizes: BTreeMap<&'a str, u64> = BTreeMap::new();
    let mut checks: Vec<(&'a str, u64)> = Vec::new();
    for (name, summary) in summaries {
        if let Some(sz) = summary.param0_non_scalar_unscale_size {
            unscale_sizes.insert(name.as_str(), sz);
        }
        for (callee, expected_sz) in &summary.catch_unwind_checks {
            checks.push((callee.as_str(), *expected_sz));
        }
    }
    checks
        .into_iter()
        .all(|(callee, expected)| unscale_sizes.get(callee) == Some(&expected))
}

/// Whole-program & ThinLTO shared interprocedural solver.
///
/// Returns `true` iff every escaping fresh `DirectAllocKind::Alloc` in `summaries` is proven to
/// execute a guaranteed `block.fresh = false` byte-init barrier before any wide retype or escape
/// (never escaping through a root, address-taken function, conflicting carrier, or uninitialized
/// use).
pub(crate) fn solve_raw_alloc_initialized<'a, I>(
    summaries: I,
    roots_and_addr_taken: &'a BTreeSet<JsName>,
) -> bool
where
    I: IntoIterator<Item = (&'a JsName, &'a RawAllocFnSummary)>,
{
    let mut fn_summaries: BTreeMap<&'a JsName, &'a RawAllocFnSummary> = BTreeMap::new();
    let mut blocked: BTreeSet<&'a str> = roots_and_addr_taken.iter().map(JsName::as_str).collect();

    for (name, summary) in summaries {
        fn_summaries.insert(name, summary);
        for target in &summary.addr_taken_callees {
            blocked.insert(target.as_str());
        }
    }

    // Build reverse call graph `callee_name -> Vec<(caller_name, &RawAllocCallSite)>` and seed the
    // worklist with functions that directly return an uninitialized fresh `Alloc`.
    let mut callers_of: BTreeMap<&'a str, Vec<(&'a JsName, &'a RawAllocCallSite)>> =
        BTreeMap::new();
    let mut carrier_of: BTreeMap<&'a str, RawAllocCarrier> = BTreeMap::new();
    let mut worklist: Vec<&'a str> = Vec::new();
    let mut any_alloc = false;

    for (&caller, &summary) in &fn_summaries {
        if summary.has_locally_initialized_alloc {
            any_alloc = true;
        }
        if let Some(carrier) = summary.direct_return_carrier {
            any_alloc = true;
            carrier_of.insert(caller.as_str(), carrier);
            worklist.push(caller.as_str());
        }
        for site in &summary.call_sites {
            callers_of
                .entry(site.callee.as_str())
                .or_default()
                .push((caller, site));
        }
    }

    if !any_alloc {
        return false;
    }

    while let Some(callee) = worklist.pop() {
        let carrier = carrier_of[callee];
        if blocked.contains(callee) {
            return false;
        }
        let Some(callers) = callers_of.get(callee) else {
            // A reachable forwarder with no known callers cannot be proven safe (e.g. called from
            // a native body or an unrecorded indirect edge).
            return false;
        };
        for &(caller, site) in callers {
            match site.handling_for(carrier) {
                CallSiteHandling::ByteInitialized => {}
                CallSiteHandling::EscapesUninitialized => return false,
                CallSiteHandling::Forwards(caller_carrier) => {
                    let caller_key = caller.as_str();
                    if let Some(&prev) = carrier_of.get(caller_key) {
                        if prev != caller_carrier {
                            return false;
                        }
                    } else {
                        carrier_of.insert(caller_key, caller_carrier);
                        worklist.push(caller_key);
                    }
                }
            }
        }
    }

    true
}

fn collect_def_locs(cx: &ByteViewFuncCx<'_>) -> IndexVec<ValueId, Option<DefLoc>> {
    let mut locs = IndexVec::from_elem(None, cx.func.values.len());
    for (block_id, block) in cx.func.blocks.iter_enumerated() {
        if !cx.reached.contains(&block_id) {
            continue;
        }
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                locs[res] = Some(DefLoc::Plain {
                    block: block_id,
                    op_idx,
                });
            }
        }
        if let RTerm::Invoke { op, normal, .. } = &block.term {
            if let Some(res) = op.as_op().result {
                locs[res] = Some(DefLoc::Invoke {
                    block: block_id,
                    normal: normal.block,
                });
            }
        }
    }
    locs
}

fn collect_param_blocks(cx: &ByteViewFuncCx<'_>) -> BTreeMap<ValueId, RBlockId> {
    let mut map = BTreeMap::new();
    for (bid, blk) in cx.func.blocks.iter_enumerated() {
        if !cx.reached.contains(&bid) {
            continue;
        }
        for &p in &blk.params {
            map.insert(p, bid);
        }
    }
    map
}

fn collect_cell_store_counts(cx: &ByteViewFuncCx<'_>) -> IndexVec<CellId, u32> {
    let mut counts = IndexVec::from_elem(0u32, cx.func.cells.len());
    for (block_id, block) in cx.func.blocks.iter_enumerated() {
        if !cx.reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            if let OpKind::CellStore { cell, .. } = op.kind {
                counts[cell] = counts[cell].saturating_add(1);
            }
        }
    }
    counts
}

fn collect_block_in_degrees(cx: &ByteViewFuncCx<'_>) -> IndexVec<RBlockId, u32> {
    let mut deg = IndexVec::from_elem(0u32, cx.func.blocks.len());
    if !cx.func.blocks.is_empty() {
        // Count the implicit function-entry edge into block 0.
        deg[RBlockId(0)] = 1;
    }
    for (block_id, block) in cx.func.blocks.iter_enumerated() {
        if !cx.reached.contains(&block_id) {
            continue;
        }
        block.term.for_each_target(|t| {
            if cx.reached.contains(&t.block) {
                deg[t.block] = deg[t.block].saturating_add(1);
            }
        });
    }
    deg
}

/// Checks whether `ty` (after unwrapping `Option`/`Result`/stdlib alloc wrappers) can carry either
/// a direct 1-byte pointer or a struct with at least one 1-byte pointer field.
fn type_may_carry_raw_alloc(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> (bool, Vec<(DefinitionId, u32)>) {
    let mut may_direct = false;
    let mut struct_fields: BTreeSet<(DefinitionId, u32)> = BTreeSet::new();
    let mut work = vec![(ty, 0u8)];
    let mut seen = BTreeSet::new();

    while let Some((cur, depth)) = work.pop() {
        if depth > 4 || !seen.insert(cur) {
            continue;
        }
        let peeled = table.peeled(cur);
        if is_byte_ptr_or_slice_ptr(table, cur) || is_byte_ptr_or_slice_ptr(table, peeled) {
            may_direct = true;
            continue;
        }
        let Some(desc) = table.get(peeled) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Adt { def, kind, .. } => match kind {
                AdtKind::Enum { variants, .. }
                    if is_alloc_wrapper_ty(table, interns, peeled, std_crate_ids) =>
                {
                    for v in variants {
                        for f in &v.fields {
                            if !table.is_zst(f.ty) {
                                work.push((f.ty, depth + 1));
                            }
                        }
                    }
                }
                AdtKind::Struct { fields, .. }
                    if is_alloc_wrapper_ty(table, interns, peeled, std_crate_ids) =>
                {
                    for f in fields {
                        if !table.is_zst(f.ty) {
                            work.push((f.ty, depth + 1));
                        }
                    }
                }
                AdtKind::Struct { fields, .. } => {
                    for (idx, f) in fields.iter().enumerate() {
                        if field_ty_is_byte_ptr_carrier(table, interns, f.ty, std_crate_ids, 0) {
                            struct_fields.insert((*def, idx as u32));
                        }
                    }
                }
                AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque => {}
            },
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => {}
        }
    }

    (may_direct, struct_fields.into_iter().collect())
}

fn field_ty_is_byte_ptr_carrier(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
    depth: u8,
) -> bool {
    if depth > 4 {
        return false;
    }
    let peeled = table.peeled(ty);
    if is_byte_ptr_or_slice_ptr(table, ty) || is_byte_ptr_or_slice_ptr(table, peeled) {
        return true;
    }
    if !is_alloc_wrapper_ty(table, interns, peeled, std_crate_ids) {
        return false;
    }
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Adt { kind, .. } => match kind {
            AdtKind::Struct { fields, .. } => {
                fields.iter().filter(|f| !table.is_zst(f.ty)).any(|f| {
                    field_ty_is_byte_ptr_carrier(table, interns, f.ty, std_crate_ids, depth + 1)
                })
            }
            AdtKind::Enum { variants, .. } => variants.iter().any(|v| {
                v.fields.iter().filter(|f| !table.is_zst(f.ty)).any(|f| {
                    field_ty_is_byte_ptr_carrier(table, interns, f.ty, std_crate_ids, depth + 1)
                })
            }),
            AdtKind::Union { .. } | AdtKind::Opaque => false,
        },
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => false,
    }
}

fn is_raw_byte_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some((pointee, _, is_raw)) = table.ptr_info(peeled) else {
        return false;
    };
    is_raw && is_byte_int(table, pointee)
}

fn is_raw_byte_slice_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some((pointee, _, is_raw)) = table.ptr_info(peeled) else {
        return false;
    };
    is_raw
        && matches!(
            value::kind(table, table.peeled(pointee)),
            Some(TypeKind::Slice(e)) if is_byte_int(table, *e)
        )
}

fn is_byte_ptr_or_slice_ptr(table: &TypeTable, ty: TypeId) -> bool {
    is_raw_byte_ptr(table, ty) || is_raw_byte_slice_ptr(table, ty)
}

fn same_raw_byte_slice_sign(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let (Some((fp, _, fr)), Some((tp, _, tr))) = (
        table.ptr_info(table.peeled(from)),
        table.ptr_info(table.peeled(to)),
    ) else {
        return false;
    };
    if !fr || !tr {
        return false;
    }
    match (
        value::kind(table, table.peeled(fp)),
        value::kind(table, table.peeled(tp)),
    ) {
        (Some(TypeKind::Slice(fe)), Some(TypeKind::Slice(te))) => matches!(
            (
                value::kind(table, table.peeled(*fe)),
                value::kind(table, table.peeled(*te)),
            ),
            (
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    signed: s1,
                }),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    signed: s2,
                }),
            ) if s1 == s2
        ),
        _ => false,
    }
}

fn return_type_matches_carrier(
    table: &TypeTable,
    interns: &Interns,
    ret_ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
    carrier: RawAllocCarrier,
) -> bool {
    let (may_direct, struct_fields) =
        type_may_carry_raw_alloc(table, interns, ret_ty, std_crate_ids);
    match carrier {
        RawAllocCarrier::DirectPtr => may_direct,
        RawAllocCarrier::StructField { adt_def, field_idx } => {
            struct_fields.contains(&(adt_def, field_idx))
        }
    }
}

struct AllocFlowSets<'a> {
    may_kind: &'a BTreeMap<ValueId, DerivedKind>,
    must_set: &'a BTreeSet<ValueId>,
    may_cells: &'a BTreeSet<CellId>,
    safe_uses: &'a BTreeSet<((RBlockId, usize), ValueId)>,
}

#[expect(
    clippy::too_many_lines,
    reason = "two-pass may/must alias propagation and forward CFG must-initialization fixpoint"
)]
fn classify_alloc_flow(
    cx: &ByteViewFuncCx<'_>,
    def_loc: DefLoc,
    start_val: ValueId,
    initial_carrier: RawAllocCarrier,
    cell_store_counts: &IndexVec<CellId, u32>,
    block_in_deg: &IndexVec<RBlockId, u32>,
    param_blocks: &BTreeMap<ValueId, RBlockId>,
) -> CallSiteHandling {
    let initial_kind = match initial_carrier {
        RawAllocCarrier::DirectPtr => DerivedKind::BytePtr,
        RawAllocCarrier::StructField { adt_def, field_idx } => {
            DerivedKind::StructWrap { adt_def, field_idx }
        }
    };

    // Map each `Op` reference address once into its stable `(RBlockId, op_idx)` coordinate so
    // `safe_uses` never relies on pointer keys.
    let mut op_coords: BTreeMap<usize, (RBlockId, usize)> = BTreeMap::new();
    for (bid, blk) in cx.func.blocks.iter_enumerated() {
        if !cx.reached.contains(&bid) {
            continue;
        }
        for (idx, op) in blk.all_ops().enumerate() {
            op_coords.insert((op as *const Op) as usize, (bid, idx));
        }
    }

    // Pass 1: Build over-approximated `may_kind` (for escape detection) and under-approximated
    // `must_set` (for sound byte-init barrier verification). Monotone lattice per ValueId:
    // `Unvisited -> Must -> MayOnly` (each value enters `work` at most twice).
    let mut may_kind: BTreeMap<ValueId, DerivedKind> = BTreeMap::new();
    let mut must_set: BTreeSet<ValueId> = BTreeSet::new();
    let mut may_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut safe_uses: BTreeSet<((RBlockId, usize), ValueId)> = BTreeSet::new();

    may_kind.insert(start_val, initial_kind);
    must_set.insert(start_val);
    let mut work = vec![start_val];

    let insert_derived = |may: &mut BTreeMap<ValueId, DerivedKind>,
                          must: &mut BTreeSet<ValueId>,
                          work: &mut Vec<ValueId>,
                          res: ValueId,
                          kind: DerivedKind,
                          is_must: bool|
     -> bool {
        if let Some(&prev) = may.get(&res) {
            if prev != kind {
                return false;
            }
            if !is_must && must.remove(&res) {
                // Propagate loss of `must` status to downstream derived values.
                work.push(res);
            }
            return true;
        }
        may.insert(res, kind);
        if is_must {
            must.insert(res);
        }
        work.push(res);
        true
    };

    while let Some(v) = work.pop() {
        let kind = may_kind[&v];
        let is_must = must_set.contains(&v);
        for site in &cx.uses[v] {
            match site {
                UseSite::EdgeArg(param) => {
                    // Only preserve `must_set` across single-predecessor block edges so a phi
                    // merging another allocation can never alias `must_set`.
                    let param_is_must = is_must
                        && param_blocks
                            .get(param)
                            .is_some_and(|&bid| block_in_deg[bid] == 1);
                    if !insert_derived(
                        &mut may_kind,
                        &mut must_set,
                        &mut work,
                        *param,
                        kind,
                        param_is_must,
                    ) {
                        return CallSiteHandling::EscapesUninitialized;
                    }
                }
                UseSite::Return | UseSite::OtherTerm | UseSite::SwitchZero => {}
                UseSite::Op(op) => {
                    let Some(&op_key) = op_coords.get(&((*op as *const Op) as usize)) else {
                        continue;
                    };
                    match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) => {
                            safe_uses.insert((op_key, v));
                            if let Some(res) = op.result {
                                if !insert_derived(
                                    &mut may_kind,
                                    &mut must_set,
                                    &mut work,
                                    res,
                                    kind,
                                    is_must,
                                ) {
                                    return CallSiteHandling::EscapesUninitialized;
                                }
                            }
                        }
                        OpKind::CellStore { cell, v: val } if *val == v => {
                            may_cells.insert(*cell);
                            if cx.cell_has_view[*cell] {
                                // Address-taken cell: fail closed if used while Fresh.
                                continue;
                            }
                            safe_uses.insert((op_key, v));
                            let cell_must = is_must && cell_store_counts[*cell] == 1;
                            for &read_val in &cx.cell_reads[*cell] {
                                if !insert_derived(
                                    &mut may_kind,
                                    &mut must_set,
                                    &mut work,
                                    read_val,
                                    kind,
                                    cell_must,
                                ) {
                                    return CallSiteHandling::EscapesUninitialized;
                                }
                            }
                        }
                        OpKind::Discriminant(_) => {
                            safe_uses.insert((op_key, v));
                        }
                        OpKind::Binary {
                            op: BinaryOp::Eq | BinaryOp::Ne,
                            l,
                            r,
                            ..
                        } if (*l == v && cx.is_null_or_zero_const(*r))
                            || (*r == v && cx.is_null_or_zero_const(*l)) =>
                        {
                            safe_uses.insert((op_key, v));
                        }
                        OpKind::Cast { .. } | OpKind::Intrinsic { .. }
                            if cx.is_ptr_to_usize_zero_check(op, v) =>
                        {
                            safe_uses.insert((op_key, v));
                        }
                        OpKind::Field { base, field, .. } if *base == v => {
                            let base_ty = cx.func.values[*base].ty;
                            let base_peeled = cx.table.peeled(base_ty);
                            if let Some(res) = op.result {
                                let res_ty = cx.func.values[res].ty;
                                if is_pure_metadata_ret(cx.table, res_ty) {
                                    safe_uses.insert((op_key, v));
                                    continue;
                                }
                                match kind {
                                    DerivedKind::BytePtr
                                        if is_alloc_wrapper_ty(
                                            cx.table,
                                            cx.interns,
                                            base_ty,
                                            cx.std_crate_ids,
                                        ) =>
                                    {
                                        safe_uses.insert((op_key, v));
                                        if !insert_derived(
                                            &mut may_kind,
                                            &mut must_set,
                                            &mut work,
                                            res,
                                            DerivedKind::BytePtr,
                                            is_must,
                                        ) {
                                            return CallSiteHandling::EscapesUninitialized;
                                        }
                                    }
                                    DerivedKind::StructWrap { adt_def, field_idx } => {
                                        if is_alloc_wrapper_ty(
                                            cx.table,
                                            cx.interns,
                                            base_ty,
                                            cx.std_crate_ids,
                                        ) {
                                            safe_uses.insert((op_key, v));
                                            if !insert_derived(
                                                &mut may_kind,
                                                &mut must_set,
                                                &mut work,
                                                res,
                                                kind,
                                                is_must,
                                            ) {
                                                return CallSiteHandling::EscapesUninitialized;
                                            }
                                        } else if matches!(
                                            cx.table.get(base_peeled).map(|d| &d.kind),
                                            Some(TypeKind::Adt { def, .. }) if *def == adt_def
                                        ) {
                                            safe_uses.insert((op_key, v));
                                            if *field == field_idx
                                                && !insert_derived(
                                                    &mut may_kind,
                                                    &mut must_set,
                                                    &mut work,
                                                    res,
                                                    DerivedKind::BytePtr,
                                                    is_must,
                                                )
                                            {
                                                return CallSiteHandling::EscapesUninitialized;
                                            }
                                        }
                                    }
                                    DerivedKind::BytePtr => {}
                                }
                            } else {
                                safe_uses.insert((op_key, v));
                            }
                        }
                        OpKind::Aggregate { ty, fields, .. } => {
                            let peeled_ty = cx.table.peeled(*ty);
                            if is_alloc_wrapper_ty(cx.table, cx.interns, *ty, cx.std_crate_ids) {
                                if fields.iter().filter(|f| **f == v).count() == 1 {
                                    safe_uses.insert((op_key, v));
                                    if let Some(res) = op.result {
                                        if !insert_derived(
                                            &mut may_kind,
                                            &mut must_set,
                                            &mut work,
                                            res,
                                            kind,
                                            is_must,
                                        ) {
                                            return CallSiteHandling::EscapesUninitialized;
                                        }
                                    }
                                }
                            } else if kind == DerivedKind::BytePtr {
                                if let Some(TypeKind::Adt {
                                    def,
                                    kind: AdtKind::Struct { .. },
                                    ..
                                }) = cx.table.get(peeled_ty).map(|d| &d.kind)
                                {
                                    let matching: Vec<usize> = fields
                                        .iter()
                                        .enumerate()
                                        .filter_map(|(i, f)| (*f == v).then_some(i))
                                        .collect();
                                    if matching.len() == 1
                                        && fields.iter().enumerate().all(|(i, f)| {
                                            i == matching[0] || !may_kind.contains_key(f)
                                        })
                                    {
                                        safe_uses.insert((op_key, v));
                                        if let Some(res) = op.result {
                                            let next_kind = DerivedKind::StructWrap {
                                                adt_def: *def,
                                                field_idx: matching[0] as u32,
                                            };
                                            if !insert_derived(
                                                &mut may_kind,
                                                &mut must_set,
                                                &mut work,
                                                res,
                                                next_kind,
                                                is_must,
                                            ) {
                                                return CallSiteHandling::EscapesUninitialized;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        OpKind::Cast {
                            kind: ck, from, to, ..
                        } => {
                            let is_raw_byte_cast = matches!(
                                ck,
                                CastKind::PtrToPtr
                                    | CastKind::PointerCoercion
                                    | CastKind::Transmute
                            ) && is_byte_ptr_or_slice_ptr(cx.table, *from)
                                && is_byte_ptr_or_slice_ptr(cx.table, *to)
                                && (same_byte_ptr_or_slice_to_byte_ptr(cx.table, *from, *to)
                                    || same_byte_ptr_sign(cx.table, *from, *to)
                                    || same_raw_byte_slice_sign(cx.table, *from, *to));
                            let is_wrapper_transmute = *ck == CastKind::Transmute
                                && is_same_byte_ptr_alloc_wrapper_transmute(
                                    cx.table,
                                    cx.interns,
                                    *from,
                                    *to,
                                    cx.std_crate_ids,
                                );
                            if kind == DerivedKind::BytePtr
                                && (is_raw_byte_cast || is_wrapper_transmute)
                            {
                                safe_uses.insert((op_key, v));
                                if let Some(res) = op.result {
                                    if !insert_derived(
                                        &mut may_kind,
                                        &mut must_set,
                                        &mut work,
                                        res,
                                        DerivedKind::BytePtr,
                                        is_must,
                                    ) {
                                        return CallSiteHandling::EscapesUninitialized;
                                    }
                                }
                            } else if kind == DerivedKind::BytePtr
                                && value::pointee_of(cx.table, cx.table.peeled(*to))
                                    .is_some_and(|tp| cx.table.is_zst(tp))
                                && op
                                    .result
                                    .is_some_and(|r| cx.only_used_for_ptr_null_check(r))
                            {
                                safe_uses.insert((op_key, v));
                            }
                        }
                        OpKind::SliceView { ptr, .. }
                            if *ptr == v && kind == DerivedKind::BytePtr =>
                        {
                            if let Some(res) = op.result {
                                if is_raw_byte_slice_ptr(cx.table, cx.func.values[res].ty) {
                                    safe_uses.insert((op_key, v));
                                    if !insert_derived(
                                        &mut may_kind,
                                        &mut must_set,
                                        &mut work,
                                        res,
                                        DerivedKind::BytePtr,
                                        is_must,
                                    ) {
                                        return CallSiteHandling::EscapesUninitialized;
                                    }
                                }
                            }
                        }
                        OpKind::Intrinsic { name, args, .. } => {
                            let intr = cx.interns.str(*name).unwrap_or("");
                            if kind == DerivedKind::BytePtr && args.first() == Some(&v) {
                                if matches!(intr, "offset" | "arith_offset") {
                                    if let Some(res) = op.result {
                                        if is_raw_byte_ptr(cx.table, cx.func.values[res].ty) {
                                            safe_uses.insert((op_key, v));
                                            if !insert_derived(
                                                &mut may_kind,
                                                &mut must_set,
                                                &mut work,
                                                res,
                                                DerivedKind::BytePtr,
                                                is_must,
                                            ) {
                                                return CallSiteHandling::EscapesUninitialized;
                                            }
                                        }
                                    }
                                } else if intr == "aggregate_raw_ptr" {
                                    if let Some(res) = op.result {
                                        if is_raw_byte_slice_ptr(cx.table, cx.func.values[res].ty) {
                                            safe_uses.insert((op_key, v));
                                            if !insert_derived(
                                                &mut may_kind,
                                                &mut must_set,
                                                &mut work,
                                                res,
                                                DerivedKind::BytePtr,
                                                is_must,
                                            ) {
                                                return CallSiteHandling::EscapesUninitialized;
                                            }
                                        }
                                    }
                                } else if intr == "ptr_metadata"
                                    && op.result.is_none_or(|r| {
                                        is_pure_metadata_ret(cx.table, cx.func.values[r].ty)
                                    })
                                {
                                    safe_uses.insert((op_key, v));
                                }
                            }
                        }
                        OpKind::Call { callee, args, .. } => {
                            match classify_raw_alloc_helper_call(
                                cx, callee, args, v, kind, op.result,
                            ) {
                                HelperStep::Sink => {
                                    safe_uses.insert((op_key, v));
                                }
                                HelperStep::Propagate(next_kind) => {
                                    safe_uses.insert((op_key, v));
                                    if let Some(res) = op.result {
                                        if !insert_derived(
                                            &mut may_kind,
                                            &mut must_set,
                                            &mut work,
                                            res,
                                            next_kind,
                                            is_must,
                                        ) {
                                            return CallSiteHandling::EscapesUninitialized;
                                        }
                                    }
                                }
                                HelperStep::Escape => {}
                            }
                        }
                        OpKind::Drop { glue, .. } => {
                            let dropped_ty = cx.func.values[v].ty;
                            if is_safe_std_drop(
                                glue,
                                dropped_ty,
                                cx.table,
                                cx.interns,
                                cx.items,
                                cx.std_crate_ids,
                            ) {
                                safe_uses.insert((op_key, v));
                            }
                        }
                        OpKind::Const(_)
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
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
                        | OpKind::Host { .. }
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
        }
    }

    // Pass 2: Forward CFG must-initialization analysis (`true` = guaranteed `block.fresh == false`
    // on ALL paths from `def_loc`; `false` = may still be `fresh`).
    let sets = AllocFlowSets {
        may_kind: &may_kind,
        must_set: &must_set,
        may_cells: &may_cells,
        safe_uses: &safe_uses,
    };
    let mut in_init: IndexVec<RBlockId, Option<bool>> =
        IndexVec::from_elem(None, cx.func.blocks.len());
    let mut cfg_work: Vec<RBlockId> = Vec::new();
    let mut return_carrier: Option<RawAllocCarrier> = None;

    let enqueue_edge = |target: RBlockId,
                        state: bool,
                        in_init: &mut IndexVec<RBlockId, Option<bool>>,
                        cfg_work: &mut Vec<RBlockId>| {
        if !cx.reached.contains(&target) {
            return;
        }
        let next = match in_init[target] {
            None => Some(state),
            Some(prev) => Some(prev && state),
        };
        if next != in_init[target] {
            in_init[target] = next;
            cfg_work.push(target);
        }
    };

    // Process the defining block tail first (or seed `normal` entry for `Invoke`).
    match def_loc {
        DefLoc::Invoke { normal, .. } => {
            enqueue_edge(normal, false, &mut in_init, &mut cfg_work);
        }
        DefLoc::Plain { block, op_idx } => {
            let blk = &cx.func.blocks[block];
            let Some((state_after_plain, state_after_invoke)) = step_ops_slice(
                cx,
                block,
                op_idx + 1,
                &blk.plain_ops[op_idx + 1..],
                blk.term
                    .invoke_op()
                    .map(|i| (blk.plain_ops.len(), i.as_op())),
                false,
                &sets,
            ) else {
                return CallSiteHandling::EscapesUninitialized;
            };
            if !handle_term(
                cx,
                &blk.term,
                state_after_plain,
                state_after_invoke,
                &may_kind,
                &mut return_carrier,
                &mut |t, st| enqueue_edge(t, st, &mut in_init, &mut cfg_work),
            ) {
                return CallSiteHandling::EscapesUninitialized;
            }
        }
    }

    // Standard iterative CFG fixpoint.
    let def_block = def_loc.block();
    while let Some(block_id) = cfg_work.pop() {
        let Some(entry_state) = in_init[block_id] else {
            continue;
        };
        // If a back-edge loops back into `def_block` while the previous iteration's allocation may
        // still be `Fresh`, two allocations could be live across iterations (fail closed). If
        // `entry_state == true`, the previous iteration's allocation is already permanently
        // non-fresh before `def_op` runs again.
        if block_id == def_block {
            if !entry_state {
                return CallSiteHandling::EscapesUninitialized;
            }
            continue;
        }
        let blk = &cx.func.blocks[block_id];
        let Some((state_after_plain, state_after_invoke)) = step_ops_slice(
            cx,
            block_id,
            0,
            &blk.plain_ops,
            blk.term
                .invoke_op()
                .map(|i| (blk.plain_ops.len(), i.as_op())),
            entry_state,
            &sets,
        ) else {
            return CallSiteHandling::EscapesUninitialized;
        };
        if !handle_term(
            cx,
            &blk.term,
            state_after_plain,
            state_after_invoke,
            &may_kind,
            &mut return_carrier,
            &mut |t, st| enqueue_edge(t, st, &mut in_init, &mut cfg_work),
        ) {
            return CallSiteHandling::EscapesUninitialized;
        }
    }

    match return_carrier {
        None => CallSiteHandling::ByteInitialized,
        Some(carrier) => CallSiteHandling::Forwards(carrier),
    }
}

/// Steps `state` across `plain_ops` and an optional `invoke_op`.
///
/// Returns `None` if an unsafe escape or wide cast occurs while `state == false` (`Fresh`).
/// Otherwise returns `Some((state_before_invoke, state_after_invoke))`, so `RTerm::Invoke` can
/// propagate `state_before_invoke` to its `unwind` target and `state_after_invoke` to `normal`.
fn step_ops_slice(
    cx: &ByteViewFuncCx<'_>,
    block_id: RBlockId,
    base_idx: usize,
    plain_ops: &[Op],
    invoke_op: Option<(usize, &Op)>,
    mut state: bool,
    sets: &AllocFlowSets<'_>,
) -> Option<(bool, bool)> {
    for (offset, op) in plain_ops.iter().enumerate() {
        if state {
            continue;
        }
        if is_guaranteed_byte_init_barrier(cx, op, sets.may_kind, sets.must_set) {
            state = true;
            continue;
        }
        if op_escapes_fresh(cx, (block_id, base_idx + offset), op, sets) {
            return None;
        }
    }
    let state_before_invoke = state;
    if let Some((inv_idx, op)) = invoke_op {
        if !state {
            if is_guaranteed_byte_init_barrier(cx, op, sets.may_kind, sets.must_set) {
                state = true;
            } else if op_escapes_fresh(cx, (block_id, inv_idx), op, sets) {
                return None;
            }
        }
    }
    Some((state_before_invoke, state))
}

fn op_escapes_fresh(
    cx: &ByteViewFuncCx<'_>,
    op_key: (RBlockId, usize),
    op: &Op,
    sets: &AllocFlowSets<'_>,
) -> bool {
    if op
        .kind
        .uses()
        .into_iter()
        .any(|u| sets.may_kind.contains_key(&u) && !sets.safe_uses.contains(&(op_key, u)))
    {
        return true;
    }
    match &op.kind {
        OpKind::BorrowView {
            root: Root::Cell(cell),
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(cell),
            ..
        } => sets.may_cells.contains(cell),
        OpKind::CellLoad(cell) => sets.may_cells.contains(cell) && cx.cell_has_view[*cell],
        OpKind::Drop {
            root: Root::Cell(cell),
            glue:
                mires_object::jir::semantic::DropGlue::Direct(_)
                | mires_object::jir::semantic::DropGlue::Dynamic,
            ..
        } => sets.may_cells.contains(cell),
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
        | OpKind::CellStore { .. }
        | OpKind::BorrowView {
            root: Root::Value(_),
            ..
        }
        | OpKind::RawView {
            root: Root::Value(_),
            ..
        }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop {
            root: Root::Value(_),
            ..
        }
        | OpKind::Drop {
            root: Root::Cell(_),
            glue: mires_object::jir::semantic::DropGlue::None,
            ..
        }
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

fn handle_term(
    cx: &ByteViewFuncCx<'_>,
    term: &RTerm,
    state_before_invoke: bool,
    state_after_invoke: bool,
    may_kind: &BTreeMap<ValueId, DerivedKind>,
    return_carrier: &mut Option<RawAllocCarrier>,
    enqueue: &mut impl FnMut(RBlockId, bool),
) -> bool {
    match term {
        RTerm::Return(Some(rv)) => {
            if !state_after_invoke {
                if let Some(&kind) = may_kind.get(rv) {
                    let carrier = kind.into_carrier();
                    // Verify that this function's return type is guaranteed to be matched by
                    // `type_may_carry_raw_alloc` at every direct call site in every partition.
                    if !return_type_matches_carrier(
                        cx.table,
                        cx.interns,
                        cx.func.values[*rv].ty,
                        cx.std_crate_ids,
                        carrier,
                    ) {
                        return false;
                    }
                    if let Some(prev) = *return_carrier {
                        if prev != carrier {
                            return false;
                        }
                    } else {
                        *return_carrier = Some(carrier);
                    }
                }
            }
            true
        }
        RTerm::Return(None) | RTerm::Unreachable => true,
        RTerm::Throw(v) => state_after_invoke || v.is_none_or(|val| !may_kind.contains_key(&val)),
        RTerm::Goto(t) => {
            enqueue(t.block, state_after_invoke);
            true
        }
        RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } => {
            if !state_after_invoke && may_kind.contains_key(scrut) {
                return false;
            }
            for c in cases {
                enqueue(c.target.block, state_after_invoke);
            }
            enqueue(default.block, state_after_invoke);
            true
        }
        RTerm::Invoke { normal, unwind, .. } => {
            enqueue(normal.block, state_after_invoke);
            enqueue(unwind.block, state_before_invoke);
            true
        }
    }
}

fn callee_is_std(
    cx: &ByteViewFuncCx<'_>,
    item_crate_id: u64,
    target: &crate::item::LinkItem,
) -> bool {
    target.crate_name == "core"
        || target.crate_name == "alloc"
        || cx.std_crate_ids.contains(&item_crate_id)
        || target
            .jir
            .body_item_id()
            .or_else(|| target.jir.summary().and_then(|s| s.key.item))
            .is_some_and(|id| cx.std_crate_ids.contains(&id.definition.crate_id))
}

/// Returns `true` iff executing `op` is an unconditional side-effecting byte write guaranteed at
/// runtime (even when `__rt._bv === null`) to clear `block.fresh = false` on the allocation block
/// owned by `must_set`.
fn is_guaranteed_byte_init_barrier(
    cx: &ByteViewFuncCx<'_>,
    op: &Op,
    may_kind: &BTreeMap<ValueId, DerivedKind>,
    must_set: &BTreeSet<ValueId>,
) -> bool {
    match &op.kind {
        // 1. Direct 1-byte store (`*p = byte` -> `__rt.write_byte`).
        OpKind::StoreThrough { ptr, .. } => {
            must_set.contains(ptr)
                && may_kind.get(ptr) == Some(&DerivedKind::BytePtr)
                && is_raw_byte_ptr(cx.table, cx.func.values[*ptr].ty)
        }
        // 2. `write_bytes` / `volatile_set_memory` / `copy` / `copy_nonoverlapping` on a 1-byte
        //    `must_set` destination with a statically proven non-zero `count`.
        OpKind::Intrinsic { name, args, .. } => {
            let intr = cx.interns.str(*name).unwrap_or("");
            match intr {
                "write_bytes" | "volatile_set_memory" if args.len() >= 3 => {
                    let dst = args[0];
                    let count = args[2];
                    must_set.contains(&dst)
                        && may_kind.get(&dst) == Some(&DerivedKind::BytePtr)
                        && is_raw_byte_ptr(cx.table, cx.func.values[dst].ty)
                        && is_provably_nonzero_count(cx, count)
                }
                "copy" | "copy_nonoverlapping" if args.len() >= 3 => {
                    let dst = args[1];
                    let count = args[2];
                    must_set.contains(&dst)
                        && may_kind.get(&dst) == Some(&DerivedKind::BytePtr)
                        && is_raw_byte_ptr(cx.table, cx.func.values[dst].ty)
                        && is_provably_nonzero_count(cx, count)
                }
                _ => false,
            }
        }
        // 3. Runtime / stdlib calls lowering unconditionally to `write_byte` / `write_bytes` /
        //    `copy` / `copy_nonoverlapping` on a 1-byte destination.
        OpKind::Call { callee, args, .. } => match callee {
            RCallee::Runtime { member, .. } => match cx.interns.str(*member).unwrap_or("") {
                "write_byte" => args.first().is_some_and(|dst| {
                    must_set.contains(dst) && may_kind.get(dst) == Some(&DerivedKind::BytePtr)
                }),
                "write_bytes" if args.len() >= 3 => {
                    let dst = args[0];
                    let count = args[2];
                    must_set.contains(&dst)
                        && may_kind.get(&dst) == Some(&DerivedKind::BytePtr)
                        && is_provably_nonzero_count(cx, count)
                }
                "copy" | "copy_nonoverlapping" if args.len() >= 3 => {
                    let dst = args[0];
                    let count = args[2];
                    must_set.contains(&dst)
                        && may_kind.get(&dst) == Some(&DerivedKind::BytePtr)
                        && is_provably_nonzero_count(cx, count)
                }
                _ => false,
            },
            RCallee::Direct { item, link_name } => {
                let Some(name) = cx.interns.str(*link_name) else {
                    return false;
                };
                let Some(target) = cx.items.get(name) else {
                    return false;
                };
                if !callee_is_std(cx, item.definition.crate_id, target) {
                    return false;
                }
                let dp = target.debug_path.as_str();
                if matches!(
                    dp,
                    "core::ptr::write"
                        | "std::ptr::write"
                        | "core::ptr::mut_ptr::<impl *mut T>::write"
                        | "std::ptr::mut_ptr::<impl *mut T>::write"
                        | "core::ptr::non_null::NonNull::<T>::write"
                        | "std::ptr::non_null::NonNull::<T>::write"
                ) {
                    if let Some(&dst) = args.first() {
                        return must_set.contains(&dst)
                            && may_kind.get(&dst) == Some(&DerivedKind::BytePtr)
                            && is_raw_byte_ptr(cx.table, cx.func.values[dst].ty);
                    }
                }
                if matches!(
                    dp,
                    "core::ptr::write_bytes"
                        | "std::ptr::write_bytes"
                        | "core::ptr::mut_ptr::<impl *mut T>::write_bytes"
                        | "std::ptr::mut_ptr::<impl *mut T>::write_bytes"
                        | "core::ptr::non_null::NonNull::<T>::write_bytes"
                        | "std::ptr::non_null::NonNull::<T>::write_bytes"
                ) && args.len() >= 3
                {
                    let dst = args[0];
                    let count = args[2];
                    return must_set.contains(&dst)
                        && may_kind.get(&dst) == Some(&DerivedKind::BytePtr)
                        && is_raw_byte_ptr(cx.table, cx.func.values[dst].ty)
                        && is_provably_nonzero_count(cx, count);
                }
                if matches!(
                    dp,
                    "core::ptr::copy"
                        | "core::ptr::copy_nonoverlapping"
                        | "std::ptr::copy"
                        | "std::ptr::copy_nonoverlapping"
                ) && args.len() >= 3
                {
                    let dst = args[1];
                    let count = args[2];
                    return must_set.contains(&dst)
                        && may_kind.get(&dst) == Some(&DerivedKind::BytePtr)
                        && is_raw_byte_ptr(cx.table, cx.func.values[dst].ty)
                        && is_provably_nonzero_count(cx, count);
                }
                if matches!(
                    dp,
                    "core::ptr::non_null::NonNull::<T>::copy_from"
                        | "core::ptr::non_null::NonNull::<T>::copy_from_nonoverlapping"
                        | "std::ptr::non_null::NonNull::<T>::copy_from"
                        | "std::ptr::non_null::NonNull::<T>::copy_from_nonoverlapping"
                ) && args.len() >= 3
                {
                    let dst = args[0];
                    let count = args[2];
                    return must_set.contains(&dst)
                        && may_kind.get(&dst) == Some(&DerivedKind::BytePtr)
                        && is_raw_byte_ptr(cx.table, cx.func.values[dst].ty)
                        && is_provably_nonzero_count(cx, count);
                }
                false
            }
            RCallee::Foreign { .. }
            | RCallee::Indirect { .. }
            | RCallee::Virtual { .. }
            | RCallee::Nop => false,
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
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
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

/// Returns `true` iff `val` (an unsigned integer) is statically guaranteed to be `> 0` on all
/// inputs (fail-closed on wrapping arithmetic without a proven upper bound).
fn is_provably_nonzero_count(cx: &ByteViewFuncCx<'_>, val: ValueId) -> bool {
    let mut stack = vec![(val, 0u8)];
    let mut seen = BTreeSet::new();

    while let Some((cur, depth)) = stack.pop() {
        if depth > 12 || !seen.insert(cur) {
            continue;
        }
        if cx.u_consts[cur].is_some_and(|c| c > 0) {
            return true;
        }
        let Some(op) = cx.def_map[cur] else {
            continue;
        };
        match &op.kind {
            OpKind::Copy(v) | OpKind::Move(v) => stack.push((*v, depth + 1)),
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v,
                from,
                to,
            } => {
                if let (
                    Some(TypeKind::Integer {
                        signed: false,
                        width: fw,
                    }),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: tw,
                    }),
                ) = (
                    value::kind(cx.table, cx.table.peeled(*from)),
                    value::kind(cx.table, cx.table.peeled(*to)),
                ) {
                    if tw.bits() >= fw.bits() {
                        stack.push((*v, depth + 1));
                    }
                }
            }
            OpKind::Binary {
                op: BinaryOp::BitOr,
                l,
                r,
                ..
            } => {
                stack.push((*l, depth + 1));
                stack.push((*r, depth + 1));
            }
            OpKind::Binary {
                op: BinaryOp::Add,
                l,
                r,
                ..
            } => {
                let Some(max_val) = unsigned_int_max(cx.table, cx.func.values[cur].ty) else {
                    continue;
                };
                if let Some(c) = cx.u_consts[*r].filter(|&c| c > 0 && c <= max_val) {
                    if is_provably_bounded_at_most(cx, *l, max_val - c, 0) {
                        return true;
                    }
                }
                if let Some(c) = cx.u_consts[*l].filter(|&c| c > 0 && c <= max_val) {
                    if is_provably_bounded_at_most(cx, *r, max_val - c, 0) {
                        return true;
                    }
                }
            }
            OpKind::Intrinsic { name, args, .. } => {
                if cx.interns.str(*name) == Some("saturating_add") && args.len() >= 2 {
                    stack.push((args[0], depth + 1));
                    stack.push((args[1], depth + 1));
                }
            }
            OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                args,
                ..
            } if unsigned_int_max(cx.table, cx.func.values[cur].ty).is_some() => {
                if let Some(name) = cx.interns.str(*link_name) {
                    if let Some(target) = cx.items.get(name) {
                        if callee_is_std(cx, item.definition.crate_id, target) && args.len() >= 2 {
                            let dp = target.debug_path.as_str();
                            let is_std_sat_add = (dp.starts_with("core::num::")
                                || dp.starts_with("std::num::"))
                                && dp.ends_with("::saturating_add");
                            let is_std_max = matches!(
                                dp,
                                "core::cmp::max"
                                    | "std::cmp::max"
                                    | "core::cmp::Ord::max"
                                    | "std::cmp::Ord::max"
                            );
                            if is_std_sat_add || is_std_max {
                                stack.push((args[0], depth + 1));
                                stack.push((args[1], depth + 1));
                            }
                        }
                    }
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
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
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
    false
}

fn unsigned_int_max(table: &TypeTable, ty: TypeId) -> Option<u128> {
    let Some(TypeKind::Integer {
        signed: false,
        width,
    }) = value::kind(table, table.peeled(ty))
    else {
        return None;
    };
    let bits = width.bits();
    if bits == 128 {
        Some(u128::MAX)
    } else {
        Some((1u128 << bits) - 1)
    }
}

fn is_provably_bounded_at_most(
    cx: &ByteViewFuncCx<'_>,
    val: ValueId,
    bound: u128,
    depth: u8,
) -> bool {
    if depth > 8 {
        return false;
    }
    if cx.u_consts[val].is_some_and(|c| c <= bound) {
        return true;
    }
    let Some(op) = cx.def_map[val] else {
        return false;
    };
    match &op.kind {
        OpKind::Copy(v) | OpKind::Move(v) => is_provably_bounded_at_most(cx, *v, bound, depth + 1),
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v,
            from,
            to,
        } => {
            if let (Some(from_max), Some(_to_max)) = (
                unsigned_int_max(cx.table, *from),
                unsigned_int_max(cx.table, *to),
            ) {
                if from_max <= bound {
                    return true;
                }
                return is_provably_bounded_at_most(cx, *v, bound, depth + 1);
            }
            false
        }
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l,
            r,
            ..
        } => {
            cx.u_consts[*l].is_some_and(|m| m <= bound)
                || cx.u_consts[*r].is_some_and(|m| m <= bound)
        }
        OpKind::Binary {
            op: BinaryOp::Shr,
            r,
            ..
        } => {
            let Some(max_v) = unsigned_int_max(cx.table, cx.func.values[val].ty) else {
                return false;
            };
            cx.u_consts[*r].is_some_and(|s| s > 0 && s < 128 && (max_v >> s) <= bound)
        }
        OpKind::Binary {
            op: BinaryOp::Div,
            r,
            ..
        } => {
            let Some(max_v) = unsigned_int_max(cx.table, cx.func.values[val].ty) else {
                return false;
            };
            cx.u_consts[*r].is_some_and(|d| d >= 2 && (max_v / d) <= bound)
        }
        OpKind::Binary {
            op: BinaryOp::Rem,
            r,
            ..
        } => cx.u_consts[*r].is_some_and(|m| m >= 1 && (m - 1) <= bound),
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

enum HelperStep {
    Sink,
    Propagate(DerivedKind),
    Escape,
}

fn classify_raw_alloc_helper_call(
    cx: &ByteViewFuncCx<'_>,
    callee: &RCallee,
    args: &[ValueId],
    v: ValueId,
    kind: DerivedKind,
    result: Option<ValueId>,
) -> HelperStep {
    if matches!(callee, RCallee::Nop) {
        return HelperStep::Sink;
    }
    if args.iter().filter(|a| **a == v).count() != 1 {
        return HelperStep::Escape;
    }
    match callee {
        RCallee::Nop => HelperStep::Sink,
        RCallee::Runtime { member, .. } => match cx.interns.str(*member).unwrap_or("") {
            "dealloc" | "ptr_is_null" => HelperStep::Sink,
            _ => HelperStep::Escape,
        },
        RCallee::Foreign { symbol, .. } => {
            let sym = cx.interns.str(*symbol).unwrap_or("");
            if sym.contains("__rust_dealloc") {
                HelperStep::Sink
            } else {
                HelperStep::Escape
            }
        }
        RCallee::Direct { item, link_name } => {
            let name = cx.interns.str(*link_name).unwrap_or("");
            if name.contains("__rust_dealloc") {
                return HelperStep::Sink;
            }
            let Some(target) = cx.items.get(name) else {
                return HelperStep::Escape;
            };
            let dp = target.debug_path.as_str();
            let target_is_std = callee_is_std(cx, item.definition.crate_id, target);
            if dp.starts_with("alloc::alloc::Global::deallocate")
                || dp.starts_with("alloc::Global::deallocate")
                || dp.starts_with("<alloc::alloc::Global as core::alloc::Allocator>::deallocate")
                || dp.starts_with("<alloc::Global as core::alloc::Allocator>::deallocate")
                || dp.starts_with("alloc::alloc::dealloc")
                || dp.starts_with("core::ptr::const_ptr::<impl *const T>::is_null")
                || dp.starts_with("core::ptr::mut_ptr::<impl *mut T>::is_null")
                || is_safe_std_drop_path(dp)
                || (target_is_std
                    && (dp.starts_with("std::alloc::Global::deallocate")
                        || (dp.starts_with("<std::alloc::Global as ")
                            && dp.ends_with("::deallocate"))
                        || dp.starts_with("std::alloc::dealloc")
                        || dp.starts_with("std::ptr::const_ptr::<impl *const T>::is_null")
                        || dp.starts_with("std::ptr::mut_ptr::<impl *mut T>::is_null")
                        || dp.ends_with("::deallocate")
                        || dp.ends_with("::deallocate_managed")
                        || dp.ends_with("::dealloc_elems")
                        || dp.contains("mires_typed_dealloc")))
            {
                return HelperStep::Sink;
            }
            if !target_is_std {
                return HelperStep::Escape;
            }

            // Stdlib `Option`/`Result` pure wrappers (`ok_or`, `unwrap`, `unwrap_unchecked`).
            if (dp.starts_with("core::option::Option")
                || dp.starts_with("std::option::Option")
                || dp.starts_with("core::result::Result")
                || dp.starts_with("std::result::Result"))
                && args.first() == Some(&v)
                && (dp.ends_with("::ok_or")
                    || dp.ends_with("::unwrap")
                    || dp.ends_with("::unwrap_unchecked")
                    || dp.ends_with("::ok"))
            {
                return HelperStep::Propagate(kind);
            }

            if kind != DerivedKind::BytePtr {
                return HelperStep::Escape;
            }

            let is_non_null = dp.starts_with("core::ptr::non_null::NonNull")
                || dp.starts_with("std::ptr::non_null::NonNull")
                || dp.starts_with("ptr::non_null::NonNull");
            let is_unique = dp.starts_with("core::ptr::unique::Unique")
                || dp.starts_with("std::ptr::unique::Unique")
                || dp.starts_with("ptr::unique::Unique");
            let is_raw_ptr = dp.starts_with("core::ptr::mut_ptr::<impl *mut T>::")
                || dp.starts_with("core::ptr::const_ptr::<impl *const T>::")
                || dp.starts_with("std::ptr::mut_ptr::<impl *mut T>::")
                || dp.starts_with("std::ptr::const_ptr::<impl *const T>::");

            if (is_non_null || is_unique)
                && args.first() == Some(&v)
                && (dp.ends_with("::new_unchecked")
                    || dp.ends_with("::new")
                    || dp.ends_with("::as_ptr")
                    || dp.ends_with("::as_mut_ptr")
                    || dp.ends_with("::as_non_null_ptr")
                    || dp.ends_with("::slice_from_raw_parts"))
            {
                if result.is_some_and(|r| {
                    let rt = cx.func.values[r].ty;
                    is_byte_ptr_or_slice_ptr(cx.table, rt)
                        || is_alloc_wrapper_ty(cx.table, cx.interns, rt, cx.std_crate_ids)
                }) {
                    return HelperStep::Propagate(DerivedKind::BytePtr);
                }
                return HelperStep::Escape;
            }
            if is_non_null && args.first() == Some(&v) && dp.ends_with("::len") {
                if result.is_none_or(|r| is_pure_metadata_ret(cx.table, cx.func.values[r].ty)) {
                    return HelperStep::Sink;
                }
                return HelperStep::Escape;
            }
            if (is_raw_ptr || is_non_null)
                && args.first() == Some(&v)
                && (dp.ends_with("::add")
                    || dp.ends_with("::sub")
                    || dp.ends_with("::offset")
                    || dp.ends_with("::wrapping_add")
                    || dp.ends_with("::wrapping_sub")
                    || dp.ends_with("::wrapping_offset")
                    || dp.ends_with("::byte_add")
                    || dp.ends_with("::byte_sub")
                    || dp.ends_with("::byte_offset"))
                && result.is_some_and(|r| {
                    let rt = cx.func.values[r].ty;
                    is_raw_byte_ptr(cx.table, rt)
                        || is_alloc_wrapper_ty(cx.table, cx.interns, rt, cx.std_crate_ids)
                })
            {
                return HelperStep::Propagate(DerivedKind::BytePtr);
            }
            if (is_raw_ptr || is_non_null || is_unique)
                && args.first() == Some(&v)
                && (dp.ends_with("::cast") || dp.contains("::cast::<"))
            {
                if let Some(res) = result {
                    let res_ty = cx.table.peeled(cx.func.values[res].ty);
                    let src_ty = cx.table.peeled(cx.func.values[v].ty);
                    if is_byte_ptr_or_slice_ptr(cx.table, src_ty)
                        && is_byte_ptr_or_slice_ptr(cx.table, res_ty)
                        && (same_byte_ptr_or_slice_to_byte_ptr(cx.table, src_ty, res_ty)
                            || same_byte_ptr_sign(cx.table, src_ty, res_ty)
                            || same_raw_byte_slice_sign(cx.table, src_ty, res_ty))
                    {
                        return HelperStep::Propagate(DerivedKind::BytePtr);
                    }
                }
                return HelperStep::Escape;
            }
            if matches!(
                dp,
                "core::ptr::slice_from_raw_parts"
                    | "core::ptr::slice_from_raw_parts_mut"
                    | "std::ptr::slice_from_raw_parts"
                    | "std::ptr::slice_from_raw_parts_mut"
            ) && args.first() == Some(&v)
            {
                if let Some(res) = result {
                    if is_raw_byte_slice_ptr(cx.table, cx.func.values[res].ty) {
                        return HelperStep::Propagate(DerivedKind::BytePtr);
                    }
                }
            }
            HelperStep::Escape
        }
        RCallee::Indirect { .. } | RCallee::Virtual { .. } => HelperStep::Escape,
    }
}
