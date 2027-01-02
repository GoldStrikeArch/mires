//! Per-function cast/deref classification, hazard collection, and local scalar byte-copy matching.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, DropGlue};
use mires_object::jir::types::{
    FloatWidth, IntWidth, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::analysis::std_index::adt_short_name;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;

use super::flow::same_byte_ptr_sign;
use super::origins::{
    collect_def_map, collect_unsigned_consts, collect_value_uses, collect_zero_consts,
    propagate_scalar_origins, UseSite, ValueUses,
};
use super::reach::reachable_blocks;
use super::{
    ByteViewHazard, CastHazard, CastHazardKind, LocalScalarByteCopy, LocalScalarByteCopyKind,
    ScalarOrigin, ScalarView, WideIntWidth,
};

/// Collected candidate pointer-cast sites in one function that need escape analysis.
#[derive(Default)]
pub(super) struct CastHits<'a> {
    pub(super) unscale_uninit_casts: Vec<(ValueId, Option<ValueId>)>,
    pub(super) non_scalar_scales: Vec<(ValueId, u64, TypeId)>,
    pub(super) scalar_scales: Vec<(ValueId, u64, TypeId, ScalarView)>,
    pub(super) direct_alloc_sites: Vec<(ValueId, DirectAllocKind, &'a [ValueId])>,
    pub(super) byte_unscale_casts: Vec<(ValueId, u64)>,
}

/// Kind of direct raw-allocator call outside `in_stdlib_alloc`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DirectAllocKind {
    Alloc,
    AllocZeroed,
    Realloc,
}

/// Per-function context for byte-view escape and alignment checks.
pub(super) struct ByteViewFuncCx<'a> {
    pub(super) item: &'a LinkItem,
    pub(super) func: &'a Func,
    pub(super) table: &'a TypeTable,
    pub(super) interns: &'a Interns,
    pub(super) items: &'a BTreeMap<JsName, LinkItem>,
    pub(super) std_crate_ids: &'a BTreeSet<u64>,
    pub(super) in_stdlib_alloc: bool,
    pub(super) reached: BTreeSet<RBlockId>,
    pub(super) def_map: IndexVec<ValueId, Option<&'a Op>>,
    pub(super) uses: IndexVec<ValueId, Vec<UseSite<'a>>>,
    pub(super) cell_reads: IndexVec<CellId, Vec<ValueId>>,
    pub(super) cell_has_view: IndexVec<CellId, bool>,
    pub(super) zero_consts: IndexVec<ValueId, bool>,
    pub(super) u_consts: IndexVec<ValueId, Option<u128>>,
    pub(super) scalar_origins: IndexVec<ValueId, Option<ScalarOrigin>>,
    pub(super) debug: bool,
}

/// Computes the [`ByteViewHazard`] flags for a single function.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy wrapper preserved for byte_views unit tests without PodFlatPlan"
    )
)]
pub(super) fn analyze_func(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    items: &BTreeMap<JsName, LinkItem>,
    std_crate_ids: &BTreeSet<u64>,
    debug: bool,
) -> ByteViewHazard {
    let (mut h, _) =
        analyze_func_with_raw_alloc(item, func, interns, items, std_crate_ids, None, debug);
    if h.raw_alloc_candidate() || h.has_catch_unwind_checks() {
        h.set(ByteViewHazard::RAW_BYTE_DEREFS);
    }
    h
}

/// Computes the [`ByteViewHazard`] flags and partition-local [`super::raw_alloc::RawAllocFnSummary`]
/// for a single function with optional [`PodFlatPlan`].
pub(super) fn analyze_func_with_raw_alloc(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    items: &BTreeMap<JsName, LinkItem>,
    std_crate_ids: &BTreeSet<u64>,
    pod_flat: Option<&PodFlatPlan>,
    debug: bool,
) -> (ByteViewHazard, super::raw_alloc::RawAllocFnSummary) {
    let ty_table = &interns.types;
    let in_stdlib_alloc = is_stdlib_alloc_wrapper(item, std_crate_ids);
    let reached = reachable_blocks(func, ty_table);
    let ValueUses {
        uses,
        cell_reads,
        cell_has_view,
    } = collect_value_uses(func, &reached);
    let def_map = collect_def_map(func, &reached);
    let zero_consts = collect_zero_consts(func, &reached);
    let u_consts = collect_unsigned_consts(func, ty_table, &reached);

    let mut hazards = ByteViewHazard::default();
    let mut cast_hits = CastHits::default();
    let mut wide_rawvec_byte_ptrs: Vec<(ValueId, u64)> = Vec::new();

    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Cast { .. } => {
                    if let Some(CastHazard { kind, reason }) = classify_cast(
                        ty_table,
                        interns,
                        in_stdlib_alloc,
                        pod_flat,
                        op,
                        &mut cast_hits,
                    ) {
                        if debug {
                            eprintln!(
                                "[bv] {} ({}): {reason}",
                                item.name.as_str(),
                                item.debug_path
                            );
                        }
                        hazards.record_cast(kind);
                    }
                }
                OpKind::SliceView { ptr, .. } => {
                    if let Some(res) = op.result {
                        let res_ty = func.values[res].ty;
                        if is_byte_slice_or_str_ptr(ty_table, res_ty) {
                            let ptr_ty = func.values[*ptr].ty;
                            if ptr_pointee_is_wide_or_erased(ty_table, pod_flat, ptr_ty) {
                                if debug {
                                    eprintln!(
                                        "[bv] {} ({}): slice_view",
                                        item.name.as_str(),
                                        item.debug_path
                                    );
                                }
                                hazards.set(ByteViewHazard::RAW_BYTE_DEREFS);
                            }
                        }
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let intr = interns.str(*name).unwrap_or("");
                    if intr == "aggregate_raw_ptr" {
                        if let (Some(res), Some(data)) = (op.result, args.first()) {
                            let res_ty = func.values[res].ty;
                            if is_byte_ptr_or_slice_or_str(ty_table, res_ty) {
                                let data_ty = func.values[*data].ty;
                                if ptr_pointee_is_wide_or_erased(ty_table, pod_flat, data_ty) {
                                    if debug {
                                        eprintln!(
                                            "[bv] {} ({}): aggregate_raw_ptr",
                                            item.name.as_str(),
                                            item.debug_path
                                        );
                                    }
                                    hazards.set(ByteViewHazard::RAW_BYTE_DEREFS);
                                }
                            }
                        }
                    }
                }
                OpKind::Call { callee, args, .. } => {
                    if !in_stdlib_alloc {
                        if let Some(alloc_kind) = direct_alloc_callee_kind(callee, interns, items) {
                            if let Some(res) = op.result {
                                cast_hits.direct_alloc_sites.push((
                                    res,
                                    alloc_kind,
                                    args.as_slice(),
                                ));
                            } else {
                                if debug {
                                    eprintln!(
                                        "[bv] {} ({}): direct_alloc_no_result",
                                        item.name.as_str(),
                                        item.debug_path
                                    );
                                }
                                hazards.set(ByteViewHazard::RAW_BYTE_DEREFS);
                            }
                        }
                    }
                }
                OpKind::Field { base, .. } => {
                    if !in_stdlib_alloc {
                        if let Some(res) = op.result {
                            let base_ty = func.values[*base].ty;
                            let res_ty = func.values[res].ty;
                            if let Some(elem_size) = wide_vec_or_rawvec_elem_size(
                                ty_table,
                                interns,
                                base_ty,
                                std_crate_ids,
                            ) {
                                if is_byte_ptr_or_rawvec_inner(
                                    ty_table,
                                    interns,
                                    res_ty,
                                    std_crate_ids,
                                ) {
                                    wide_rawvec_byte_ptrs.push((res, elem_size));
                                }
                            }
                        }
                    }
                }
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    if !in_stdlib_alloc {
                        if let Some(res) = op.result {
                            let res_ty = func.values[res].ty;
                            if is_byte_ptr_or_rawvec_inner(ty_table, interns, res_ty, std_crate_ids)
                            {
                                if let Some(elem_size) = root_wide_vec_elem_size(
                                    func,
                                    ty_table,
                                    interns,
                                    root,
                                    path,
                                    std_crate_ids,
                                ) {
                                    wide_rawvec_byte_ptrs.push((res, elem_size));
                                }
                            }
                        }
                    }
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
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
                | OpKind::VtableEq { .. } => {}
            }
        }
    }

    let scalar_scale_origins: Vec<(ValueId, ScalarView)> = cast_hits
        .scalar_scales
        .iter()
        .map(|&(val, _, _, view)| (val, view))
        .collect();
    let scalar_origins = propagate_scalar_origins(func, &reached, ty_table, &scalar_scale_origins);

    let cx = ByteViewFuncCx {
        item,
        func,
        table: ty_table,
        interns,
        items,
        std_crate_ids,
        in_stdlib_alloc,
        reached,
        def_map,
        uses,
        cell_reads,
        cell_has_view,
        zero_consts,
        u_consts,
        scalar_origins,
        debug,
    };

    let mut catch_unwind_checks: Vec<(JsName, u64)> = Vec::new();
    let direct_alloc_escape_flags = cx.check_escape_hazards(
        &cast_hits,
        wide_rawvec_byte_ptrs,
        &mut hazards,
        &mut catch_unwind_checks,
    );
    let mut raw_alloc_scan = super::raw_alloc::scan_func_raw_allocs(
        &cx,
        &cast_hits.direct_alloc_sites,
        &direct_alloc_escape_flags,
    );
    if raw_alloc_scan.hard_escape {
        hazards.set(ByteViewHazard::RAW_BYTE_DEREFS);
    }
    if raw_alloc_scan.has_candidate {
        hazards.set(ByteViewHazard::RAW_ALLOC_CANDIDATE);
    }
    if !hazards.raw_byte_derefs() {
        raw_alloc_scan.summary.param0_non_scalar_unscale_size =
            cx.compute_param0_non_scalar_unscale_size(pod_flat);
        if !catch_unwind_checks.is_empty() {
            catch_unwind_checks.sort();
            catch_unwind_checks.dedup();
            raw_alloc_scan.summary.catch_unwind_checks = catch_unwind_checks;
            hazards.set(ByteViewHazard::HAS_CATCH_UNWIND_CHECKS);
        }
    }
    (hazards, raw_alloc_scan.summary)
}

impl<'a> ByteViewFuncCx<'a> {
    pub(super) fn check_escape_hazards(
        &self,
        cast_hits: &CastHits<'_>,
        wide_rawvec_byte_ptrs: Vec<(ValueId, u64)>,
        hazards: &mut ByteViewHazard,
        catch_unwind_checks: &mut Vec<(JsName, u64)>,
    ) -> Vec<bool> {
        let mut direct_alloc_escape_flags = Vec::with_capacity(cast_hits.direct_alloc_sites.len());
        for &(res, alloc_kind, args) in &cast_hits.direct_alloc_sites {
            if let Some(why) = self.direct_alloc_escapes(res, alloc_kind, args) {
                if self.debug {
                    eprintln!(
                        "[bv] {} ({}): direct_alloc ({why})",
                        self.item.name.as_str(),
                        self.item.debug_path
                    );
                }
                direct_alloc_escape_flags.push(true);
            } else {
                direct_alloc_escape_flags.push(false);
            }
        }

        for &(src, res) in &cast_hits.unscale_uninit_casts {
            if !self.unscale_uninit_source_is_private(src, res) {
                if self.debug {
                    eprintln!(
                        "[bv] {} ({}): unscale_uninit_shared_or_escaped",
                        self.item.name.as_str(),
                        self.item.debug_path
                    );
                }
                hazards.set(ByteViewHazard::RAW_BYTE_DEREFS);
            }
        }

        for &(val, elem_size, eff_from) in &cast_hits.non_scalar_scales {
            let mut local_checks = Vec::new();
            if let Some(why) =
                self.scale_value_escapes(val, elem_size, eff_from, None, Some(&mut local_checks))
            {
                if self.debug {
                    eprintln!(
                        "[bv] {} ({}): non_scalar_scale_escape ({why})",
                        self.item.name.as_str(),
                        self.item.debug_path
                    );
                }
                hazards.set(ByteViewHazard::RAW_BYTE_DEREFS);
            } else {
                catch_unwind_checks.extend(local_checks);
            }
        }

        for &(val, elem_size, eff_from, view) in &cast_hits.scalar_scales {
            if let Some(why) =
                self.scale_value_escapes(val, elem_size, eff_from, view.int_or_char(), None)
            {
                if view
                    .int_or_char()
                    .is_some_and(|orig| self.classify_local_scalar_byte_copy(val, orig).is_some())
                {
                    continue;
                }
                if self.debug {
                    eprintln!(
                        "[bv] {} ({}): scalar_scale_escape ({why})",
                        self.item.name.as_str(),
                        self.item.debug_path
                    );
                }
                hazards.set(ByteViewHazard::SCALAR_BYTE_VIEWS);
            }
        }

        for (val, elem_size) in wide_rawvec_byte_ptrs {
            if self.rawvec_byte_ptr_escapes(val, elem_size) {
                if self.debug {
                    eprintln!(
                        "[bv] {} ({}): rawvec_byte_ptr_escape",
                        self.item.name.as_str(),
                        self.item.debug_path
                    );
                }
                hazards.set(ByteViewHazard::RAW_BYTE_DEREFS);
            }
        }

        if !cast_hits.byte_unscale_casts.is_empty() && !hazards.byte_unscale_cast() {
            // Every `direct_alloc_sites` result is already accounted for: non-escaping sites are
            // clean fresh allocations, and escaping sites force `RAW_ALLOC_CANDIDATE` or
            // `RAW_BYTE_DEREFS` in `scan_func_raw_allocs` (neither can remain `ProxyFreeElideScalar`).
            let alloc_results: BTreeSet<ValueId> = cast_hits
                .direct_alloc_sites
                .iter()
                .map(|&(res, _, _)| res)
                .collect();
            let mut scale_sizes = BTreeMap::new();
            for &(val, elem_size, _) in &cast_hits.non_scalar_scales {
                scale_sizes.insert(val, elem_size);
            }
            for &(val, elem_size, _, _) in &cast_hits.scalar_scales {
                scale_sizes.insert(val, elem_size);
            }
            for &(src, to_size) in &cast_hits.byte_unscale_casts {
                if !self.byte_unscale_source_is_clean(src, to_size, &alloc_results, &scale_sizes) {
                    if self.debug {
                        eprintln!(
                            "[bv] {} ({}): byte_unscale_cast_may_refuse (size={to_size})",
                            self.item.name.as_str(),
                            self.item.debug_path
                        );
                    }
                    hazards.set(ByteViewHazard::BYTE_UNSCALE_CAST);
                    break;
                }
            }
        }
        direct_alloc_escape_flags
    }

    /// Returns `true` only when a user-code 1-byte pointer cast to a `to_size`-byte target is
    /// statically proven to originate exclusively from clean non-escaping raw-alloc calls,
    /// matching-width `scale` / `scale_scalar` casts, or constant null/dangling pointers (so
    /// `__rt.unscale` can never materialize an `_unscale_refuse_view` Proxy at runtime).
    fn byte_unscale_source_is_clean(
        &self,
        src: ValueId,
        to_size: u64,
        clean_allocs: &BTreeSet<ValueId>,
        scale_sizes: &BTreeMap<ValueId, u64>,
    ) -> bool {
        let mut visited = BTreeSet::new();
        let mut work = vec![src];
        while let Some(v) = work.pop() {
            if !visited.insert(v) {
                continue;
            }
            if clean_allocs.contains(&v) || scale_sizes.get(&v).is_some_and(|&sz| sz == to_size) {
                continue;
            }
            let Some(op) = self.def_map.get(v).copied().flatten() else {
                // Non-entry block param: trace all incoming reachable edges; entry param fails closed.
                let Some((target_bid, param_idx)) =
                    self.func.blocks.iter_enumerated().find_map(|(bid, b)| {
                        (bid != RBlockId(0) && self.reached.contains(&bid))
                            .then(|| b.params.iter().position(|&p| p == v).map(|idx| (bid, idx)))
                            .flatten()
                    })
                else {
                    return false;
                };
                let mut found_edge = false;
                for (bid, block) in self.func.blocks.iter_enumerated() {
                    if !self.reached.contains(&bid) {
                        continue;
                    }
                    for (t, args) in block.term.edges() {
                        if t == target_bid {
                            let Some(&arg) = args.get(param_idx) else {
                                return false;
                            };
                            found_edge = true;
                            work.push(arg);
                        }
                    }
                }
                if !found_edge {
                    return false;
                }
                continue;
            };
            match &op.kind {
                OpKind::Const(_) => {}
                OpKind::Copy(u)
                | OpKind::Move(u)
                | OpKind::Cast { v: u, .. }
                | OpKind::Field { base: u, .. } => work.push(*u),
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    ..
                } => work.push(*l),
                OpKind::Aggregate { fields, .. } if !fields.is_empty() => {
                    for &f in fields {
                        work.push(f);
                    }
                }
                OpKind::Intrinsic { name, args, .. }
                    if matches!(
                        self.interns.str(*name),
                        Some("transmute" | "offset" | "arith_offset")
                    ) && !args.is_empty() =>
                {
                    work.push(args[0]);
                }
                OpKind::CellLoad(cell) => {
                    if self.cell_has_view[*cell] {
                        return false;
                    }
                    let mut found_store = false;
                    for (bid, block) in self.func.blocks.iter_enumerated() {
                        if !self.reached.contains(&bid) {
                            continue;
                        }
                        for sop in block.all_ops() {
                            if let OpKind::CellStore { cell: c, v: sv } = sop.kind {
                                if c == *cell {
                                    found_store = true;
                                    work.push(sv);
                                }
                            }
                        }
                    }
                    if !found_store {
                        return false;
                    }
                }
                OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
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
                | OpKind::VtableEq { .. } => return false,
            }
        }
        true
    }

    /// Checks whether an `unscale_uninit` cast's source pointer comes from a function-local cell
    /// (`OpKind::CellAlloc`) that is NEVER observed as bytes or escaped outside `unscale_uninit`
    /// casts (e.g., `core::slice::sort`'s local `MaybeUninit<[u8; N]>` scratch buffer).
    pub(super) fn unscale_uninit_source_is_private(
        &self,
        src: ValueId,
        cast_res: Option<ValueId>,
    ) -> bool {
        let Some(cell) = self.trace_to_local_cell(src) else {
            return false;
        };
        // Ensure `cell` is never written to via `CellStore` with a foreign value or read/borrowed
        // for anything other than feeding an `unscale_uninit` cast (or `Drop` of `MaybeUninit`).
        let mut visited = BTreeSet::new();
        let mut queue: Vec<ValueId> = self.cell_reads[cell].clone();
        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &self.uses[v] {
                match site {
                    UseSite::EdgeArg(param) => queue.push(*param),
                    UseSite::Return | UseSite::OtherTerm | UseSite::SwitchZero => return false,
                    UseSite::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) => {
                            if let Some(r) = op.result {
                                queue.push(r);
                            }
                        }
                        OpKind::Cast { .. } if op.result == cast_res => {
                            // The `unscale_uninit` cast itself.
                        }
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                            ..
                        } => {
                            if let Some(r) = op.result {
                                queue.push(r);
                            }
                        }
                        OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. }
                            if !path.iter().any(|p| matches!(p, Proj::Deref)) =>
                        {
                            if let Some(r) = op.result {
                                queue.push(r);
                            }
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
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
                        | OpKind::Drop {
                            glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                            ..
                        }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => return false,
                    },
                }
            }
        }
        true
    }

    pub(super) fn trace_to_local_cell(&self, start: ValueId) -> Option<CellId> {
        let mut cur = start;
        let mut seen = BTreeSet::new();
        while seen.insert(cur) {
            let op = self.def_map[cur]?;
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) | OpKind::Cast { v, .. } => cur = *v,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    path,
                    ..
                } if !path.iter().any(|p| matches!(p, Proj::Deref)) => {
                    // Verify `cell` is locally allocated via `CellAlloc` (not a parameter cell).
                    let is_local_alloc = self.func.blocks.iter_enumerated().any(|(bid, b)| {
                        self.reached.contains(&bid)
                            && b.all_ops()
                                .any(|o| matches!(o.kind, OpKind::CellAlloc(c) if c == *cell))
                    });
                    return is_local_alloc.then_some(*cell);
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
                } if !path.iter().any(|p| matches!(p, Proj::Deref)) => cur = *v,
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
                | OpKind::VtableEq { .. } => return None,
            }
        }
        None
    }

    /// Recognizes a non-escaping local-scalar `from_le_bytes` / `to_le_bytes` `copy_nonoverlapping`
    /// site (`P[0] = 0; ar = scale_scalar({$b:P,$o:0}, W, kind); copy_nonoverlapping(src, ar, W);
    /// M = P[0];` or the reverse write `copy_nonoverlapping(ar, dst, W)`).
    pub(super) fn classify_local_scalar_byte_copy(
        &self,
        cast_val: ValueId,
        origin: ScalarOrigin,
    ) -> Option<LocalScalarByteCopy> {
        let cx = LocalScalarByteCopyCx {
            func: self.func,
            table: self.table,
            interns: self.interns,
            reached: &self.reached,
            def_map: &self.def_map,
            uses: &self.uses,
            u_consts: &self.u_consts,
            scalar_origins: &self.scalar_origins,
        };
        classify_local_scalar_byte_copy_in(&cx, cast_val, origin)
    }
}

pub(super) fn trace_to_whole_local_scalar_cell_in(
    func: &Func,
    table: &TypeTable,
    reached: &BTreeSet<RBlockId>,
    def_map: &IndexVec<ValueId, Option<&Op>>,
    start: ValueId,
    origin: ScalarOrigin,
) -> Option<CellId> {
    let mut cur = start;
    let mut seen = BTreeSet::new();
    while seen.insert(cur) {
        let op = def_map[cur]?;
        match &op.kind {
            OpKind::Copy(v) | OpKind::Move(v) | OpKind::Cast { v, .. } => cur = *v,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(cell),
                path,
                ..
            } if path.is_empty() => {
                let cell_ty = func.cells.get(*cell)?.ty;
                if scalar_view_origin(table, cell_ty) != Some(ScalarView::IntOrChar(origin)) {
                    return None;
                }
                let is_local_alloc = func.blocks.iter_enumerated().any(|(bid, b)| {
                    reached.contains(&bid)
                        && b.all_ops()
                            .any(|o| matches!(o.kind, OpKind::CellAlloc(c) if c == *cell))
                });
                return is_local_alloc.then_some(*cell);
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
            | OpKind::VtableEq { .. } => return None,
        }
    }
    None
}

pub(super) struct LocalScalarByteCopyCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    reached: &'a BTreeSet<RBlockId>,
    def_map: &'a IndexVec<ValueId, Option<&'a Op>>,
    uses: &'a IndexVec<ValueId, Vec<UseSite<'a>>>,
    u_consts: &'a IndexVec<ValueId, Option<u128>>,
    scalar_origins: &'a IndexVec<ValueId, Option<ScalarOrigin>>,
}

pub(super) fn classify_local_scalar_byte_copy_in(
    cx: &LocalScalarByteCopyCx<'_>,
    cast_val: ValueId,
    origin: ScalarOrigin,
) -> Option<LocalScalarByteCopy> {
    let LocalScalarByteCopyCx {
        func,
        table,
        reached,
        def_map,
        uses,
        ..
    } = *cx;
    let ScalarOrigin::Int {
        width: width @ (WideIntWidth::W16 | WideIntWidth::W32 | WideIntWidth::W64),
        signed,
    } = origin
    else {
        return None;
    };
    let byte_width = width.byte_size();
    let cast_op = def_map[cast_val]?;
    let OpKind::Cast { v: cast_src, .. } = cast_op.kind else {
        return None;
    };
    let cell =
        trace_to_whole_local_scalar_cell_in(func, table, reached, def_map, cast_src, origin)?;

    // Ensure `cell` itself has no escaping borrows/raw views besides byte-ptr casts that are ALL
    // verified `LocalScalarByteCopy` sites (plain `CellLoad`/`CellStore`/`Drop(None)` on the
    // scalar are allowed).
    let mut cell_views: Vec<ValueId> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            if let OpKind::BorrowView {
                root: Root::Cell(c),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                path,
                ..
            } = &op.kind
            {
                if *c == cell {
                    if !path.is_empty() {
                        return None;
                    }
                    let res = op.result?;
                    cell_views.push(res);
                }
            }
        }
    }
    let mut sibling_casts = BTreeSet::new();
    let mut view_seen = BTreeSet::new();
    while let Some(v) = cell_views.pop() {
        if !view_seen.insert(v) {
            continue;
        }
        for site in &uses[v] {
            match site {
                UseSite::Op(op) if op.result == Some(cast_val) => {
                    sibling_casts.insert(cast_val);
                }
                UseSite::Op(op) => match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        cell_views.push(op.result?);
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                        ..
                    } if op.result.is_some_and(|r| {
                        value::pointee_of(table, func.values[r].ty).is_some_and(|p| {
                            scalar_view_origin(table, p) == Some(ScalarView::IntOrChar(origin))
                        })
                    }) =>
                    {
                        cell_views.push(op.result?);
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        ..
                    } if op
                        .result
                        .is_some_and(|r| is_byte_ptr(table, func.values[r].ty)) =>
                    {
                        sibling_casts.insert(op.result?);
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
                    | OpKind::VtableEq { .. } => return None,
                },
                UseSite::EdgeArg(_)
                | UseSite::Return
                | UseSite::SwitchZero
                | UseSite::OtherTerm => {
                    return None;
                }
            }
        }
    }
    if !sibling_casts.contains(&cast_val) {
        return None;
    }

    let mut result_info = None;
    for sibling in sibling_casts {
        let info = verify_local_scalar_byte_copy_cast(cx, sibling, byte_width)?;
        if sibling == cast_val {
            result_info = Some(info);
        }
    }
    let (copy_block, kind, copy_count) = result_info?;
    Some(LocalScalarByteCopy {
        cast_val,
        cell,
        copy_block,
        kind,
        bits: width.bits(),
        signed,
        width: byte_width,
        copy_count,
    })
}

/// Follows `target_cast` across trivial copies and same-sign byte-ptr casts and verifies every
/// terminal use is a single `copy_nonoverlapping` with a non-scaled byte ptr (`count == W` for
/// `LoadFromBytes`, `1 <= count <= W` for `StoreToBytes`).
fn verify_local_scalar_byte_copy_cast(
    cx: &LocalScalarByteCopyCx<'_>,
    target_cast: ValueId,
    byte_width: u64,
) -> Option<(RBlockId, LocalScalarByteCopyKind, u64)> {
    let LocalScalarByteCopyCx {
        func,
        table,
        interns,
        reached,
        uses,
        u_consts,
        scalar_origins,
        ..
    } = *cx;
    let mut visited = BTreeSet::new();
    let mut queue = vec![target_cast];
    let mut found: Option<(RBlockId, LocalScalarByteCopyKind, u64)> = None;
    while let Some(v) = queue.pop() {
        if !visited.insert(v) {
            continue;
        }
        for site in &uses[v] {
            match site {
                UseSite::Op(op) => match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        queue.push(op.result?);
                    }
                    OpKind::Cast { from, to, .. } if same_byte_ptr_sign(table, *from, *to) => {
                        queue.push(op.result?);
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if interns.str(*name) == Some("copy_nonoverlapping") && args.len() >= 3 =>
                    {
                        let count = u64::try_from(u_consts[args[2]]?).ok()?;
                        let src = args[0];
                        let dst = args[1];
                        if src == v && dst == v {
                            return None;
                        }
                        let kind = if dst == v {
                            if count != byte_width
                                || scalar_origins[src].is_some()
                                || !is_byte_ptr(table, func.values[src].ty)
                            {
                                return None;
                            }
                            LocalScalarByteCopyKind::LoadFromBytes
                        } else if src == v {
                            if count == 0
                                || count > byte_width
                                || scalar_origins[dst].is_some()
                                || !is_byte_ptr(table, func.values[dst].ty)
                            {
                                return None;
                            }
                            LocalScalarByteCopyKind::StoreToBytes
                        } else {
                            return None;
                        };
                        if found.is_some() {
                            return None;
                        }
                        let target_ptr = std::ptr::from_ref(*op);
                        let copy_block = func.blocks.iter_enumerated().find_map(|(bid, b)| {
                            (reached.contains(&bid)
                                && b.all_ops().any(|o| std::ptr::from_ref(o) == target_ptr))
                            .then_some(bid)
                        })?;
                        found = Some((copy_block, kind, count));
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
                    | OpKind::VtableEq { .. } => return None,
                },
                UseSite::EdgeArg(_)
                | UseSite::Return
                | UseSite::SwitchZero
                | UseSite::OtherTerm => {
                    return None;
                }
            }
        }
    }
    found
}

/// Identifies all verified non-escaping local-scalar `from_le_bytes` / `to_le_bytes`
/// `copy_nonoverlapping` sites in `func`.
pub(crate) fn find_local_scalar_byte_copies(
    func: &Func,
    interns: &Interns,
) -> Vec<LocalScalarByteCopy> {
    let ty_table = &interns.types;
    let reached = reachable_blocks(func, ty_table);
    let uses = collect_value_uses(func, &reached).uses;
    let def_map = collect_def_map(func, &reached);
    let u_consts = collect_unsigned_consts(func, ty_table, &reached);

    let mut cast_hits = CastHits::default();
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            if matches!(op.kind, OpKind::Cast { .. }) {
                let _ = classify_cast(ty_table, interns, false, None, op, &mut cast_hits);
            }
        }
    }
    if cast_hits.scalar_scales.is_empty() {
        return Vec::new();
    }
    let scalar_scale_origins: Vec<(ValueId, ScalarView)> = cast_hits
        .scalar_scales
        .iter()
        .map(|&(val, _, _, view)| (val, view))
        .collect();
    let scalar_origins = propagate_scalar_origins(func, &reached, ty_table, &scalar_scale_origins);
    let cx = LocalScalarByteCopyCx {
        func,
        table: ty_table,
        interns,
        reached: &reached,
        def_map: &def_map,
        uses: &uses,
        u_consts: &u_consts,
        scalar_origins: &scalar_origins,
    };
    cast_hits
        .scalar_scales
        .into_iter()
        .filter_map(|(val, _, _, view)| {
            let orig = view.int_or_char()?;
            classify_local_scalar_byte_copy_in(&cx, val, orig)
        })
        .collect()
}

pub(super) fn is_stdlib_alloc_wrapper(item: &LinkItem, std_crate_ids: &BTreeSet<u64>) -> bool {
    let path = item.debug_path.as_str();
    if path.starts_with("__rustc::")
        || path.contains("::__rust_alloc")
        || path.contains("::__rust_realloc")
    {
        return true;
    }
    let is_std_def = item.crate_name == "core"
        || item.crate_name == "alloc"
        || item
            .jir
            .body()
            .map(|b| b.item().definition.crate_id)
            .or_else(|| {
                item.jir
                    .summary()
                    .and_then(|s| s.key.item)
                    .map(|id| id.definition.crate_id)
            })
            .is_some_and(|cid| std_crate_ids.contains(&cid));
    if !is_std_def {
        return false;
    }
    path.starts_with("core::alloc::")
        || path.starts_with("alloc::alloc::")
        || path.starts_with("std::alloc::")
        || path.starts_with("alloc::Global::")
        || path.starts_with("<alloc::Global as ")
        || path.starts_with("<alloc::alloc::Global as ")
        || path.starts_with("<std::alloc::Global as ")
        || path.starts_with("alloc::raw_vec::")
        || path.starts_with("std::raw_vec::")
        || path.starts_with("raw_vec::")
        || path.starts_with("alloc::boxed::")
        || path.starts_with("<alloc::boxed::")
        || path.starts_with("std::boxed::")
        || path.starts_with("<std::boxed::")
        || path.starts_with("boxed::")
        || path.starts_with("<boxed::")
        || path.starts_with("alloc::rc::")
        || path.starts_with("<alloc::rc::")
        || path.starts_with("std::rc::")
        || path.starts_with("<std::rc::")
        || path.starts_with("rc::")
        || path.starts_with("<rc::")
        || path.starts_with("alloc::sync::")
        || path.starts_with("<alloc::sync::")
        || path.starts_with("std::sync::")
        || path.starts_with("<std::sync::")
        || path.starts_with("sync::")
        || path.starts_with("<sync::")
        || path.starts_with("alloc::rcs::")
        || path.starts_with("<alloc::rcs::")
        || path.starts_with("rcs::")
        || path.starts_with("<rcs::")
        || path.starts_with("alloc::vec::")
        || path.starts_with("<alloc::vec::")
        || path.starts_with("std::vec::")
        || path.starts_with("<std::vec::")
        || path.starts_with("vec::")
        || path.starts_with("<vec::")
        || path.starts_with("alloc::string::")
        || path.starts_with("<alloc::string::")
        || path.starts_with("std::string::")
        || path.starts_with("<std::string::")
        || path.starts_with("string::")
        || path.starts_with("<string::")
        || path.starts_with("alloc::slice::")
        || path.starts_with("std::slice::")
        || path.starts_with("slice::")
        || path.contains(" as alloc::slice::")
        || path.contains(" as std::slice::")
        || path.contains(" as slice::")
}

pub(super) fn direct_alloc_callee_kind(
    callee: &RCallee,
    interns: &Interns,
    items: &BTreeMap<JsName, LinkItem>,
) -> Option<DirectAllocKind> {
    match callee {
        RCallee::Runtime { member, .. } => match interns.str(*member).unwrap_or("") {
            "alloc" => Some(DirectAllocKind::Alloc),
            "alloc_zeroed" => Some(DirectAllocKind::AllocZeroed),
            "realloc" => Some(DirectAllocKind::Realloc),
            _ => None,
        },
        RCallee::Foreign { symbol, .. } => {
            let sym = interns.str(*symbol).unwrap_or("");
            if sym.contains("__rust_alloc_zeroed") {
                Some(DirectAllocKind::AllocZeroed)
            } else if sym.contains("__rust_alloc") && !sym.contains("__rust_alloc_error_handler") {
                Some(DirectAllocKind::Alloc)
            } else if sym.contains("__rust_realloc") {
                Some(DirectAllocKind::Realloc)
            } else {
                None
            }
        }
        RCallee::Direct { link_name, .. } => {
            let name = interns.str(*link_name).unwrap_or("");
            if name.contains("__rust_alloc_zeroed") {
                return Some(DirectAllocKind::AllocZeroed);
            }
            if name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler") {
                return Some(DirectAllocKind::Alloc);
            }
            if name.contains("__rust_realloc") {
                return Some(DirectAllocKind::Realloc);
            }
            if let Some(target) = items.get(name) {
                let dp = target.debug_path.as_str();
                if matches!(
                    dp,
                    "alloc::alloc::alloc_zeroed" | "std::alloc::alloc_zeroed"
                ) || dp.starts_with("alloc::alloc::Global::alloc_impl")
                    || dp.starts_with("std::alloc::Global::alloc_impl")
                    || dp.starts_with("alloc::Global::alloc_impl")
                    || dp.starts_with(
                        "<alloc::alloc::Global as core::alloc::Allocator>::allocate_zeroed",
                    )
                    || dp.starts_with(
                        "<std::alloc::Global as core::alloc::Allocator>::allocate_zeroed",
                    )
                    || dp.starts_with(
                        "<std::alloc::Global as std::alloc::Allocator>::allocate_zeroed",
                    )
                    || dp.starts_with("<alloc::Global as core::alloc::Allocator>::allocate_zeroed")
                {
                    return Some(DirectAllocKind::AllocZeroed);
                }
                if matches!(dp, "alloc::alloc::alloc" | "std::alloc::alloc")
                    || dp.starts_with("<alloc::alloc::Global as core::alloc::Allocator>::allocate")
                    || dp.starts_with("<std::alloc::Global as core::alloc::Allocator>::allocate")
                    || dp.starts_with("<std::alloc::Global as std::alloc::Allocator>::allocate")
                    || dp.starts_with("<alloc::Global as core::alloc::Allocator>::allocate")
                {
                    return Some(DirectAllocKind::Alloc);
                }
                if matches!(dp, "alloc::alloc::realloc" | "std::alloc::realloc")
                    || dp.starts_with("alloc::alloc::Global::grow_impl")
                    || dp.starts_with("std::alloc::Global::grow_impl")
                    || dp.starts_with("alloc::Global::grow_impl")
                    || dp.starts_with("<alloc::alloc::Global as core::alloc::Allocator>::grow")
                    || dp.starts_with("<std::alloc::Global as core::alloc::Allocator>::grow")
                    || dp.starts_with("<std::alloc::Global as std::alloc::Allocator>::grow")
                    || dp.starts_with("<alloc::Global as core::alloc::Allocator>::grow")
                {
                    return Some(DirectAllocKind::Realloc);
                }
            }
            None
        }
        RCallee::Indirect { .. } | RCallee::Virtual { .. } | RCallee::Nop => None,
    }
}

pub(super) fn is_byte_int(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Integer {
            width: IntWidth::W8,
            ..
        })
    )
}

/// Returns [`ScalarView::IntOrChar`] for wide integer/char scalars, [`ScalarView::Float`] for
/// `f32`/`f64`, and `None` for non-scalar types.
pub(super) fn scalar_view_origin(table: &TypeTable, ty: TypeId) -> Option<ScalarView> {
    if value::is_host_boundary(table, ty) {
        return None;
    }
    let peeled = table.peeled(ty);
    match value::kind(table, peeled)? {
        TypeKind::Integer { signed, width } => {
            let width = WideIntWidth::from_bits(width.bits())?;
            Some(ScalarView::IntOrChar(ScalarOrigin::Int {
                width,
                signed: *signed,
            }))
        }
        TypeKind::Char => Some(ScalarView::IntOrChar(ScalarOrigin::Char)),
        TypeKind::Float(FloatWidth::F32 | FloatWidth::F64) => Some(ScalarView::Float),
        TypeKind::Float(FloatWidth::F16 | FloatWidth::F128)
        | TypeKind::Bool
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => None,
    }
}

pub(super) fn is_byte_ptr(table: &TypeTable, ty: TypeId) -> bool {
    value::pointee_of(table, ty).is_some_and(|p| is_byte_int(table, p))
}

pub(super) fn is_byte_slice_or_str_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let Some(p) = value::pointee_of(table, ty) else {
        return false;
    };
    let Some(kind) = value::kind(table, table.peeled(p)) else {
        return false;
    };
    match kind {
        TypeKind::Slice(e) => is_byte_int(table, *e),
        TypeKind::Str => true,
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Adt { .. }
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

pub(super) fn is_byte_ptr_or_slice_or_str(table: &TypeTable, ty: TypeId) -> bool {
    is_byte_ptr(table, ty) || is_byte_slice_or_str_ptr(table, ty)
}

pub(super) fn ptr_pointee_is_wide_or_erased(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    ty: TypeId,
) -> bool {
    let Some(p) = value::pointee_of(table, ty) else {
        return false;
    };
    let peeled = table.peeled(p);
    if pod_flat.is_some_and(|pf| pf.contains(table, peeled)) {
        return false;
    }
    let Some(kind) = value::kind(table, peeled) else {
        return value::size_of(table, peeled).is_none_or(|s| s != 1);
    };
    match kind {
        TypeKind::Slice(e) | TypeKind::Array { element: e, .. } => {
            let ep = table.peeled(*e);
            if pod_flat.is_some_and(|pf| pf.contains(table, ep)) {
                false
            } else {
                value::size_of(table, ep).is_none_or(|s| s != 1)
            }
        }
        TypeKind::Str => false,
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Tuple(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => value::size_of(table, peeled).is_none_or(|s| s != 1),
    }
}

/// Returns `Some(CastHazard)` if the cast immediately requires byte-view machinery.
pub(super) fn classify_cast(
    table: &TypeTable,
    interns: &Interns,
    in_stdlib_alloc: bool,
    pod_flat: Option<&PodFlatPlan>,
    op: &Op,
    hits: &mut CastHits,
) -> Option<CastHazard> {
    let OpKind::Cast { kind, v, from, to } = op.kind else {
        return None;
    };
    let result = op.result;
    let (Some(fp), Some(tp)) = (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        if kind == CastKind::Transmute
            && (is_byte_ptr_or_slice_or_str(table, from) || is_byte_ptr_or_slice_or_str(table, to))
            && (ptr_pointee_is_wide_or_erased(table, pod_flat, from)
                || ptr_pointee_is_wide_or_erased(table, pod_flat, to))
        {
            return Some(CastHazard {
                kind: CastHazardKind::RawByteDeref,
                reason: "transmute_wide_byte",
            });
        }
        return None;
    };

    let from_p = table.peeled(fp);
    let to_p = table.peeled(tp);
    let from_size = value::size_of(table, from_p);
    let to_size = value::size_of(table, to_p);

    if table.crosses_transparent_union(fp) && from_size == Some(1) && to_size.is_some_and(|s| s > 1)
    {
        hits.unscale_uninit_casts.push((v, result));
    }

    // Erased `()` -> 1-byte pointer (`thin(_, 1)`).
    if from_size == Some(0) && is_byte_int(table, to_p) {
        return Some(CastHazard {
            kind: CastHazardKind::ScalarByteView,
            reason: "thin_erased_to_byte",
        });
    }

    // `u8` <-> `i8` (`byte_sign`).
    if let (
        Some(TypeKind::Integer {
            signed: s1,
            width: IntWidth::W8,
        }),
        Some(TypeKind::Integer {
            signed: s2,
            width: IntWidth::W8,
        }),
    ) = (value::kind(table, from_p), value::kind(table, to_p))
    {
        if s1 != s2 {
            return Some(CastHazard {
                kind: CastHazardKind::ScalarByteView,
                reason: "byte_sign",
            });
        }
    }

    // Peel nested Slice/Array/`PodFlat` layers on the source pointee (e.g. `*const [u32; 64] ->
    // *const [u8; 256]` or `*const PodFlatStruct -> *const u8`).
    let mut eff_from = from_p;
    let mut eff_from_pod_byte: Option<bool> = None;
    loop {
        if let Some(layout) = pod_flat.and_then(|pf| pf.get(table, eff_from)) {
            eff_from_pod_byte = Some(layout.elem.signed());
            break;
        }
        let Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) =
            value::kind(table, eff_from)
        else {
            break;
        };
        eff_from = table.peeled(*e);
    }
    let eff_from_size = if eff_from_pod_byte.is_some() {
        Some(1)
    } else {
        value::size_of(table, eff_from)
    };
    let eff_from_byte_signed = eff_from_pod_byte.or_else(|| {
        if let Some(TypeKind::Integer {
            signed,
            width: IntWidth::W8,
        }) = value::kind(table, eff_from)
        {
            Some(*signed)
        } else {
            None
        }
    });

    // Wide scalar (or array of wide scalars) or homogeneous-byte aggregate -> byte-integer array
    // (`[u8; N]` / `[i8; N]` / `[MaybeUninit<u8>; N]` / `PodFlat`): needs `scale_scalar` /
    // `pod_byte_view` (`elide_scale_scalar = false`) while keeping `raw_byte_derefs = false` and
    // Tier A on. When the source is already flat bytes (`u8`/`i8`/`PodFlat`), only opposite
    // signedness requires `byte_sign`.
    if let Some((to_signed, _)) = PodFlatPlan::flat_byte_shape(table, pod_flat, to_p) {
        if let Some(from_signed) = eff_from_byte_signed {
            if from_signed != to_signed {
                return Some(CastHazard {
                    kind: CastHazardKind::ScalarByteView,
                    reason: "byte_sign",
                });
            }
            return None;
        }
        if matches!(
            crate::lower::js::pod_codec::classify_pod_byte_dag_with_pod_flat(
                table, interns, from_p, pod_flat
            ),
            Some((
                crate::lower::js::pod_codec::PodByteKind::HomogeneousBytes,
                _,
                _
            ))
        ) {
            return Some(CastHazard {
                kind: CastHazardKind::ScalarByteView,
                reason: "pod_byte_to_byte_array",
            });
        }
        if eff_from_size.is_some_and(|s| s > 1) && scalar_view_origin(table, eff_from).is_some() {
            return Some(CastHazard {
                kind: CastHazardKind::ScalarByteView,
                reason: "scale_scalar_to_byte_array",
            });
        }
        if pod_flat.is_some_and(|pf| pf.contains(table, to_p)) {
            if let Some(es) = eff_from_size.filter(|&s| s > 1) {
                if let Some(res) = result {
                    hits.non_scalar_scales.push((res, es, eff_from));
                } else {
                    return Some(CastHazard {
                        kind: CastHazardKind::RawByteDeref,
                        reason: "scale_no_result",
                    });
                }
            }
            return None;
        }
    }

    // Opposite-signedness `PodFlat` -> `u8`/`i8` scalar pointer (`byte_sign`).
    if let (
        Some(from_signed),
        Some(TypeKind::Integer {
            signed: to_signed,
            width: IntWidth::W8,
        }),
    ) = (eff_from_pod_byte, value::kind(table, to_p))
    {
        if from_signed != *to_signed {
            return Some(CastHazard {
                kind: CastHazardKind::ScalarByteView,
                reason: "byte_sign",
            });
        }
        return None;
    }

    // Equal-size indirect struct/tuple/slice/nested-ref cast with distinct JS field shapes where
    // both sides are byte-viewable POD layouts (`pod_byte_view` + `pod_unbyte_view`).
    let (pun_from, pun_to) = match (value::kind(table, from_p), value::kind(table, to_p)) {
        (Some(TypeKind::Slice(a)), Some(TypeKind::Slice(b)))
        | (
            Some(TypeKind::Reference { pointee: a, .. } | TypeKind::RawPointer { pointee: a, .. }),
            Some(TypeKind::Reference { pointee: b, .. } | TypeKind::RawPointer { pointee: b, .. }),
        ) => (table.peeled(*a), table.peeled(*b)),
        _ => (from_p, to_p),
    };
    let pun_from_size = value::size_of(table, pun_from);
    let pun_to_size = value::size_of(table, pun_to);
    if pun_from != pun_to
        && pun_from_size.is_some()
        && pun_from_size == pun_to_size
        && table.is_indirect(pun_from)
        && table.is_indirect(pun_to)
        && crate::lower::js::ptr::cast_aggregate::has_distinct_indirect_field_shape(
            table, interns, pod_flat, pun_from, pun_to,
        )
        && crate::lower::js::pod_codec::classify_pod_byte_dag_with_pod_flat(
            table, interns, pun_from, pod_flat,
        )
        .is_some()
        && crate::lower::js::pod_codec::classify_pod_byte_dag_with_pod_flat(
            table, interns, pun_to, pod_flat,
        )
        .is_some()
    {
        return Some(CastHazard {
            kind: CastHazardKind::ScalarByteView,
            reason: "pod_byte_struct_pun",
        });
    }

    // User/crate 1-byte pointer -> zero-padding POD-scalar struct (`bytemuck::from_bytes` /
    // `cast_slice::<u8, Vertex>`): needs `pod_unbyte_view` (`elide_scale_scalar = false`), while
    // keeping stdlib allocator wrappers (`RawVec`/`Box`/`Vec`) completely free of byte views.
    if !in_stdlib_alloc
        && from_size == Some(1)
        && !table.is_indirect(from_p)
        && is_byte_int(table, from_p)
        && !pod_flat.is_some_and(|pf| pf.contains(table, to_p))
        && matches!(
            crate::lower::js::pod_codec::classify_pod_byte_dag_with_pod_flat(
                table, interns, to_p, pod_flat
            ),
            Some((crate::lower::js::pod_codec::PodByteKind::PodScalars, _, _))
        )
    {
        return Some(CastHazard {
            kind: CastHazardKind::ScalarByteView,
            reason: "byte_to_pod_scalars",
        });
    }

    // User/crate byte-sequence or 1-byte pointer -> wider type (`__rt.unscale`, which may
    // materialize an `_unscale_refuse_view` Proxy on non-alloc / non-scaled byte buffers).
    // Byte slices, byte arrays, `PodFlat` structs, and `str` are never fresh `alloc()` returns;
    // 1-byte scalar pointers (`*u8` / `*i8`) are checked against clean `direct_alloc_sites` and
    // matching-width `scale` origins in `check_escape_hazards`.
    if !in_stdlib_alloc
        && to_size.is_some_and(|s| s > 1)
        && !pod_flat.is_some_and(|pf| pf.contains(table, to_p))
    {
        if (from_p != eff_from && eff_from_byte_signed.is_some())
            || matches!(value::kind(table, from_p), Some(TypeKind::Str))
        {
            return Some(CastHazard {
                kind: CastHazardKind::ByteUnscaleCast,
                reason: "byte_seq_to_wide",
            });
        }
        if from_size == Some(1)
            && !table.is_indirect(from_p)
            && is_byte_int(table, from_p)
            && !table.crosses_transparent_union(fp)
        {
            if let Some(sz) = to_size {
                hits.byte_unscale_casts.push((v, sz));
            }
        }
    }

    if to_size == Some(1) && !table.is_indirect(to_p) {
        if let Some(es) = eff_from_size.filter(|&s| s > 1) {
            if is_byte_int(table, to_p) {
                if let Some(view) = scalar_view_origin(table, eff_from) {
                    if let Some(res) = result {
                        hits.scalar_scales.push((res, es, eff_from, view));
                        return None;
                    }
                    return Some(CastHazard {
                        kind: CastHazardKind::ScalarByteView,
                        reason: "scale_scalar_no_result",
                    });
                }
            }
            if let Some(res) = result {
                hits.non_scalar_scales.push((res, es, eff_from));
            } else {
                return Some(CastHazard {
                    kind: CastHazardKind::RawByteDeref,
                    reason: "scale_no_result",
                });
            }
        }
    }

    None
}

pub(super) fn is_std_adt(table: &TypeTable, ty: TypeId, std_crate_ids: &BTreeSet<u64>) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if matches!(
        desc.candidate(),
        RepresentationCandidate::Vec
            | RepresentationCandidate::Box
            | RepresentationCandidate::String
    ) {
        return true;
    }
    matches!(&desc.kind, TypeKind::Adt { def, .. } if std_crate_ids.contains(&def.crate_id))
}

pub(super) fn wide_vec_or_rawvec_elem_size(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> Option<u64> {
    let mut cur = table.peeled(ty);
    if let Some(p) = value::pointee_of(table, cur) {
        cur = table.peeled(p);
    }
    let desc = table.get(cur)?;
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let is_vec_or_rawvec = matches!(desc.candidate(), RepresentationCandidate::Vec)
        || (is_std_adt(table, cur, std_crate_ids)
            && matches!(adt_short_name(table, interns, cur), "Vec" | "RawVec"));
    if !is_vec_or_rawvec {
        return None;
    }
    let elem = *args.first()?;
    let size = value::size_of(table, elem)?;
    (size > 1).then_some(size)
}

pub(super) fn is_byte_ptr_or_rawvec_inner(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    let cur = table.peeled(ty);
    if is_byte_ptr(table, cur) {
        return true;
    }
    let has_byte_ptr_field = |adt_ty: TypeId| -> bool {
        let Some(fields) = table.struct_fields(adt_ty) else {
            return false;
        };
        fields.iter().any(|f| {
            let fty = table.peeled(f.ty);
            if is_byte_ptr(table, fty) {
                return true;
            }
            if is_std_adt(table, fty, std_crate_ids)
                && adt_short_name(table, interns, fty) == "RawVecInner"
            {
                if let Some(inner_fields) = table.struct_fields(fty) {
                    return inner_fields
                        .iter()
                        .any(|ff| is_byte_ptr(table, table.peeled(ff.ty)));
                }
            }
            false
        })
    };
    (is_std_adt(table, ty, std_crate_ids)
        && matches!(adt_short_name(table, interns, ty), "RawVecInner" | "RawVec")
        && has_byte_ptr_field(ty))
        || (is_std_adt(table, cur, std_crate_ids)
            && matches!(
                adt_short_name(table, interns, cur),
                "RawVecInner" | "RawVec"
            )
            && has_byte_ptr_field(cur))
}

pub(super) fn root_wide_vec_elem_size(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    root: &Root,
    path: &[Proj],
    std_crate_ids: &BTreeSet<u64>,
) -> Option<u64> {
    let mut ty = func.root_ty(*root)?;
    if let Some(sz) = wide_vec_or_rawvec_elem_size(table, interns, ty, std_crate_ids) {
        return Some(sz);
    }
    for proj in path {
        match proj {
            Proj::Deref => {
                ty = value::pointee_of(table, ty)?;
            }
            Proj::Field { ty: field_ty, .. } => {
                ty = *field_ty;
            }
            Proj::Index(_)
            | Proj::ConstantIndex { .. }
            | Proj::Subslice { .. }
            | Proj::Downcast { .. } => return None,
        }
        if let Some(sz) = wide_vec_or_rawvec_elem_size(table, interns, ty, std_crate_ids) {
            return Some(sz);
        }
    }
    None
}
