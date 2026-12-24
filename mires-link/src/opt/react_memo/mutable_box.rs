//! Whole-program and intra-function mutable-`HostBox` / `react::useRef` analysis.
//!
//! A `HostBox<T>` (or `react::useRef` object) whose inner payload mutates in place via
//! `HostIntrinsic::BoxMut`, `BoxTake`, `BoxDrop`, 2-arg `BoxNew` (`box_replace`), or
//! `PropSet(useRef, ...)` keeps the exact same JS object identity (`===`) across renders even when
//! its payload changes.
//!
//! Therefore:
//! - Passing the handle itself into an event callback or `use_effect` closure remains sound to
//!   key on handle identity (or treat as render-invariant when `stable_values[h] == true`).
//! - **Reading** the payload or property of a mutable handle (`BoxRef`, `BoxVal`, `BoxAlive`,
//!   `PropGet`, `SlotGet`, or calling any helper that reads a `HostBox` / ref parameter) MUST
//!   NEVER be marked render-invariant (`stable`) or memoized keyed on the handle's JS identity.
//!
//! All facts are derived purely from general SSA, callgraph SCC, and `TypeTable` semantics.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, JsOp};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use crate::analysis::callgraph::Callgraph;
use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Dominators, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
    VerifiedFunc,
};
use crate::jir::semantic::{BinaryOp, CallSemantic, DefinitionId, TypeId};
use crate::jir::types::{AdtKind, RepresentationCandidate, TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};

use super::common::{
    build_defs_and_uses, decode_extern_desc, host_closure_arg_specs, is_direct_react_hook_call,
    is_enum_adt, is_freeze_box_payload, is_host_handle_like, resolve_closure_fn_name,
    resolve_env_closure_fn_name, single_non_zst_field, type_contains_interior_mutability,
    type_may_contain_host_handle, DefsAndUses,
};

/// How a function parameter (or closure environment) accesses a `HostBox` or host-ref handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ParamFieldAccess {
    /// Whole parameter (or an opaque/single-field-unwrapped projection of it).
    Whole,
    /// Only these specific product fields (e.g. closure upvar indices) are accessed.
    Fields(BTreeSet<u32>),
}

impl ParamFieldAccess {
    fn merge(&mut self, other: &Self) -> bool {
        match (self, other) {
            (Self::Whole, _) => false,
            (slot @ Self::Fields(_), Self::Whole) => {
                *slot = Self::Whole;
                true
            }
            (Self::Fields(dst), Self::Fields(src)) => {
                let before = dst.len();
                dst.extend(src.iter().copied());
                dst.len() != before
            }
        }
    }

    fn matches_fields(&self, fields: &BTreeSet<u32>) -> bool {
        match self {
            Self::Whole => !fields.is_empty(),
            Self::Fields(acc) => acc.iter().any(|f| fields.contains(f)),
        }
    }
}

/// Per-parameter summary of `HostBox` / host-ref accesses in a function.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ParamAccessSummary {
    pub(super) params: BTreeMap<usize, ParamFieldAccess>,
}

impl ParamAccessSummary {
    fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    fn record_origins(&mut self, origins: &BTreeMap<usize, ParamFieldAccess>) -> bool {
        let mut changed = false;
        for (&pi, acc) in origins {
            match self.params.get_mut(&pi) {
                Some(existing) => {
                    if existing.merge(acc) {
                        changed = true;
                    }
                }
                None => {
                    self.params.insert(pi, acc.clone());
                    changed = true;
                }
            }
        }
        changed
    }
}

/// Distinguishes `HostBox` payload reads (`BoxRef`/`BoxVal`/`BoxAlive`) from general host
/// property/slot reads (`PropGet`/`SlotGet`) on function parameters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct HostReadParamSummary {
    pub(super) box_reads: ParamAccessSummary,
    pub(super) prop_reads: ParamAccessSummary,
}

impl HostReadParamSummary {
    fn is_empty(&self) -> bool {
        self.box_reads.is_empty() && self.prop_reads.is_empty()
    }
}

/// Summary of whether a function returns a mutable `HostBox` / `react::useRef`-derived handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum MutableBoxReturnSummary {
    /// Entire return value (or an unprojected/single-field return) may be a mutable box/ref.
    Whole,
    /// Product return where these field indices may be mutable box/ref handles.
    Fields(BTreeSet<u32>),
}

impl MutableBoxReturnSummary {
    fn merge(&mut self, other: &Self) {
        match (self, other) {
            (Self::Whole, _) => {}
            (slot @ Self::Fields(_), Self::Whole) => *slot = Self::Whole,
            (Self::Fields(dst), Self::Fields(src)) => dst.extend(src.iter().copied()),
        }
    }
}

/// Whole-program mutable-`HostBox` / `useRef` facts computed once over `live` functions.
#[derive(Default)]
pub(super) struct MutableBoxProgramFacts {
    pub(super) forwards_param_to_return: BTreeMap<JsName, BTreeSet<usize>>,
    pub(super) mutates_host_box_params: BTreeMap<JsName, ParamAccessSummary>,
    pub(super) reads_host_box_params: BTreeMap<JsName, HostReadParamSummary>,
    pub(super) returns_mutable_host_box: BTreeMap<JsName, MutableBoxReturnSummary>,
    pub(super) mutable_box_adt_defs: BTreeSet<DefinitionId>,
    /// Nominal typed host-handle ADTs passed directly to `Box*` intrinsics (`HostBox<T>`).
    /// Distinguished from dedicated mutable wrapper ADTs (`Ref<T>`, `NodeRef<T>`) so `State<T>` /
    /// `Memo<T>` local `HostBox<T>` conversions are not falsely tainted when `HostBox<T>` is
    /// mutated elsewhere.
    pub(super) host_box_adt_defs: BTreeSet<DefinitionId>,
    /// `BoxRef` closure bodies whose payload parameter `&T` is not deeply `Freeze`.
    pub(super) non_freeze_boxref_closures: BTreeSet<JsName>,
    /// Functions that transitively execute a `BoxAlive` read or a `BoxRef`/`BoxVal` read on a
    /// non-`Freeze` payload type (e.g. `Cell`, `RefCell`, `Mutex`, `Atomic*`, `HostBox`).
    pub(super) reads_non_freeze_box: BTreeSet<JsName>,
    /// Functions that transitively read a dedicated mutable ref wrapper (`Ref<T>`, `NodeRef`), a
    /// `useRef` / mutated handle, or an untracked `HostBox` (e.g. loaded through slice/iterator/
    /// map/TLS indirection where `reads_host_box_params` cannot map the read back to a parameter).
    pub(super) reads_mutable_box_anywhere: BTreeSet<JsName>,
}

/// Intra-function may-analysis of values (and product fields) that may hold a mutable `HostBox`
/// or `react::useRef` handle.
pub(super) struct MutableBoxAnalysis {
    pub(super) vals: IndexVec<ValueId, bool>,
    pub(super) fields: BTreeMap<ValueId, BTreeSet<u32>>,
}

/// Read-only context for checking whether an op reads a mutable `HostBox` / ref handle.
#[derive(Clone, Copy)]
pub(super) struct BoxReadCheckCtx<'a> {
    pub(super) func: &'a Func,
    pub(super) interns: &'a Interns,
    pub(super) items: &'a ItemIndex,
    pub(super) mb_facts: &'a MutableBoxProgramFacts,
    pub(super) du: &'a DefsAndUses,
    pub(super) stable_values: Option<&'a IndexVec<ValueId, bool>>,
}

/// Returns `true` iff `op` is a direct `module = "react"` `useRef` extern call.
pub(super) fn is_direct_use_ref_call(op: &Op, interns: &Interns) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
        return false;
    };
    matches!(
        desc.op,
        JsOp::Call {
            root: BindingRoot::Module(spec),
            ..
        } if spec.as_str() == "react" && desc.name == "useRef"
    )
}

/// Computes all whole-program mutable-`HostBox` / `useRef` facts bottom-up on `graph.sccs`.
pub(super) fn analyze_mutable_boxes_program(
    graph: &Callgraph,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> MutableBoxProgramFacts {
    let forwards_param_to_return = compute_forwards_param_to_return(graph, funcs, interns_map);
    let (mutates_host_box_params, reads_host_box_params, origin_tables) =
        compute_param_box_accesses(graph, funcs, interns_map, items, &forwards_param_to_return);
    let returns_mutable_host_box = compute_returns_mutable_host_box(
        graph,
        funcs,
        interns_map,
        items,
        &forwards_param_to_return,
        &mutates_host_box_params,
    );
    let (mutable_box_adt_defs, host_box_adt_defs) = collect_mutable_box_adt_defs(
        funcs,
        interns_map,
        live,
        &returns_mutable_host_box,
        &mutates_host_box_params,
    );
    let (non_freeze_boxref_closures, reads_non_freeze_box) =
        compute_non_freeze_box_reads(graph, funcs, interns_map, live, items);
    let mut facts = MutableBoxProgramFacts {
        forwards_param_to_return,
        mutates_host_box_params,
        reads_host_box_params,
        returns_mutable_host_box,
        mutable_box_adt_defs,
        host_box_adt_defs,
        non_freeze_boxref_closures,
        reads_non_freeze_box,
        reads_mutable_box_anywhere: BTreeSet::new(),
    };
    facts.reads_mutable_box_anywhere = compute_reads_mutable_box_anywhere(
        graph,
        funcs,
        interns_map,
        items,
        &origin_tables,
        &facts,
    );
    facts
}

fn is_handle_passthrough_intrinsic(intr: HostIntrinsic) -> bool {
    matches!(
        intr,
        HostIntrinsic::Erase
            | HostIntrinsic::Read
            | HostIntrinsic::RawToJs
            | HostIntrinsic::RawFromJs
            | HostIntrinsic::OpaqueToJs
            | HostIntrinsic::OpaqueFromJs
    )
}

fn is_copy_like_rust_intrinsic(interns: &Interns, name: crate::jir::interns::StrId) -> bool {
    matches!(
        interns.str(name),
        Some("read_via_copy" | "transmute" | "transmute_unchecked")
    )
}

fn collect_ptr_to_cell(func: &Func, doms: &Dominators) -> BTreeMap<ValueId, CellId> {
    let mut ptr_to_cell: BTreeMap<ValueId, CellId> = BTreeMap::new();
    for _ in 0..4 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if ptr_to_cell.contains_key(&res) {
                    continue;
                }
                let cell = match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => Some(*c),
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::BorrowView {
                        root: Root::Value(s),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        ..
                    } => ptr_to_cell.get(s).copied(),
                    _ => None,
                };
                if let Some(c) = cell {
                    ptr_to_cell.insert(res, c);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    ptr_to_cell
}

fn collect_reachable_incoming(func: &Func, doms: &Dominators) -> IndexVec<ValueId, Vec<ValueId>> {
    let mut incoming: IndexVec<ValueId, Vec<ValueId>> =
        IndexVec::from_elem(Vec::new(), func.values.len());
    for (bi, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        block.term.for_each_target(|t| {
            let target_params = &func.blocks[t.block].params;
            for (&arg, &param) in t.args.iter().zip(target_params.iter()) {
                incoming[param].push(arg);
            }
        });
    }
    incoming
}

fn first_multi_field_proj(types: &TypeTable, mut cur_ty: TypeId, path: &[Proj]) -> Option<u32> {
    for proj in path {
        match proj {
            Proj::Deref => {
                cur_ty = match types.get(types.peeled(cur_ty)).map(|d| &d.kind) {
                    Some(
                        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                    ) => *pointee,
                    _ => types.pointee(cur_ty)?,
                };
            }
            Proj::Field { field, .. } => {
                if let Some((sf, fty)) = single_non_zst_field(types, cur_ty) {
                    if sf == *field {
                        cur_ty = fty;
                        continue;
                    }
                }
                return Some(*field);
            }
            _ => return None,
        }
    }
    None
}

fn merge_param_set(dst: &mut BTreeSet<usize>, src: &BTreeSet<usize>) -> bool {
    let before = dst.len();
    dst.extend(src.iter().copied());
    dst.len() != before
}

/// Bottom-up SCC computation of which entry parameters can flow directly to the return value
/// through pure data movement, projections, `Option::take`/`expect`, or handle clone/conversion
/// wrappers (never across `BoxRef`, `BoxVal`, `BoxNew`, or extern JS calls).
fn compute_forwards_param_to_return(
    graph: &Callgraph,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
) -> BTreeMap<JsName, BTreeSet<usize>> {
    let mut forwards: BTreeMap<JsName, BTreeSet<usize>> = BTreeMap::new();
    for _ in 0..8 {
        let mut progress = false;
        for scc in &graph.sccs {
            for name in scc {
                let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name))
                else {
                    continue;
                };
                if !type_may_contain_host_handle(&interns.types, func.sig.result, 6) {
                    continue;
                }
                let next = analyze_fn_param_forwarding(func, interns, &forwards);
                if !next.is_empty() && forwards.get(name) != Some(&next) {
                    forwards.insert(name.clone(), next);
                    progress = true;
                }
            }
        }
        if !progress {
            break;
        }
    }
    forwards
}

fn analyze_fn_param_forwarding(
    func: &Func,
    interns: &Interns,
    known: &BTreeMap<JsName, BTreeSet<usize>>,
) -> BTreeSet<usize> {
    let types = &interns.types;
    let doms = Dominators::of(func);
    let ptr_to_cell = collect_ptr_to_cell(func, &doms);
    let incoming = collect_reachable_incoming(func, &doms);

    let mut val_orig: IndexVec<ValueId, BTreeSet<usize>> =
        IndexVec::from_elem(BTreeSet::new(), func.values.len());
    let mut cell_orig: IndexVec<CellId, BTreeSet<usize>> =
        IndexVec::from_elem(BTreeSet::new(), func.cells.len());

    for (pi, &p) in func.params().iter().enumerate() {
        if type_may_contain_host_handle(types, func.values[p].ty, 6) {
            val_orig[p].insert(pi);
        }
    }

    for _ in 0..16 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    for &arg in &incoming[p] {
                        let src = val_orig[arg].clone();
                        if merge_param_set(&mut val_orig[p], &src) {
                            changed = true;
                        }
                    }
                }
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        let src = val_orig[*v].clone();
                        if merge_param_set(&mut cell_orig[*cell], &src) {
                            changed = true;
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if let Some(&c) = ptr_to_cell.get(ptr) {
                            let src = val_orig[*v].clone();
                            if merge_param_set(&mut cell_orig[c], &src) {
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
                let Some(res) = op.result else { continue };
                let src = match &op.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::Deref(s)
                    | OpKind::Field { base: s, .. }
                    | OpKind::BorrowView {
                        root: Root::Value(s),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        ..
                    } => val_orig[*s].clone(),
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => cell_orig[*c].clone(),
                    OpKind::Aggregate { fields, .. } => {
                        if let Some((fi, _)) = single_non_zst_field(types, func.values[res].ty) {
                            fields
                                .get(fi as usize)
                                .map(|&fv| val_orig[fv].clone())
                                .unwrap_or_default()
                        } else {
                            let mut u = BTreeSet::new();
                            for &fv in fields {
                                if !types.is_zst(func.values[fv].ty) {
                                    u.extend(val_orig[fv].iter().copied());
                                }
                            }
                            u
                        }
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if is_copy_like_rust_intrinsic(interns, *name) =>
                    {
                        args.first()
                            .map(|&a| val_orig[a].clone())
                            .unwrap_or_default()
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if let Some(intr) = call_host_intrinsic(op, interns) {
                            if is_handle_passthrough_intrinsic(intr) && args.len() == 1 {
                                val_orig[args[0]].clone()
                            } else {
                                BTreeSet::new()
                            }
                        } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                            (semantic, callee)
                        {
                            interns
                                .str(*link_name)
                                .and_then(|s| known.get(s))
                                .map(|pset| {
                                    let mut u = BTreeSet::new();
                                    for &pi in pset {
                                        if let Some(&a) = args.get(pi) {
                                            u.extend(val_orig[a].iter().copied());
                                        }
                                    }
                                    u
                                })
                                .unwrap_or_default()
                        } else {
                            BTreeSet::new()
                        }
                    }
                    _ => BTreeSet::new(),
                };
                if !src.is_empty() && merge_param_set(&mut val_orig[res], &src) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = BTreeSet::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        if let RTerm::Return(Some(rv)) = block.term {
            out.extend(val_orig[rv].iter().copied());
        }
    }
    out
}

type ParamOrigins = BTreeMap<usize, ParamFieldAccess>;

fn merge_param_origins(dst: &mut ParamOrigins, src: &ParamOrigins) -> bool {
    let mut changed = false;
    for (&pi, acc) in src {
        match dst.get_mut(&pi) {
            Some(existing) => {
                if existing.merge(acc) {
                    changed = true;
                }
            }
            None => {
                dst.insert(pi, acc.clone());
                changed = true;
            }
        }
    }
    changed
}

fn refine_origins_field(src: &ParamOrigins, field: u32) -> ParamOrigins {
    let mut out = ParamOrigins::new();
    for (&pi, acc) in src {
        let next = match acc {
            ParamFieldAccess::Whole => ParamFieldAccess::Fields(BTreeSet::from([field])),
            ParamFieldAccess::Fields(fs) => ParamFieldAccess::Fields(fs.clone()),
        };
        out.insert(pi, next);
    }
    out
}

struct FnParamOriginTable {
    doms: Dominators,
    du: DefsAndUses,
    val_origins: IndexVec<ValueId, ParamOrigins>,
}

fn compute_fn_param_origins(
    func: &Func,
    interns: &Interns,
    forwards: &BTreeMap<JsName, BTreeSet<usize>>,
) -> FnParamOriginTable {
    let doms = Dominators::of(func);
    let du = build_defs_and_uses(func);
    let ptr_to_cell = collect_ptr_to_cell(func, &doms);
    let incoming = collect_reachable_incoming(func, &doms);

    let mut val_origins: IndexVec<ValueId, ParamOrigins> =
        IndexVec::from_elem(ParamOrigins::new(), func.values.len());
    let mut cell_origins: IndexVec<CellId, ParamOrigins> =
        IndexVec::from_elem(ParamOrigins::new(), func.cells.len());

    for (pi, &p) in func.params().iter().enumerate() {
        val_origins[p].insert(pi, ParamFieldAccess::Whole);
    }

    for _ in 0..16 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    for &arg in &incoming[p] {
                        let src = val_origins[arg].clone();
                        if merge_param_origins(&mut val_origins[p], &src) {
                            changed = true;
                        }
                    }
                }
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        let src = val_origins[*v].clone();
                        if merge_param_origins(&mut cell_origins[*cell], &src) {
                            changed = true;
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if let Some(&c) = ptr_to_cell.get(ptr) {
                            let src = val_origins[*v].clone();
                            if merge_param_origins(&mut cell_origins[c], &src) {
                                changed = true;
                            }
                        }
                    }
                    OpKind::SetField { base, v, .. } => {
                        let src = val_origins[*v].clone();
                        if merge_param_origins(&mut val_origins[*base], &src) {
                            changed = true;
                        }
                    }
                    _ => {}
                }
                let Some(res) = op.result else { continue };
                let src = eval_op_param_origins(
                    op,
                    res,
                    func,
                    interns,
                    forwards,
                    &val_origins,
                    &cell_origins,
                );
                if !src.is_empty() && merge_param_origins(&mut val_origins[res], &src) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    FnParamOriginTable {
        doms,
        du,
        val_origins,
    }
}

fn eval_op_param_origins(
    op: &Op,
    res: ValueId,
    func: &Func,
    interns: &Interns,
    forwards: &BTreeMap<JsName, BTreeSet<usize>>,
    val_origins: &IndexVec<ValueId, ParamOrigins>,
    cell_origins: &IndexVec<CellId, ParamOrigins>,
) -> ParamOrigins {
    let types = &interns.types;
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } | OpKind::Deref(s) => {
            val_origins[*s].clone()
        }
        OpKind::BorrowView {
            root: Root::Value(s),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(s),
            path,
            ..
        } => match first_multi_field_proj(types, func.values[*s].ty, path) {
            Some(fi) => refine_origins_field(&val_origins[*s], fi),
            None => val_origins[*s].clone(),
        },
        OpKind::BorrowView {
            root: Root::Cell(c),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(c),
            path,
            ..
        } => match first_multi_field_proj(types, func.cells[*c].ty, path) {
            Some(fi) => refine_origins_field(&cell_origins[*c], fi),
            None => cell_origins[*c].clone(),
        },
        OpKind::CellLoad(c) => cell_origins[*c].clone(),
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            if variant.is_none()
                && single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                    != Some(*field)
            {
                refine_origins_field(&val_origins[*base], *field)
            } else {
                val_origins[*base].clone()
            }
        }
        OpKind::Aggregate { fields, .. } => {
            if let Some((fi, _)) = single_non_zst_field(types, func.values[res].ty) {
                fields
                    .get(fi as usize)
                    .map(|&fv| val_origins[fv].clone())
                    .unwrap_or_default()
            } else {
                let mut u = ParamOrigins::new();
                for &fv in fields {
                    if !types.is_zst(func.values[fv].ty) {
                        merge_param_origins(&mut u, &val_origins[fv]);
                    }
                }
                u
            }
        }
        OpKind::Intrinsic { name, args, .. } if is_copy_like_rust_intrinsic(interns, *name) => args
            .first()
            .map(|&a| val_origins[a].clone())
            .unwrap_or_default(),
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if let Some(intr) = call_host_intrinsic(op, interns) {
                if (is_handle_passthrough_intrinsic(intr) && args.len() == 1)
                    || (matches!(intr, HostIntrinsic::PropGet | HostIntrinsic::SlotGet)
                        && args.len() == 2)
                {
                    return val_origins[args[0]].clone();
                }
                return ParamOrigins::new();
            }
            if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) = (semantic, callee)
            {
                if let Some(pset) = interns.str(*link_name).and_then(|s| forwards.get(s)) {
                    let mut u = ParamOrigins::new();
                    for &pi in pset {
                        if let Some(&a) = args.get(pi) {
                            merge_param_origins(&mut u, &val_origins[a]);
                        }
                    }
                    return u;
                }
            }
            ParamOrigins::new()
        }
        _ => ParamOrigins::new(),
    }
}

fn peel_to_local_aggregate<'a>(
    func: &'a Func,
    du: &DefsAndUses,
    mut v: ValueId,
) -> Option<&'a [ValueId]> {
    for _ in 0..4 {
        let (bi, oi) = du.defs[v]?;
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::BorrowView {
                root: Root::Value(s),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(s),
                path,
                ..
            } if path.is_empty() => v = *s,
            OpKind::Aggregate { fields, .. } => return Some(fields.as_slice()),
            _ => return None,
        }
    }
    None
}

fn record_arg_param_access(
    arg: ValueId,
    acc: &ParamFieldAccess,
    func: &Func,
    origins: &FnParamOriginTable,
    out: &mut ParamAccessSummary,
) {
    if let ParamFieldAccess::Fields(fs) = acc {
        if let Some(agg_fields) = peel_to_local_aggregate(func, &origins.du, arg) {
            for &fi in fs {
                if let Some(&fv) = agg_fields.get(fi as usize) {
                    out.record_origins(&origins.val_origins[fv]);
                }
            }
            return;
        }
    }
    out.record_origins(&origins.val_origins[arg]);
}

fn compute_param_box_accesses(
    graph: &Callgraph,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    items: &ItemIndex,
    forwards: &BTreeMap<JsName, BTreeSet<usize>>,
) -> (
    BTreeMap<JsName, ParamAccessSummary>,
    BTreeMap<JsName, HostReadParamSummary>,
    BTreeMap<JsName, FnParamOriginTable>,
) {
    let mut origin_tables: BTreeMap<JsName, FnParamOriginTable> = BTreeMap::new();
    for scc in &graph.sccs {
        for name in scc {
            if let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) {
                origin_tables.insert(
                    name.clone(),
                    compute_fn_param_origins(func, interns, forwards),
                );
            }
        }
    }

    let mut mutates: BTreeMap<JsName, ParamAccessSummary> = BTreeMap::new();
    let mut reads: BTreeMap<JsName, HostReadParamSummary> = BTreeMap::new();

    for _ in 0..8 {
        let mut progress = false;
        for scc in &graph.sccs {
            for name in scc {
                let (Some(Ok(func)), Some(&interns), Some(orig)) = (
                    funcs.get(name),
                    interns_map.get(name),
                    origin_tables.get(name),
                ) else {
                    continue;
                };
                let (fn_mut, fn_read) =
                    scan_fn_box_accesses(func, interns, items, orig, &mutates, &reads);
                if !fn_mut.is_empty() && mutates.get(name) != Some(&fn_mut) {
                    mutates.insert(name.clone(), fn_mut);
                    progress = true;
                }
                if !fn_read.is_empty() && reads.get(name) != Some(&fn_read) {
                    reads.insert(name.clone(), fn_read);
                    progress = true;
                }
            }
        }
        if !progress {
            break;
        }
    }

    (mutates, reads, origin_tables)
}

fn scan_fn_box_accesses(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    orig: &FnParamOriginTable,
    mutates: &BTreeMap<JsName, ParamAccessSummary>,
    reads: &BTreeMap<JsName, HostReadParamSummary>,
) -> (ParamAccessSummary, HostReadParamSummary) {
    let types = &interns.types;
    let mut fn_mut = ParamAccessSummary::default();
    let mut fn_read = HostReadParamSummary::default();

    for (bi, block) in func.blocks.iter_enumerated() {
        if !orig.doms.is_reachable(bi) {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Aggregate { fields, .. } => {
                    if let Some(res) = op.result {
                        if let Some(cfn) =
                            resolve_env_closure_fn_name(func.values[res].ty, interns, items)
                        {
                            if let Some(acc) = mutates.get(&cfn).and_then(|ms| ms.params.get(&0)) {
                                match acc {
                                    ParamFieldAccess::Whole => {
                                        for &fv in fields {
                                            if type_may_contain_host_handle(
                                                types,
                                                func.values[fv].ty,
                                                6,
                                            ) {
                                                fn_mut.record_origins(&orig.val_origins[fv]);
                                            }
                                        }
                                    }
                                    ParamFieldAccess::Fields(fs) => {
                                        for &fi in fs {
                                            if let Some(&fv) = fields.get(fi as usize) {
                                                fn_mut.record_origins(&orig.val_origins[fv]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    scan_call_box_accesses(
                        op,
                        callee,
                        args,
                        semantic,
                        func,
                        interns,
                        items,
                        orig,
                        mutates,
                        reads,
                        &mut fn_mut,
                        &mut fn_read,
                    );
                }
                _ => {}
            }
        }
    }

    (fn_mut, fn_read)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper recording call-site param box mutation and read summaries"
)]
fn scan_call_box_accesses(
    op: &Op,
    callee: &RCallee,
    args: &[ValueId],
    semantic: &CallSemantic,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    orig: &FnParamOriginTable,
    mutates: &BTreeMap<JsName, ParamAccessSummary>,
    reads: &BTreeMap<JsName, HostReadParamSummary>,
    fn_mut: &mut ParamAccessSummary,
    fn_read: &mut HostReadParamSummary,
) {
    if let Some(intr) = call_host_intrinsic(op, interns) {
        match intr {
            HostIntrinsic::BoxMut | HostIntrinsic::BoxTake | HostIntrinsic::BoxDrop => {
                if let Some(&a0) = args.first() {
                    fn_mut.record_origins(&orig.val_origins[a0]);
                }
                if intr == HostIntrinsic::BoxMut {
                    if let Some(&clos) = args.get(1) {
                        if let Some(cfn) =
                            resolve_closure_fn_name(func.values[clos].ty, interns, items)
                        {
                            if let Some(acc) = mutates.get(&cfn).and_then(|ms| ms.params.get(&0)) {
                                record_arg_param_access(clos, acc, func, orig, fn_mut);
                            }
                        }
                    }
                }
            }
            HostIntrinsic::BoxNew if args.len() >= 2 => {
                fn_mut.record_origins(&orig.val_origins[args[1]]);
            }
            HostIntrinsic::BoxRef if args.len() >= 2 => {
                fn_read.box_reads.record_origins(&orig.val_origins[args[0]]);
                let clos = args[1];
                if let Some(cfn) = resolve_closure_fn_name(func.values[clos].ty, interns, items) {
                    if let Some(acc) = mutates.get(&cfn).and_then(|ms| ms.params.get(&0)) {
                        record_arg_param_access(clos, acc, func, orig, fn_mut);
                    }
                    if let Some(rs) = reads.get(&cfn) {
                        if let Some(acc) = rs.box_reads.params.get(&0) {
                            record_arg_param_access(clos, acc, func, orig, &mut fn_read.box_reads);
                        }
                        if let Some(acc) = rs.prop_reads.params.get(&0) {
                            record_arg_param_access(clos, acc, func, orig, &mut fn_read.prop_reads);
                        }
                    }
                }
            }
            HostIntrinsic::BoxVal | HostIntrinsic::BoxAlive => {
                if let Some(&a0) = args.first() {
                    fn_read.box_reads.record_origins(&orig.val_origins[a0]);
                }
            }
            HostIntrinsic::PropGet | HostIntrinsic::SlotGet => {
                if let Some(&a0) = args.first() {
                    fn_read.prop_reads.record_origins(&orig.val_origins[a0]);
                }
            }
            HostIntrinsic::Try => {
                if let Some(&clos) = args.first() {
                    if let Some(cfn) = resolve_closure_fn_name(func.values[clos].ty, interns, items)
                    {
                        if let Some(acc) = mutates.get(&cfn).and_then(|ms| ms.params.get(&0)) {
                            record_arg_param_access(clos, acc, func, orig, fn_mut);
                        }
                        if let Some(rs) = reads.get(&cfn) {
                            if let Some(acc) = rs.box_reads.params.get(&0) {
                                record_arg_param_access(
                                    clos,
                                    acc,
                                    func,
                                    orig,
                                    &mut fn_read.box_reads,
                                );
                            }
                            if let Some(acc) = rs.prop_reads.params.get(&0) {
                                record_arg_param_access(
                                    clos,
                                    acc,
                                    func,
                                    orig,
                                    &mut fn_read.prop_reads,
                                );
                            }
                        }
                    }
                }
            }
            _ => {
                for spec in host_closure_arg_specs(intr, args.len()) {
                    if let Some(&clos) = args.get(spec.arg_idx) {
                        if let Some(cfn) =
                            resolve_closure_fn_name(func.values[clos].ty, interns, items)
                        {
                            if let Some(acc) = mutates.get(&cfn).and_then(|ms| ms.params.get(&0)) {
                                record_arg_param_access(clos, acc, func, orig, fn_mut);
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) = (semantic, callee) {
        let Some(cname) = interns.str(*link_name) else {
            return;
        };
        if let Some(ms) = mutates.get(cname) {
            for (&pi, acc) in &ms.params {
                if let Some(&a) = args.get(pi) {
                    record_arg_param_access(a, acc, func, orig, fn_mut);
                }
            }
        }
        if let Some(rs) = reads.get(cname) {
            for (&pi, acc) in &rs.box_reads.params {
                if let Some(&a) = args.get(pi) {
                    record_arg_param_access(a, acc, func, orig, &mut fn_read.box_reads);
                }
            }
            for (&pi, acc) in &rs.prop_reads.params {
                if let Some(&a) = args.get(pi) {
                    record_arg_param_access(a, acc, func, orig, &mut fn_read.prop_reads);
                }
            }
        }
    }
}

fn compute_returns_mutable_host_box(
    graph: &Callgraph,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    items: &ItemIndex,
    forwards_param_to_return: &BTreeMap<JsName, BTreeSet<usize>>,
    mutates_host_box_params: &BTreeMap<JsName, ParamAccessSummary>,
) -> BTreeMap<JsName, MutableBoxReturnSummary> {
    let mut returns_mutable: BTreeMap<JsName, MutableBoxReturnSummary> = BTreeMap::new();
    for _ in 0..8 {
        let mut progress = false;
        let tmp_facts = MutableBoxProgramFacts {
            forwards_param_to_return: forwards_param_to_return.clone(),
            mutates_host_box_params: mutates_host_box_params.clone(),
            returns_mutable_host_box: returns_mutable.clone(),
            ..MutableBoxProgramFacts::default()
        };
        for scc in &graph.sccs {
            for name in scc {
                let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name))
                else {
                    continue;
                };
                if !type_may_contain_host_handle(&interns.types, func.sig.result, 6) {
                    continue;
                }
                let mb = MutableBoxAnalysis::compute(func, interns, items, &tmp_facts, false);
                let doms = Dominators::of(func);
                let mut summary: Option<MutableBoxReturnSummary> = None;
                for (bi, block) in func.blocks.iter_enumerated() {
                    if !doms.is_reachable(bi) {
                        continue;
                    }
                    if let RTerm::Return(Some(rv)) = block.term {
                        let next = if mb.vals[rv] {
                            Some(MutableBoxReturnSummary::Whole)
                        } else {
                            mb.fields
                                .get(&rv)
                                .filter(|fs| !fs.is_empty())
                                .map(|fs| MutableBoxReturnSummary::Fields(fs.clone()))
                        };
                        if let Some(n) = next {
                            match &mut summary {
                                Some(prev) => prev.merge(&n),
                                None => summary = Some(n),
                            }
                        }
                    }
                }
                if let Some(s) = summary {
                    if returns_mutable.get(name) != Some(&s) {
                        returns_mutable.insert(name.clone(), s);
                        progress = true;
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }
    returns_mutable
}

fn peel_ref_adt_def(types: &TypeTable, mut ty: TypeId) -> Option<DefinitionId> {
    for _ in 0..4 {
        let desc = types.get(ty)?;
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            _ => break,
        }
    }
    if !is_host_handle_like(types, ty) {
        return None;
    }
    let TypeKind::Adt { def, .. } = &types.get(ty)?.kind else {
        return None;
    };
    Some(*def)
}

/// Returns the nominal `DefinitionId` of a typed host-handle wrapper ADT (`Ref<T>`, `NodeRef<T>`,
/// `HostBox<T>`, etc.), excluding bare `HostHandle(u32)` and untyped `JsValue`.
fn typed_host_handle_adt_def(
    types: &TypeTable,
    mut ty: TypeId,
    untyped_js_defs: &BTreeSet<DefinitionId>,
) -> Option<DefinitionId> {
    for _ in 0..4 {
        let desc = types.get(ty)?;
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            _ => break,
        }
    }
    if !is_host_handle_like(types, ty) {
        return None;
    }
    let TypeKind::Adt { def, .. } = &types.get(ty)?.kind else {
        return None;
    };
    if untyped_js_defs.contains(def) {
        return None;
    }
    let (_, inner_ty) = single_non_zst_field(types, ty)?;
    if !is_host_handle_like(types, inner_ty) {
        return None;
    }
    Some(*def)
}

fn product_field_ty(types: &TypeTable, ty: TypeId, field_idx: u32) -> Option<TypeId> {
    let peeled = types.peeled(ty);
    match &types.get(peeled)?.kind {
        TypeKind::Tuple(elems) => elems.get(field_idx as usize).copied(),
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields
            .get(crate::jir::types::FieldIdx(field_idx))
            .map(|f| f.ty),
        _ => None,
    }
}

fn collect_mutable_box_adt_defs(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    live: &BTreeSet<JsName>,
    returns_mutable: &BTreeMap<JsName, MutableBoxReturnSummary>,
    mutates_params: &BTreeMap<JsName, ParamAccessSummary>,
) -> (BTreeSet<DefinitionId>, BTreeSet<DefinitionId>) {
    // 1. Identify untyped JS carrier ADTs (`JsValue`) produced directly by untyped host ops.
    let mut untyped_js_defs: BTreeSet<DefinitionId> = BTreeSet::new();
    for name in live {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        let types = &interns.types;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                let is_untyped_js = match call_host_intrinsic(op, interns) {
                    Some(
                        HostIntrinsic::Undefined
                        | HostIntrinsic::Null
                        | HostIntrinsic::Erase
                        | HostIntrinsic::ObjLit
                        | HostIntrinsic::ArrLit
                        | HostIntrinsic::PropGet
                        | HostIntrinsic::SlotGet
                        | HostIntrinsic::RawToJs
                        | HostIntrinsic::OpaqueToJs,
                    ) => true,
                    None => {
                        is_memo_cache_alloc(op, interns).is_some()
                            || is_direct_react_hook_call(op, interns)
                    }
                    _ => false,
                };
                if is_untyped_js {
                    if let Some(def) = peel_ref_adt_def(types, func.values[res].ty) {
                        untyped_js_defs.insert(def);
                    }
                }
            }
        }
    }

    let mut mutable_defs: BTreeSet<DefinitionId> = BTreeSet::new();
    let mut host_box_defs: BTreeSet<DefinitionId> = BTreeSet::new();

    // 2. Nominal ADT wrappers returned by `returns_mutable_host_box` (e.g. `Ref<T>`, `NodeRef<T>`).
    for (name, summary) in returns_mutable {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        let types = &interns.types;
        match summary {
            MutableBoxReturnSummary::Whole => {
                if let Some(def) =
                    typed_host_handle_adt_def(types, func.sig.result, &untyped_js_defs)
                {
                    mutable_defs.insert(def);
                }
            }
            MutableBoxReturnSummary::Fields(fs) => {
                for &fi in fs {
                    if let Some(fty) = product_field_ty(types, func.sig.result, fi) {
                        if let Some(def) = typed_host_handle_adt_def(types, fty, &untyped_js_defs) {
                            mutable_defs.insert(def);
                        }
                    }
                }
            }
        }
    }

    // 3. Nominal ADT wrappers used directly with `Box*` intrinsics (`HostBox<T>`) and those
    //    mutated via `BoxMut` / `BoxTake` / `BoxDrop` / 2-arg `BoxNew` or `mutates_host_box_params`.
    for name in live {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        let types = &interns.types;
        for block in &func.blocks {
            for op in block.all_ops() {
                let OpKind::Call { args, .. } = &op.kind else {
                    continue;
                };
                let Some(intr) = call_host_intrinsic(op, interns) else {
                    continue;
                };
                let box_carrier_val = match intr {
                    HostIntrinsic::BoxRef
                    | HostIntrinsic::BoxVal
                    | HostIntrinsic::BoxAlive
                    | HostIntrinsic::BoxMut
                    | HostIntrinsic::BoxTake
                    | HostIntrinsic::BoxDrop => args.first().copied(),
                    HostIntrinsic::BoxNew => op.result.or_else(|| args.get(1).copied()),
                    _ => None,
                };
                if let Some(v) = box_carrier_val {
                    if let Some(def) =
                        typed_host_handle_adt_def(types, func.values[v].ty, &untyped_js_defs)
                    {
                        host_box_defs.insert(def);
                    }
                }
                let target_arg = match intr {
                    HostIntrinsic::BoxMut | HostIntrinsic::BoxTake | HostIntrinsic::BoxDrop => {
                        args.first().copied()
                    }
                    HostIntrinsic::BoxNew if args.len() >= 2 => Some(args[1]),
                    _ => None,
                };
                if let Some(v) = target_arg {
                    if let Some(def) =
                        typed_host_handle_adt_def(types, func.values[v].ty, &untyped_js_defs)
                    {
                        mutable_defs.insert(def);
                        host_box_defs.insert(def);
                    }
                }
            }
        }
    }

    for (name, summary) in mutates_params {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        let types = &interns.types;
        for (&pi, acc) in &summary.params {
            if *acc == ParamFieldAccess::Whole {
                if let Some(&p) = func.params().get(pi) {
                    if let Some(def) =
                        typed_host_handle_adt_def(types, func.values[p].ty, &untyped_js_defs)
                    {
                        mutable_defs.insert(def);
                    }
                }
            }
        }
    }

    (mutable_defs, host_box_defs)
}

fn peel_ref_first_adt_arg(types: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..4 {
        let desc = types.get(ty)?;
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            _ => break,
        }
    }
    let TypeKind::Adt { args, .. } = &types.get(ty)?.kind else {
        return None;
    };
    args.first().copied()
}

fn boxref_closure_has_freeze_payload(
    clos_ty: TypeId,
    caller_interns: &Interns,
    cfn_func: &Func,
    cfn_interns: &Interns,
) -> bool {
    let mut cur = caller_interns.types.peeled(clos_ty);
    for _ in 0..4 {
        let Some(desc) = caller_interns.types.get(cur) else {
            break;
        };
        if let TypeKind::Reference { pointee, .. } = desc.kind {
            cur = caller_interns.types.peeled(pointee);
        } else {
            break;
        }
    }
    let is_fndef = matches!(
        caller_interns.types.get(cur).map(|d| &d.kind),
        Some(TypeKind::FnDef { .. })
    );
    let payload_idx = if is_fndef && cfn_func.sig.arguments.len() == 1 {
        0
    } else {
        1
    };
    let Some(&raw_arg_ty) = cfn_func.sig.arguments.get(payload_idx) else {
        return false;
    };
    let cfn_types = &cfn_interns.types;
    let unwrapped = match cfn_types.get(raw_arg_ty).map(|d| &d.kind) {
        Some(TypeKind::Tuple(elems)) if elems.len() == 1 => elems[0],
        _ => raw_arg_ty,
    };
    let payload_ty = match cfn_types.get(unwrapped).map(|d| &d.kind) {
        Some(
            TypeKind::Reference {
                mutable: false,
                pointee,
            }
            | TypeKind::RawPointer {
                mutable: false,
                pointee,
            },
        ) => *pointee,
        Some(
            TypeKind::Reference { mutable: true, .. } | TypeKind::RawPointer { mutable: true, .. },
        ) => {
            return false;
        }
        _ => unwrapped,
    };
    is_freeze_box_payload(cfn_interns, payload_ty, 24)
}

fn box_op_has_freeze_payload(
    op: &Op,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    non_freeze_boxref_closures: &BTreeSet<JsName>,
    reads_non_freeze_box: &BTreeSet<JsName>,
) -> bool {
    let OpKind::Call { args, .. } = &op.kind else {
        return true;
    };
    let Some(intr) = call_host_intrinsic(op, interns) else {
        return true;
    };
    match intr {
        HostIntrinsic::BoxAlive => false,
        HostIntrinsic::BoxVal => {
            let mut checked_any = false;
            if let Some(&a0) = args.first() {
                if let Some(payload_ty) = peel_ref_first_adt_arg(&interns.types, func.values[a0].ty)
                {
                    checked_any = true;
                    if !is_freeze_box_payload(interns, payload_ty, 24) {
                        return false;
                    }
                }
            }
            if let Some(res) = op.result {
                checked_any = true;
                if !is_freeze_box_payload(interns, func.values[res].ty, 24) {
                    return false;
                }
            }
            checked_any
        }
        HostIntrinsic::BoxRef if args.len() >= 2 => {
            if let Some(payload_ty) =
                peel_ref_first_adt_arg(&interns.types, func.values[args[0]].ty)
            {
                if !is_freeze_box_payload(interns, payload_ty, 24) {
                    return false;
                }
            }
            let clos = args[1];
            let Some(cfn) = resolve_closure_fn_name(func.values[clos].ty, interns, items) else {
                return false;
            };
            !non_freeze_boxref_closures.contains(&cfn) && !reads_non_freeze_box.contains(&cfn)
        }
        _ => true,
    }
}

fn compute_non_freeze_box_reads(
    graph: &Callgraph,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> (BTreeSet<JsName>, BTreeSet<JsName>) {
    let mut non_freeze_clos: BTreeSet<JsName> = BTreeSet::new();
    for name in live {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        let doms = Dominators::of(func);
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for op in block.all_ops() {
                let OpKind::Call { args, .. } = &op.kind else {
                    continue;
                };
                if call_host_intrinsic(op, interns) != Some(HostIntrinsic::BoxRef) || args.len() < 2
                {
                    continue;
                }
                let clos = args[1];
                let clos_ty = func.values[clos].ty;
                let Some(cfn) = resolve_closure_fn_name(clos_ty, interns, items) else {
                    continue;
                };
                if non_freeze_clos.contains(&cfn) {
                    continue;
                }
                let is_freeze = match (funcs.get(&cfn), interns_map.get(&cfn)) {
                    (Some(Ok(cfn_func)), Some(&cfn_interns)) => {
                        boxref_closure_has_freeze_payload(clos_ty, interns, cfn_func, cfn_interns)
                    }
                    _ => false,
                };
                if !is_freeze {
                    non_freeze_clos.insert(cfn);
                }
            }
        }
    }

    let mut reads_non_freeze: BTreeSet<JsName> = BTreeSet::new();
    for _ in 0..8 {
        let mut progress = false;
        for scc in &graph.sccs {
            for name in scc {
                if reads_non_freeze.contains(name) {
                    continue;
                }
                let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name))
                else {
                    continue;
                };
                let doms = Dominators::of(func);
                let mut hits = false;
                'scan: for (bi, block) in func.blocks.iter_enumerated() {
                    if !doms.is_reachable(bi) {
                        continue;
                    }
                    for op in block.all_ops() {
                        let OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } = &op.kind
                        else {
                            continue;
                        };
                        if let Some(intr) = call_host_intrinsic(op, interns) {
                            let bad = match intr {
                                HostIntrinsic::BoxAlive => true,
                                HostIntrinsic::BoxVal | HostIntrinsic::BoxRef => {
                                    !box_op_has_freeze_payload(
                                        op,
                                        func,
                                        interns,
                                        items,
                                        &non_freeze_clos,
                                        &reads_non_freeze,
                                    )
                                }
                                HostIntrinsic::Try => args.first().is_some_and(|&clos| {
                                    resolve_closure_fn_name(func.values[clos].ty, interns, items)
                                        .is_some_and(|cfn| reads_non_freeze.contains(&cfn))
                                }),
                                _ => false,
                            };
                            if bad {
                                hits = true;
                                break 'scan;
                            }
                        } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                            (semantic, callee)
                        {
                            if interns
                                .str(*link_name)
                                .is_some_and(|s| reads_non_freeze.contains(s))
                            {
                                hits = true;
                                break 'scan;
                            }
                        }
                    }
                }
                if hits {
                    reads_non_freeze.insert(name.clone());
                    progress = true;
                }
            }
        }
        if !progress {
            break;
        }
    }

    (non_freeze_clos, reads_non_freeze)
}

fn type_contains_adt_def(
    types: &TypeTable,
    ty: TypeId,
    defs: &BTreeSet<DefinitionId>,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if desc.layout.is_zst() {
        return false;
    }
    match &desc.kind {
        TypeKind::Reference { pointee, .. }
        | TypeKind::RawPointer { pointee, .. }
        | TypeKind::Array {
            element: pointee, ..
        }
        | TypeKind::Slice(pointee)
        | TypeKind::Pattern(pointee) => type_contains_adt_def(types, *pointee, defs, depth - 1),
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&e| type_contains_adt_def(types, e, defs, depth - 1)),
        TypeKind::Closure { upvars, .. } => upvars
            .iter()
            .any(|&u| type_contains_adt_def(types, u, defs, depth - 1)),
        TypeKind::Adt {
            def, args, kind, ..
        } => {
            if defs.contains(def) {
                return true;
            }
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Vec
                    | RepresentationCandidate::Box
                    | RepresentationCandidate::Rc
                    | RepresentationCandidate::Arc
                    | RepresentationCandidate::BTreeMap
            ) && !args.is_empty()
            {
                return args
                    .iter()
                    .any(|&a| type_contains_adt_def(types, a, defs, depth - 1));
            }
            if let Some(tf) = desc.js.transparent {
                if tf.ty != ty && type_contains_adt_def(types, tf.ty, defs, depth - 1) {
                    return true;
                }
            }
            match kind {
                AdtKind::Struct { fields, .. } => fields
                    .iter()
                    .any(|f| type_contains_adt_def(types, f.ty, defs, depth - 1)),
                AdtKind::Enum { variants, .. } => variants.iter().any(|v| {
                    v.fields
                        .iter()
                        .any(|f| type_contains_adt_def(types, f.ty, defs, depth - 1))
                }),
                AdtKind::Union { .. } | AdtKind::Opaque => false,
            }
        }
        _ => false,
    }
}

fn seed_value_for_adt_defs(
    types: &TypeTable,
    ty: TypeId,
    v: ValueId,
    defs: &BTreeSet<DefinitionId>,
    prop: &mut MutPropState<'_>,
) {
    let mut inner_ty = ty;
    for _ in 0..4 {
        let Some(desc) = types.get(inner_ty) else {
            return;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                inner_ty = *pointee;
            }
            _ => break,
        }
    }
    if peel_ref_adt_def(types, inner_ty).is_some_and(|def| defs.contains(&def)) {
        prop.vals[v] = true;
        return;
    }
    if single_non_zst_field(types, inner_ty).is_none() {
        if let Some(desc) = types.get(inner_ty) {
            match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } if desc.js.transparent.is_none() => {
                    for (fi, f) in fields.iter().enumerate() {
                        if !types.is_zst(f.ty) && type_contains_adt_def(types, f.ty, defs, 16) {
                            prop.fields.entry(v).or_default().insert(fi as u32);
                        }
                    }
                    return;
                }
                TypeKind::Tuple(elems) => {
                    for (fi, &ety) in elems.iter().enumerate() {
                        if !types.is_zst(ety) && type_contains_adt_def(types, ety, defs, 16) {
                            prop.fields.entry(v).or_default().insert(fi as u32);
                        }
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    if type_contains_adt_def(types, inner_ty, defs, 16) {
        prop.vals[v] = true;
    }
}

fn is_opaque_host_box_producer(
    op: &Op,
    interns: &Interns,
    forwards: &BTreeMap<JsName, BTreeSet<usize>>,
) -> bool {
    match &op.kind {
        OpKind::Const(_) => true,
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if let Some(intr) = call_host_intrinsic(op, interns) {
                !(intr == HostIntrinsic::BoxNew && args.len() == 1)
                    && !(is_handle_passthrough_intrinsic(intr) && args.len() == 1)
            } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                (semantic, callee)
            {
                !interns
                    .str(*link_name)
                    .is_some_and(|s| forwards.contains_key(s))
            } else {
                true
            }
        }
        _ => false,
    }
}

fn mark_arg_mutable(
    arg: ValueId,
    acc: &ParamFieldAccess,
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    vals: &mut IndexVec<ValueId, bool>,
    fields: &mut BTreeMap<ValueId, BTreeSet<u32>>,
) {
    match acc {
        ParamFieldAccess::Whole => {
            vals[arg] = true;
        }
        ParamFieldAccess::Fields(fs) => {
            if let Some(agg_fields) = peel_to_local_aggregate(func, du, arg) {
                for &fi in fs {
                    if let Some(&fv) = agg_fields.get(fi as usize) {
                        vals[fv] = true;
                    }
                }
                if single_non_zst_field(&interns.types, func.values[arg].ty)
                    .is_some_and(|(sf, _)| fs.contains(&sf))
                {
                    vals[arg] = true;
                }
            } else {
                fields.entry(arg).or_default().extend(fs.iter().copied());
                if single_non_zst_field(&interns.types, func.values[arg].ty)
                    .is_some_and(|(sf, _)| fs.contains(&sf))
                {
                    vals[arg] = true;
                }
            }
        }
    }
}

fn collect_use_ref_aliases(
    func: &Func,
    interns: &Interns,
    doms: &Dominators,
    incoming: &IndexVec<ValueId, Vec<ValueId>>,
    returns_mutable: &BTreeMap<JsName, MutableBoxReturnSummary>,
) -> IndexVec<ValueId, bool> {
    let types = &interns.types;
    let mut is_ref: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
    let mut cell_ref: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());

    for (bi, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            let is_seed = is_direct_use_ref_call(op, interns)
                || matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic: CallSemantic::Ordinary,
                        ..
                    } if interns
                        .str(*link_name)
                        .and_then(|s| returns_mutable.get(s))
                        == Some(&MutableBoxReturnSummary::Whole)
                );
            if is_seed {
                is_ref[res] = true;
            }
        }
    }
    if !is_ref.iter().any(|&b| b) {
        return is_ref;
    }

    for _ in 0..8 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    if !is_ref[p] && incoming[p].iter().any(|&a| is_ref[a]) {
                        is_ref[p] = true;
                        changed = true;
                    }
                }
            }
            for op in block.all_ops() {
                if let OpKind::CellStore { cell, v } = &op.kind {
                    if is_ref[*v] && !cell_ref[*cell] {
                        cell_ref[*cell] = true;
                        changed = true;
                    }
                }
                let Some(res) = op.result else { continue };
                if is_ref[res] {
                    continue;
                }
                let next = match &op.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::Deref(s)
                    | OpKind::BorrowView {
                        root: Root::Value(s),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        ..
                    } => is_ref[*s],
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => cell_ref[*c],
                    OpKind::Aggregate { fields, .. } => {
                        single_non_zst_field(types, func.values[res].ty)
                            .and_then(|(fi, _)| fields.get(fi as usize))
                            .is_some_and(|&fv| is_ref[fv])
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                            == Some(*field)
                            && is_ref[*base]
                    }
                    OpKind::Call { args, .. } => {
                        args.len() == 1
                            && call_host_intrinsic(op, interns)
                                .is_some_and(is_handle_passthrough_intrinsic)
                            && is_ref[args[0]]
                    }
                    _ => false,
                };
                if next {
                    is_ref[res] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    is_ref
}

fn collect_entry_param_unpacked(
    func: &Func,
    interns: &Interns,
    doms: &Dominators,
    incoming: &IndexVec<ValueId, Vec<ValueId>>,
) -> IndexVec<ValueId, bool> {
    let mut derived: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
    let mut cell_derived: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());
    for &p in func.params() {
        derived[p] = true;
    }
    for _ in 0..8 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    if !derived[p] && incoming[p].iter().any(|&a| derived[a]) {
                        derived[p] = true;
                        changed = true;
                    }
                }
            }
            for op in block.all_ops() {
                if let OpKind::CellStore { cell, v } = &op.kind {
                    if derived[*v] && !cell_derived[*cell] {
                        cell_derived[*cell] = true;
                        changed = true;
                    }
                }
                let Some(res) = op.result else { continue };
                if derived[res] {
                    continue;
                }
                let next = match &op.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::Deref(s)
                    | OpKind::Field { base: s, .. }
                    | OpKind::Repeat { v: s, .. }
                    | OpKind::SliceView { ptr: s, .. }
                    | OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: s,
                        ..
                    }
                    | OpKind::BorrowView {
                        root: Root::Value(s),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        ..
                    } => derived[*s],
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => cell_derived[*c],
                    OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                        Some(
                            HostIntrinsic::OpaqueFromJs
                            | HostIntrinsic::RawFromJs
                            | HostIntrinsic::Read,
                        ) if args.len() == 1 => derived[args[0]],
                        Some(HostIntrinsic::PropGet | HostIntrinsic::SlotGet)
                            if args.len() == 2 =>
                        {
                            derived[args[0]]
                        }
                        _ => false,
                    },
                    _ => false,
                };
                if next {
                    derived[res] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    derived
}

fn merge_field_set(
    map: &mut BTreeMap<ValueId, BTreeSet<u32>>,
    key: ValueId,
    src: &BTreeSet<u32>,
) -> bool {
    if src.is_empty() {
        return false;
    }
    let entry = map.entry(key).or_default();
    let before = entry.len();
    entry.extend(src.iter().copied());
    entry.len() != before
}

fn merge_cell_field_set(
    map: &mut BTreeMap<CellId, BTreeSet<u32>>,
    key: CellId,
    src: &BTreeSet<u32>,
) -> bool {
    if src.is_empty() {
        return false;
    }
    let entry = map.entry(key).or_default();
    let before = entry.len();
    entry.extend(src.iter().copied());
    entry.len() != before
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum AdtDefSeedMode {
    None,
    DedicatedAndOpaque,
    Full,
}

fn fn_has_potential_box_read(
    func: &Func,
    interns: &Interns,
    doms: &Dominators,
    reads_host_box_params: &BTreeMap<JsName, HostReadParamSummary>,
) -> bool {
    for (bi, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in block.all_ops() {
            let OpKind::Call {
                callee, semantic, ..
            } = &op.kind
            else {
                continue;
            };
            if let Some(intr) = call_host_intrinsic(op, interns) {
                if matches!(
                    intr,
                    HostIntrinsic::BoxRef
                        | HostIntrinsic::BoxVal
                        | HostIntrinsic::BoxAlive
                        | HostIntrinsic::PropGet
                        | HostIntrinsic::SlotGet
                        | HostIntrinsic::Try
                ) {
                    return true;
                }
            } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                (semantic, callee)
            {
                if interns
                    .str(*link_name)
                    .is_some_and(|s| reads_host_box_params.contains_key(s))
                {
                    return true;
                }
            }
        }
    }
    false
}

fn arg_matches_mut_read(
    arg: ValueId,
    acc: &ParamFieldAccess,
    func: &Func,
    du: &DefsAndUses,
    mb: &MutableBoxAnalysis,
) -> bool {
    match acc {
        ParamFieldAccess::Whole => mb.vals[arg] || mb.fields.contains_key(&arg),
        ParamFieldAccess::Fields(fs) => {
            if let Some(agg_fields) = peel_to_local_aggregate(func, du, arg) {
                fs.iter().any(|&fi| {
                    agg_fields
                        .get(fi as usize)
                        .is_some_and(|&fv| mb.vals[fv] || mb.fields.contains_key(&fv))
                })
            } else {
                mb.vals[arg]
                    || mb
                        .fields
                        .get(&arg)
                        .is_some_and(|mfs| fs.iter().any(|f| mfs.contains(f)))
            }
        }
    }
}

fn arg_matches_untracked_mut_read(
    arg: ValueId,
    acc: &ParamFieldAccess,
    func: &Func,
    mb_full: &MutableBoxAnalysis,
    orig: &FnParamOriginTable,
) -> bool {
    match acc {
        ParamFieldAccess::Whole => {
            (mb_full.vals[arg] || mb_full.fields.contains_key(&arg))
                && orig.val_origins[arg].is_empty()
        }
        ParamFieldAccess::Fields(fs) => {
            if let Some(agg_fields) = peel_to_local_aggregate(func, &orig.du, arg) {
                fs.iter().any(|&fi| {
                    agg_fields.get(fi as usize).is_some_and(|&fv| {
                        (mb_full.vals[fv] || mb_full.fields.contains_key(&fv))
                            && orig.val_origins[fv].is_empty()
                    })
                })
            } else {
                (mb_full.vals[arg]
                    || mb_full
                        .fields
                        .get(&arg)
                        .is_some_and(|mfs| fs.iter().any(|f| mfs.contains(f))))
                    && orig.val_origins[arg].is_empty()
            }
        }
    }
}

struct SeedAnywhereCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    items: &'a ItemIndex,
    orig: &'a FnParamOriginTable,
    mb_dedicated: &'a MutableBoxAnalysis,
    mb_full: &'a MutableBoxAnalysis,
    reads_host_box_params: &'a BTreeMap<JsName, HostReadParamSummary>,
}

fn op_seeds_mutable_box_anywhere(op: &Op, ctx: &SeedAnywhereCtx<'_>) -> bool {
    let OpKind::Call {
        callee,
        args,
        semantic,
        ..
    } = &op.kind
    else {
        return false;
    };
    let check_handle = |h: ValueId| -> bool {
        ctx.mb_dedicated.vals[h] || (ctx.mb_full.vals[h] && ctx.orig.val_origins[h].is_empty())
    };
    let check_summary_on_arg = |arg: ValueId, acc: &ParamFieldAccess| -> bool {
        arg_matches_mut_read(arg, acc, ctx.func, &ctx.orig.du, ctx.mb_dedicated)
            || arg_matches_untracked_mut_read(arg, acc, ctx.func, ctx.mb_full, ctx.orig)
    };
    if let Some(intr) = call_host_intrinsic(op, ctx.interns) {
        return match intr {
            HostIntrinsic::BoxAlive => true,
            HostIntrinsic::BoxRef if args.len() >= 2 => {
                if check_handle(args[0]) {
                    return true;
                }
                let clos = args[1];
                resolve_closure_fn_name(ctx.func.values[clos].ty, ctx.interns, ctx.items)
                    .and_then(|cfn| ctx.reads_host_box_params.get(&cfn))
                    .is_some_and(|rs| {
                        rs.box_reads
                            .params
                            .get(&0)
                            .is_some_and(|acc| check_summary_on_arg(clos, acc))
                            || rs
                                .prop_reads
                                .params
                                .get(&0)
                                .is_some_and(|acc| check_summary_on_arg(clos, acc))
                    })
            }
            HostIntrinsic::BoxVal | HostIntrinsic::PropGet | HostIntrinsic::SlotGet => {
                args.first().is_some_and(|&a0| check_handle(a0))
            }
            HostIntrinsic::Try => args.first().is_some_and(|&clos| {
                resolve_closure_fn_name(ctx.func.values[clos].ty, ctx.interns, ctx.items)
                    .and_then(|cfn| ctx.reads_host_box_params.get(&cfn))
                    .is_some_and(|rs| {
                        rs.box_reads
                            .params
                            .get(&0)
                            .is_some_and(|acc| check_summary_on_arg(clos, acc))
                            || rs
                                .prop_reads
                                .params
                                .get(&0)
                                .is_some_and(|acc| check_summary_on_arg(clos, acc))
                    })
            }),
            _ => false,
        };
    }
    if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) = (semantic, callee) {
        if let Some(rs) = ctx
            .interns
            .str(*link_name)
            .and_then(|s| ctx.reads_host_box_params.get(s))
        {
            for (&pi, acc) in &rs.box_reads.params {
                if args.get(pi).is_some_and(|&a| check_summary_on_arg(a, acc)) {
                    return true;
                }
            }
            for (&pi, acc) in &rs.prop_reads.params {
                if args.get(pi).is_some_and(|&a| check_summary_on_arg(a, acc)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Computes whole-program functions that transitively read a dedicated mutable ref wrapper
/// (`Ref<T>`, `NodeRef`), a `useRef`/mutated box, or an untracked `HostBox` (whose parameter
/// origin was lost through slice/iterator/map/TLS indirection).
///
/// Param-sensitive helpers over generic `HostBox<T>` (e.g. `HostBox::with_ref`, `State::get`,
/// `tot_state(&[State<i32>])`) are NOT flagged here and remain tracked precisely via
/// `reads_host_box_params`.
fn compute_reads_mutable_box_anywhere(
    graph: &Callgraph,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    items: &ItemIndex,
    origin_tables: &BTreeMap<JsName, FnParamOriginTable>,
    facts: &MutableBoxProgramFacts,
) -> BTreeSet<JsName> {
    let mut reads_anywhere: BTreeSet<JsName> = BTreeSet::new();

    for scc in &graph.sccs {
        for name in scc {
            let (Some(Ok(func)), Some(&interns), Some(orig)) = (
                funcs.get(name),
                interns_map.get(name),
                origin_tables.get(name),
            ) else {
                continue;
            };
            if !fn_has_potential_box_read(func, interns, &orig.doms, &facts.reads_host_box_params) {
                continue;
            }
            let mb_dedicated = MutableBoxAnalysis::compute_with_mode(
                func,
                interns,
                items,
                facts,
                AdtDefSeedMode::DedicatedAndOpaque,
            );
            let mb_full = MutableBoxAnalysis::compute_with_mode(
                func,
                interns,
                items,
                facts,
                AdtDefSeedMode::Full,
            );
            let seed_ctx = SeedAnywhereCtx {
                func,
                interns,
                items,
                orig,
                mb_dedicated: &mb_dedicated,
                mb_full: &mb_full,
                reads_host_box_params: &facts.reads_host_box_params,
            };
            'scan: for (bi, block) in func.blocks.iter_enumerated() {
                if !orig.doms.is_reachable(bi) {
                    continue;
                }
                for op in block.all_ops() {
                    if op_seeds_mutable_box_anywhere(op, &seed_ctx) {
                        reads_anywhere.insert(name.clone());
                        break 'scan;
                    }
                }
            }
        }
    }

    for _ in 0..16 {
        let mut progress = false;
        for scc in &graph.sccs {
            for name in scc {
                if reads_anywhere.contains(name) {
                    continue;
                }
                let (Some(Ok(func)), Some(&interns), Some(orig)) = (
                    funcs.get(name),
                    interns_map.get(name),
                    origin_tables.get(name),
                ) else {
                    continue;
                };
                let mut hits = false;
                'prop: for (bi, block) in func.blocks.iter_enumerated() {
                    if !orig.doms.is_reachable(bi) {
                        continue;
                    }
                    for op in block.all_ops() {
                        let OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } = &op.kind
                        else {
                            continue;
                        };
                        if let Some(intr) = call_host_intrinsic(op, interns) {
                            let clos_opt = match intr {
                                HostIntrinsic::BoxRef => args.get(1).copied(),
                                HostIntrinsic::Try => args.first().copied(),
                                _ => None,
                            };
                            if clos_opt.is_some_and(|clos| {
                                resolve_closure_fn_name(func.values[clos].ty, interns, items)
                                    .is_some_and(|cfn| reads_anywhere.contains(&cfn))
                            }) {
                                hits = true;
                                break 'prop;
                            }
                        } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                            (semantic, callee)
                        {
                            if interns
                                .str(*link_name)
                                .is_some_and(|s| reads_anywhere.contains(s))
                            {
                                hits = true;
                                break 'prop;
                            }
                        }
                    }
                }
                if hits {
                    reads_anywhere.insert(name.clone());
                    progress = true;
                }
            }
        }
        if !progress {
            break;
        }
    }

    reads_anywhere
}

impl MutableBoxAnalysis {
    /// Computes the intra-function may-analysis of mutable `HostBox` / `useRef` handles.
    pub(super) fn compute(
        func: &Func,
        interns: &Interns,
        items: &ItemIndex,
        mb_facts: &MutableBoxProgramFacts,
        use_adt_defs: bool,
    ) -> Self {
        Self::compute_with_mode(
            func,
            interns,
            items,
            mb_facts,
            if use_adt_defs {
                AdtDefSeedMode::Full
            } else {
                AdtDefSeedMode::None
            },
        )
    }

    fn compute_with_mode(
        func: &Func,
        interns: &Interns,
        items: &ItemIndex,
        mb_facts: &MutableBoxProgramFacts,
        seed_mode: AdtDefSeedMode,
    ) -> Self {
        let types = &interns.types;
        let doms = Dominators::of(func);
        let du = build_defs_and_uses(func);
        let ptr_to_cell = collect_ptr_to_cell(func, &doms);
        let incoming = collect_reachable_incoming(func, &doms);
        let use_ref_vals = collect_use_ref_aliases(
            func,
            interns,
            &doms,
            &incoming,
            &mb_facts.returns_mutable_host_box,
        );

        let mut vals: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
        let mut fields: BTreeMap<ValueId, BTreeSet<u32>> = BTreeMap::new();
        let mut cell_mut: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());
        let mut cell_fields: BTreeMap<CellId, BTreeSet<u32>> = BTreeMap::new();

        // Phase 1: Seed direct/interprocedural mutations & values stored into `react::useRef`,
        // then propagate backward along aliasing handles so sibling clones/originals are caught.
        seed_mutated_handles(
            func,
            interns,
            items,
            &doms,
            &du,
            &use_ref_vals,
            mb_facts,
            &mut vals,
            &mut fields,
        );
        let mut prop = MutPropState {
            vals: &mut vals,
            fields: &mut fields,
            cell_mut: &mut cell_mut,
            cell_fields: &mut cell_fields,
        };
        let prop_ctx = MutPropCtx {
            func,
            interns,
            doms: &doms,
            ptr_to_cell: &ptr_to_cell,
            incoming: &incoming,
            forwards: &mb_facts.forwards_param_to_return,
        };
        propagate_mutated_backward(&prop_ctx, &mut prop);

        // Phase 2: Add non-mutation mutable-box origins (`useRef`, `returns_mutable_host_box`,
        // entry-param-derived nominal mutable-box ADTs) and propagate forward (may-analysis).
        for (v, &is_ur) in use_ref_vals.iter_enumerated() {
            if is_ur {
                prop.vals[v] = true;
            }
        }
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } = &op.kind
                {
                    if let Some(summary) = interns
                        .str(*link_name)
                        .and_then(|s| mb_facts.returns_mutable_host_box.get(s))
                    {
                        match summary {
                            MutableBoxReturnSummary::Whole => prop.vals[res] = true,
                            MutableBoxReturnSummary::Fields(fs) => {
                                merge_field_set(prop.fields, res, fs);
                            }
                        }
                    }
                }
            }
        }
        if seed_mode != AdtDefSeedMode::None && !mb_facts.mutable_box_adt_defs.is_empty() {
            let dedicated_defs: BTreeSet<DefinitionId> = mb_facts
                .mutable_box_adt_defs
                .difference(&mb_facts.host_box_adt_defs)
                .copied()
                .collect();
            let mutated_host_box_defs: BTreeSet<DefinitionId> = mb_facts
                .mutable_box_adt_defs
                .intersection(&mb_facts.host_box_adt_defs)
                .copied()
                .collect();

            if !dedicated_defs.is_empty() {
                for &p in func.params() {
                    seed_value_for_adt_defs(
                        types,
                        func.values[p].ty,
                        p,
                        &dedicated_defs,
                        &mut prop,
                    );
                }
                for (bi, block) in func.blocks.iter_enumerated() {
                    if !doms.is_reachable(bi) {
                        continue;
                    }
                    for &p in &block.params {
                        seed_value_for_adt_defs(
                            types,
                            func.values[p].ty,
                            p,
                            &dedicated_defs,
                            &mut prop,
                        );
                    }
                    for op in block.all_ops() {
                        if let Some(res) = op.result {
                            seed_value_for_adt_defs(
                                types,
                                func.values[res].ty,
                                res,
                                &dedicated_defs,
                                &mut prop,
                            );
                        }
                    }
                }
            }

            if !mutated_host_box_defs.is_empty() {
                if seed_mode == AdtDefSeedMode::Full {
                    let unpacked = collect_entry_param_unpacked(func, interns, &doms, &incoming);
                    for (v, &is_unpacked) in unpacked.iter_enumerated() {
                        if is_unpacked {
                            seed_value_for_adt_defs(
                                types,
                                func.values[v].ty,
                                v,
                                &mutated_host_box_defs,
                                &mut prop,
                            );
                        }
                    }
                }
                for (bi, block) in func.blocks.iter_enumerated() {
                    if !doms.is_reachable(bi) {
                        continue;
                    }
                    for op in block.all_ops() {
                        let Some(res) = op.result else { continue };
                        if is_opaque_host_box_producer(
                            op,
                            interns,
                            &mb_facts.forwards_param_to_return,
                        ) {
                            seed_value_for_adt_defs(
                                types,
                                func.values[res].ty,
                                res,
                                &mutated_host_box_defs,
                                &mut prop,
                            );
                        }
                    }
                }
            }
        }

        propagate_mutable_forward(&prop_ctx, &mut prop);

        Self { vals, fields }
    }

    /// Returns `true` iff `op` reads the payload or property of a mutable `HostBox` / `useRef`
    /// handle, reads a `HostBox` with a non-`Freeze` payload (e.g. `Cell`/`RefCell`/`Mutex`/
    /// `Atomic*`/`HostBox`), probes box liveness (`BoxAlive`), or reads a `HostBox` whose handle
    /// is `stable_values[h] == true` and NOT a proven-immutable local `BoxNew`.
    pub(super) fn op_reads_mutable_host_box(&self, op: &Op, ctx: &BoxReadCheckCtx<'_>) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if let Some(intr) = call_host_intrinsic(op, ctx.interns) {
            return match intr {
                HostIntrinsic::BoxRef if args.len() >= 2 => {
                    if !box_op_has_freeze_payload(
                        op,
                        ctx.func,
                        ctx.interns,
                        ctx.items,
                        &ctx.mb_facts.non_freeze_boxref_closures,
                        &ctx.mb_facts.reads_non_freeze_box,
                    ) {
                        return true;
                    }
                    if self.is_mutable_or_stable_nonlocal_box(args[0], true, ctx) {
                        return true;
                    }
                    let clos = args[1];
                    resolve_closure_fn_name(ctx.func.values[clos].ty, ctx.interns, ctx.items)
                        .is_some_and(|cfn| {
                            ctx.mb_facts.reads_mutable_box_anywhere.contains(&cfn)
                                || ctx
                                    .mb_facts
                                    .reads_host_box_params
                                    .get(&cfn)
                                    .is_some_and(|rs| self.closure_arg_reads_mutable(clos, rs, ctx))
                        })
                }
                HostIntrinsic::BoxAlive => true,
                HostIntrinsic::BoxVal => {
                    if !box_op_has_freeze_payload(
                        op,
                        ctx.func,
                        ctx.interns,
                        ctx.items,
                        &ctx.mb_facts.non_freeze_boxref_closures,
                        &ctx.mb_facts.reads_non_freeze_box,
                    ) {
                        return true;
                    }
                    args.first()
                        .is_some_and(|&a0| self.is_mutable_or_stable_nonlocal_box(a0, true, ctx))
                }
                HostIntrinsic::PropGet | HostIntrinsic::SlotGet => args
                    .first()
                    .is_some_and(|&a0| self.is_mutable_or_stable_nonlocal_box(a0, false, ctx)),
                HostIntrinsic::Try => args.first().is_some_and(|&clos| {
                    type_contains_interior_mutability(ctx.interns, ctx.func.values[clos].ty, 16)
                        || resolve_closure_fn_name(ctx.func.values[clos].ty, ctx.interns, ctx.items)
                            .is_some_and(|cfn| {
                                ctx.mb_facts.reads_non_freeze_box.contains(&cfn)
                                    || ctx.mb_facts.reads_mutable_box_anywhere.contains(&cfn)
                                    || ctx.mb_facts.reads_host_box_params.get(&cfn).is_some_and(
                                        |rs| self.closure_arg_reads_mutable(clos, rs, ctx),
                                    )
                            })
                }),
                _ => false,
            };
        }

        if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) = (semantic, callee) {
            if args
                .iter()
                .any(|&a| type_contains_interior_mutability(ctx.interns, ctx.func.values[a].ty, 16))
            {
                return true;
            }
            let Some(cname) = ctx.interns.str(*link_name) else {
                return false;
            };
            if ctx.mb_facts.reads_non_freeze_box.contains(cname)
                || ctx.mb_facts.reads_mutable_box_anywhere.contains(cname)
            {
                return true;
            }
            let Some(rs) = ctx.mb_facts.reads_host_box_params.get(cname) else {
                return false;
            };
            for (&pi, acc) in &rs.box_reads.params {
                if let Some(&arg) = args.get(pi) {
                    if self.arg_matches_read(arg, acc, true, ctx) {
                        return true;
                    }
                }
            }
            for (&pi, acc) in &rs.prop_reads.params {
                if let Some(&arg) = args.get(pi) {
                    if self.arg_matches_read(arg, acc, false, ctx) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn closure_arg_reads_mutable(
        &self,
        clos: ValueId,
        rs: &HostReadParamSummary,
        ctx: &BoxReadCheckCtx<'_>,
    ) -> bool {
        if let Some(acc) = rs.box_reads.params.get(&0) {
            if self.arg_matches_read(clos, acc, true, ctx) {
                return true;
            }
        }
        if let Some(acc) = rs.prop_reads.params.get(&0) {
            if self.arg_matches_read(clos, acc, false, ctx) {
                return true;
            }
        }
        false
    }

    fn is_mutable_or_stable_nonlocal_box(
        &self,
        v: ValueId,
        check_stable_nonlocal: bool,
        ctx: &BoxReadCheckCtx<'_>,
    ) -> bool {
        if self.vals[v] {
            return true;
        }
        if check_stable_nonlocal
            && ctx.stable_values.is_some_and(|sv| sv[v])
            && !self.is_proven_local_immutable_box_new(ctx.func, ctx.interns, ctx.du, v)
        {
            return true;
        }
        false
    }

    fn arg_matches_read(
        &self,
        arg: ValueId,
        acc: &ParamFieldAccess,
        check_stable_nonlocal: bool,
        ctx: &BoxReadCheckCtx<'_>,
    ) -> bool {
        if self.is_mutable_or_stable_nonlocal_box(arg, check_stable_nonlocal, ctx) {
            return true;
        }
        if self
            .fields
            .get(&arg)
            .is_some_and(|mfs| acc.matches_fields(mfs))
        {
            return true;
        }
        if let Some(agg_fields) = peel_to_local_aggregate(ctx.func, ctx.du, arg) {
            return match acc {
                ParamFieldAccess::Whole => agg_fields.iter().any(|&fv| {
                    self.is_mutable_or_stable_nonlocal_box(fv, check_stable_nonlocal, ctx)
                        || self.fields.contains_key(&fv)
                }),
                ParamFieldAccess::Fields(fs) => fs.iter().any(|&fi| {
                    agg_fields.get(fi as usize).is_some_and(|&fv| {
                        self.is_mutable_or_stable_nonlocal_box(fv, check_stable_nonlocal, ctx)
                            || self.fields.contains_key(&fv)
                    })
                }),
            };
        }
        false
    }

    fn is_proven_local_immutable_box_new(
        &self,
        func: &Func,
        interns: &Interns,
        du: &DefsAndUses,
        mut v: ValueId,
    ) -> bool {
        let types = &interns.types;
        for _ in 0..8 {
            if self.vals[v] {
                return false;
            }
            let Some((bi, oi)) = du.defs[v] else {
                return false;
            };
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => v = *s,
                OpKind::Aggregate { fields, .. } => {
                    let Some((fi, _)) = single_non_zst_field(types, func.values[v].ty) else {
                        return false;
                    };
                    let Some(&fv) = fields.get(fi as usize) else {
                        return false;
                    };
                    v = fv;
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                    == Some(*field) =>
                {
                    v = *base;
                }
                OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                    Some(HostIntrinsic::BoxNew) if args.len() == 1 => return true,
                    Some(intr) if is_handle_passthrough_intrinsic(intr) && args.len() == 1 => {
                        v = args[0];
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal phase-1 mutation seeding helper"
)]
fn seed_mutated_handles(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    doms: &Dominators,
    du: &DefsAndUses,
    use_ref_vals: &IndexVec<ValueId, bool>,
    mb_facts: &MutableBoxProgramFacts,
    vals: &mut IndexVec<ValueId, bool>,
    fields: &mut BTreeMap<ValueId, BTreeSet<u32>>,
) {
    let types = &interns.types;
    for (bi, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Aggregate {
                    fields: agg_fields, ..
                } => {
                    if let Some(res) = op.result {
                        if let Some(cfn) =
                            resolve_env_closure_fn_name(func.values[res].ty, interns, items)
                        {
                            if let Some(acc) = mb_facts
                                .mutates_host_box_params
                                .get(&cfn)
                                .and_then(|ms| ms.params.get(&0))
                            {
                                match acc {
                                    ParamFieldAccess::Whole => {
                                        for &fv in agg_fields {
                                            if type_may_contain_host_handle(
                                                types,
                                                func.values[fv].ty,
                                                6,
                                            ) {
                                                vals[fv] = true;
                                            }
                                        }
                                    }
                                    ParamFieldAccess::Fields(fs) => {
                                        for &fi in fs {
                                            if let Some(&fv) = agg_fields.get(fi as usize) {
                                                vals[fv] = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::BoxMut
                            | HostIntrinsic::BoxTake
                            | HostIntrinsic::BoxDrop => {
                                if let Some(&a0) = args.first() {
                                    vals[a0] = true;
                                }
                                if intr == HostIntrinsic::BoxMut {
                                    if let Some(&clos) = args.get(1) {
                                        if let Some(cfn) = resolve_closure_fn_name(
                                            func.values[clos].ty,
                                            interns,
                                            items,
                                        ) {
                                            if let Some(acc) = mb_facts
                                                .mutates_host_box_params
                                                .get(&cfn)
                                                .and_then(|ms| ms.params.get(&0))
                                            {
                                                mark_arg_mutable(
                                                    clos, acc, func, interns, du, vals, fields,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            HostIntrinsic::BoxNew if args.len() >= 2 => {
                                vals[args[1]] = true;
                            }
                            HostIntrinsic::PropSet | HostIntrinsic::SlotSet if args.len() >= 3 => {
                                if use_ref_vals[args[0]] {
                                    vals[args[2]] = true;
                                }
                            }
                            _ => {
                                for spec in host_closure_arg_specs(intr, args.len()) {
                                    if let Some(&clos) = args.get(spec.arg_idx) {
                                        if let Some(cfn) = resolve_closure_fn_name(
                                            func.values[clos].ty,
                                            interns,
                                            items,
                                        ) {
                                            if let Some(acc) = mb_facts
                                                .mutates_host_box_params
                                                .get(&cfn)
                                                .and_then(|ms| ms.params.get(&0))
                                            {
                                                mark_arg_mutable(
                                                    clos, acc, func, interns, du, vals, fields,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                        (semantic, callee)
                    {
                        if let Some(ms) = interns
                            .str(*link_name)
                            .and_then(|s| mb_facts.mutates_host_box_params.get(s))
                        {
                            for (&pi, acc) in &ms.params {
                                if let Some(&a) = args.get(pi) {
                                    mark_arg_mutable(a, acc, func, interns, du, vals, fields);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

struct MutPropCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    doms: &'a Dominators,
    ptr_to_cell: &'a BTreeMap<ValueId, CellId>,
    incoming: &'a IndexVec<ValueId, Vec<ValueId>>,
    forwards: &'a BTreeMap<JsName, BTreeSet<usize>>,
}

struct MutPropState<'a> {
    vals: &'a mut IndexVec<ValueId, bool>,
    fields: &'a mut BTreeMap<ValueId, BTreeSet<u32>>,
    cell_mut: &'a mut IndexVec<CellId, bool>,
    cell_fields: &'a mut BTreeMap<CellId, BTreeSet<u32>>,
}

fn propagate_mutated_backward(ctx: &MutPropCtx<'_>, st: &mut MutPropState<'_>) {
    for _ in 0..16 {
        let mut changed = false;
        for (bi, block) in ctx.func.blocks.iter_enumerated() {
            if !ctx.doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    if st.vals[p] {
                        for &arg in &ctx.incoming[p] {
                            if !st.vals[arg] {
                                st.vals[arg] = true;
                                changed = true;
                            }
                        }
                    }
                    if let Some(pfs) = st.fields.get(&p).cloned() {
                        for &arg in &ctx.incoming[p] {
                            if merge_field_set(st.fields, arg, &pfs) {
                                changed = true;
                            }
                        }
                    }
                }
            }
            for op in block.all_ops() {
                if step_backward_op(ctx, st, op) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

fn step_backward_op(ctx: &MutPropCtx<'_>, st: &mut MutPropState<'_>, op: &Op) -> bool {
    let mut changed = false;
    match &op.kind {
        OpKind::CellStore { cell, v } => {
            if st.cell_mut[*cell] && !st.vals[*v] {
                st.vals[*v] = true;
                changed = true;
            }
            if let Some(cfs) = st.cell_fields.get(cell).cloned() {
                if merge_field_set(st.fields, *v, &cfs) {
                    changed = true;
                }
            }
        }
        OpKind::StoreThrough { ptr, v } => {
            if let Some(&c) = ctx.ptr_to_cell.get(ptr) {
                if st.cell_mut[c] && !st.vals[*v] {
                    st.vals[*v] = true;
                    changed = true;
                }
                if let Some(cfs) = st.cell_fields.get(&c).cloned() {
                    if merge_field_set(st.fields, *v, &cfs) {
                        changed = true;
                    }
                }
            }
        }
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } => {
            let base_mut = st.vals[*base]
                || (variant.is_none()
                    && st.fields.get(base).is_some_and(|bfs| bfs.contains(field)));
            if base_mut && !st.vals[*v] {
                st.vals[*v] = true;
                changed = true;
            }
        }
        _ => {}
    }
    let Some(res) = op.result else {
        return changed;
    };
    if st.vals[res] && step_backward_whole_val(ctx, st, op, res) {
        changed = true;
    }
    if let Some(rfs) = st.fields.get(&res).cloned() {
        if step_backward_fields(ctx, st, op, res, &rfs) {
            changed = true;
        }
    }
    changed
}

fn step_backward_whole_val(
    ctx: &MutPropCtx<'_>,
    st: &mut MutPropState<'_>,
    op: &Op,
    res: ValueId,
) -> bool {
    let types = &ctx.interns.types;
    let func = ctx.func;
    let mut changed = false;
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } | OpKind::Deref(s) => {
            if !st.vals[*s] {
                st.vals[*s] = true;
                changed = true;
            }
        }
        OpKind::BorrowView {
            root: Root::Value(s),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(s),
            path,
            ..
        } => {
            if let Some(fi) = first_multi_field_proj(types, func.values[*s].ty, path) {
                if st.fields.entry(*s).or_default().insert(fi) {
                    changed = true;
                }
            } else if !st.vals[*s] {
                st.vals[*s] = true;
                changed = true;
            }
        }
        OpKind::BorrowView {
            root: Root::Cell(c),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(c),
            path,
            ..
        } => {
            if let Some(fi) = first_multi_field_proj(types, func.cells[*c].ty, path) {
                if st.cell_fields.entry(*c).or_default().insert(fi) {
                    changed = true;
                }
            } else if !st.cell_mut[*c] {
                st.cell_mut[*c] = true;
                changed = true;
            }
        }
        OpKind::CellLoad(c) => {
            if !st.cell_mut[*c] {
                st.cell_mut[*c] = true;
                changed = true;
            }
        }
        OpKind::Aggregate {
            fields: agg_fields, ..
        } => {
            if let Some((fi, _)) = single_non_zst_field(types, func.values[res].ty) {
                if let Some(&fv) = agg_fields.get(fi as usize) {
                    if !st.vals[fv] {
                        st.vals[fv] = true;
                        changed = true;
                    }
                }
            } else if is_enum_adt(types, func.values[res].ty) {
                for &fv in agg_fields {
                    if !types.is_zst(func.values[fv].ty)
                        && type_may_contain_host_handle(types, func.values[fv].ty, 6)
                        && !st.vals[fv]
                    {
                        st.vals[fv] = true;
                        changed = true;
                    }
                }
            }
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            if variant.is_none()
                && single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                    != Some(*field)
            {
                if st.fields.entry(*base).or_default().insert(*field) {
                    changed = true;
                }
            } else if !st.vals[*base] {
                st.vals[*base] = true;
                changed = true;
            }
        }
        OpKind::Intrinsic { name, args, .. } if is_copy_like_rust_intrinsic(ctx.interns, *name) => {
            if let Some(&a0) = args.first() {
                if !st.vals[a0] {
                    st.vals[a0] = true;
                    changed = true;
                }
            }
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if let Some(intr) = call_host_intrinsic(op, ctx.interns) {
                if is_handle_passthrough_intrinsic(intr) && args.len() == 1 && !st.vals[args[0]] {
                    st.vals[args[0]] = true;
                    changed = true;
                }
            } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                (semantic, callee)
            {
                if is_host_handle_like(types, func.values[res].ty) {
                    if let Some(pset) = ctx
                        .interns
                        .str(*link_name)
                        .and_then(|s| ctx.forwards.get(s))
                    {
                        for &pi in pset {
                            if let Some(&a) = args.get(pi) {
                                if !st.vals[a] {
                                    st.vals[a] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    changed
}

fn step_backward_fields(
    ctx: &MutPropCtx<'_>,
    st: &mut MutPropState<'_>,
    op: &Op,
    res: ValueId,
    rfs: &BTreeSet<u32>,
) -> bool {
    let mut changed = false;
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } | OpKind::Deref(s) => {
            if merge_field_set(st.fields, *s, rfs) {
                changed = true;
            }
        }
        OpKind::BorrowView {
            root: Root::Value(s),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(s),
            path,
            ..
        } if path.is_empty() => {
            if merge_field_set(st.fields, *s, rfs) {
                changed = true;
            }
        }
        OpKind::BorrowView {
            root: Root::Cell(c),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(c),
            path,
            ..
        } if path.is_empty() => {
            if merge_cell_field_set(st.cell_fields, *c, rfs) {
                changed = true;
            }
        }
        OpKind::CellLoad(c) => {
            if merge_cell_field_set(st.cell_fields, *c, rfs) {
                changed = true;
            }
        }
        OpKind::Aggregate {
            variant: 0,
            fields: agg_fields,
            ..
        } if !is_enum_adt(&ctx.interns.types, ctx.func.values[res].ty) => {
            for &fi in rfs {
                if let Some(&fv) = agg_fields.get(fi as usize) {
                    if !st.vals[fv] {
                        st.vals[fv] = true;
                        changed = true;
                    }
                }
            }
        }
        _ => {}
    }
    changed
}

fn propagate_mutable_forward(ctx: &MutPropCtx<'_>, st: &mut MutPropState<'_>) {
    for _ in 0..16 {
        let mut changed = false;
        for (bi, block) in ctx.func.blocks.iter_enumerated() {
            if !ctx.doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    for &arg in &ctx.incoming[p] {
                        if st.vals[arg] && !st.vals[p] {
                            st.vals[p] = true;
                            changed = true;
                        }
                        if let Some(afs) = st.fields.get(&arg).cloned() {
                            if merge_field_set(st.fields, p, &afs) {
                                changed = true;
                            }
                        }
                    }
                }
            }
            for op in block.all_ops() {
                if step_forward_op(ctx, st, op) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

fn step_forward_side_effects(ctx: &MutPropCtx<'_>, st: &mut MutPropState<'_>, op: &Op) -> bool {
    let types = &ctx.interns.types;
    let func = ctx.func;
    let mut changed = false;
    match &op.kind {
        OpKind::CellStore { cell, v } => {
            if st.vals[*v] && !st.cell_mut[*cell] {
                st.cell_mut[*cell] = true;
                changed = true;
            }
            if let Some(vfs) = st.fields.get(v).cloned() {
                if merge_cell_field_set(st.cell_fields, *cell, &vfs) {
                    changed = true;
                }
            }
        }
        OpKind::StoreThrough { ptr, v } => {
            if let Some(&c) = ctx.ptr_to_cell.get(ptr) {
                if st.vals[*v] && !st.cell_mut[c] {
                    st.cell_mut[c] = true;
                    changed = true;
                }
                if let Some(vfs) = st.fields.get(v).cloned() {
                    if merge_cell_field_set(st.cell_fields, c, &vfs) {
                        changed = true;
                    }
                }
            }
        }
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } => {
            if st.vals[*v] || st.fields.contains_key(v) {
                if single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                    == Some(*field)
                    || variant.is_some()
                {
                    if !st.vals[*base] {
                        st.vals[*base] = true;
                        changed = true;
                    }
                } else if st.fields.entry(*base).or_default().insert(*field) {
                    changed = true;
                }
            }
        }
        OpKind::Call { args, .. }
            if args.len() >= 3
                && matches!(
                    call_host_intrinsic(op, ctx.interns),
                    Some(HostIntrinsic::PropSet | HostIntrinsic::SlotSet)
                )
                && st.vals[args[0]]
                && !st.vals[args[2]] =>
        {
            st.vals[args[2]] = true;
            changed = true;
        }
        _ => {}
    }
    changed
}

fn step_forward_op(ctx: &MutPropCtx<'_>, st: &mut MutPropState<'_>, op: &Op) -> bool {
    let types = &ctx.interns.types;
    let func = ctx.func;
    let mut changed = step_forward_side_effects(ctx, st, op);
    let Some(res) = op.result else {
        return changed;
    };
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } | OpKind::Deref(s) => {
            if st.vals[*s] && !st.vals[res] {
                st.vals[res] = true;
                changed = true;
            }
            if let Some(sfs) = st.fields.get(s).cloned() {
                if merge_field_set(st.fields, res, &sfs) {
                    changed = true;
                }
            }
        }
        OpKind::Repeat { v: s, .. }
        | OpKind::SliceView { ptr: s, .. }
        | OpKind::Binary {
            op: BinaryOp::Offset,
            l: s,
            ..
        } => {
            if (st.vals[*s] || st.fields.contains_key(s)) && !st.vals[res] {
                st.vals[res] = true;
                changed = true;
            }
        }
        OpKind::BorrowView {
            root: Root::Value(s),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(s),
            path,
            ..
        } => {
            if st.vals[*s] {
                if !st.vals[res] {
                    st.vals[res] = true;
                    changed = true;
                }
            } else if let Some(fi) = first_multi_field_proj(types, func.values[*s].ty, path) {
                if st.fields.get(s).is_some_and(|sfs| sfs.contains(&fi)) && !st.vals[res] {
                    st.vals[res] = true;
                    changed = true;
                }
            } else if let Some(sfs) = st.fields.get(s).cloned() {
                if merge_field_set(st.fields, res, &sfs) {
                    changed = true;
                }
            }
        }
        OpKind::BorrowView {
            root: Root::Cell(c),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(c),
            path,
            ..
        } => {
            if st.cell_mut[*c] {
                if !st.vals[res] {
                    st.vals[res] = true;
                    changed = true;
                }
            } else if let Some(fi) = first_multi_field_proj(types, func.cells[*c].ty, path) {
                if st.cell_fields.get(c).is_some_and(|cfs| cfs.contains(&fi)) && !st.vals[res] {
                    st.vals[res] = true;
                    changed = true;
                }
            } else if let Some(cfs) = st.cell_fields.get(c).cloned() {
                if merge_field_set(st.fields, res, &cfs) {
                    changed = true;
                }
            }
        }
        OpKind::CellLoad(c) => {
            if st.cell_mut[*c] && !st.vals[res] {
                st.vals[res] = true;
                changed = true;
            }
            if let Some(cfs) = st.cell_fields.get(c).cloned() {
                if merge_field_set(st.fields, res, &cfs) {
                    changed = true;
                }
            }
        }
        OpKind::Aggregate {
            variant,
            fields: agg_fields,
            ..
        } => {
            if let Some((fi, _)) = single_non_zst_field(types, func.values[res].ty) {
                if let Some(&fv) = agg_fields.get(fi as usize) {
                    if st.vals[fv] && !st.vals[res] {
                        st.vals[res] = true;
                        changed = true;
                    }
                    if let Some(ffs) = st.fields.get(&fv).cloned() {
                        if merge_field_set(st.fields, res, &ffs) {
                            changed = true;
                        }
                    }
                }
            } else if *variant == 0
                && !is_enum_adt(types, func.values[res].ty)
                && !matches!(
                    types
                        .get(types.peeled(func.values[res].ty))
                        .map(|d| &d.kind),
                    Some(TypeKind::Array { .. })
                )
            {
                let mut mut_idx = BTreeSet::new();
                for (i, &fv) in agg_fields.iter().enumerate() {
                    if st.vals[fv] || st.fields.contains_key(&fv) {
                        mut_idx.insert(i as u32);
                    }
                }
                if merge_field_set(st.fields, res, &mut_idx) {
                    changed = true;
                }
            } else if agg_fields
                .iter()
                .any(|&fv| st.vals[fv] || st.fields.contains_key(&fv))
                && !st.vals[res]
            {
                st.vals[res] = true;
                changed = true;
            }
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            let is_mut = st.vals[*base]
                || if variant.is_none() {
                    st.fields.get(base).is_some_and(|bfs| bfs.contains(field))
                } else {
                    st.fields.get(base).is_some_and(|bfs| !bfs.is_empty())
                };
            if is_mut && !st.vals[res] {
                st.vals[res] = true;
                changed = true;
            }
        }
        OpKind::Intrinsic { name, args, .. } if is_copy_like_rust_intrinsic(ctx.interns, *name) => {
            if args.first().is_some_and(|&a0| st.vals[a0]) && !st.vals[res] {
                st.vals[res] = true;
                changed = true;
            }
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            let next_mut = if let Some(intr) = call_host_intrinsic(op, ctx.interns) {
                if (is_handle_passthrough_intrinsic(intr) && args.len() == 1)
                    || (matches!(intr, HostIntrinsic::PropGet | HostIntrinsic::SlotGet)
                        && args.len() == 2)
                {
                    st.vals[args[0]]
                } else {
                    false
                }
            } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                (semantic, callee)
            {
                ctx.interns
                    .str(*link_name)
                    .and_then(|s| ctx.forwards.get(s))
                    .is_some_and(|pset| {
                        pset.iter()
                            .any(|&pi| args.get(pi).is_some_and(|&a| st.vals[a]))
                    })
            } else {
                false
            };
            if next_mut && !st.vals[res] {
                st.vals[res] = true;
                changed = true;
            }
        }
        _ => {}
    }
    changed
}
