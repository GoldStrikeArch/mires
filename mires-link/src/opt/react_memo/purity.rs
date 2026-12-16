//! Render-purity and clone-purity whole-program SSA classifiers.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::JsOp;
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use crate::analysis::callgraph;
use crate::analysis::heap::{is_global_vec_ty, is_vec_len_field, HeapPlan};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Func, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference,
    HostPayload, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{AdtKind, RepresentationCandidate, TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};

use super::callbacks::{unique_block_param_arg, unique_cell_store_val};
use super::common::*;
use super::zero_copy::{
    extract_cell_aggregate_field_writes, match_inline_vec_clone_cell, CellAggregateFieldWrites,
};

pub(super) struct LocalPurityInfo {
    pub(super) callees: Vec<JsName>,
    pub(super) nontrivial: bool,
    pub(super) takes_mut_input: bool,
}

pub(super) fn is_mut_std_return(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecAsMutSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::VecIndexMut
            | StandardOperation::VecRangeIndexMut
            | StandardOperation::VecPushMut
            | StandardOperation::NativeVecPushMut
            | StandardOperation::VecIterMut
            | StandardOperation::BTreeMapGetMut
    )
}

/// Checks whether a single function body satisfies render-purity / arg-local-mutability locally
/// (no hooks, no static writes, no `HostBox` mutations, no writes outside frame-local storage or
/// the function's own `&mut`/`*mut` parameters, no mutating JS host ops on non-local objects).
///
/// Diverging cold paths (blocks that cannot reach any `RTerm::Return`, such as panic/expect/OOM
/// arms) are skipped: if a call diverges on invalid input it never caches a result, and on valid
/// inputs deterministic returning executions never enter those blocks.
#[expect(
    clippy::too_many_lines,
    reason = "local provenance propagation and exhaustive fail-closed purity audit over JIR-R ops"
)]
pub(super) fn check_local_render_pure(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> Option<LocalPurityInfo> {
    let types = &interns.types;
    let reach_ret = can_reach_return(func);
    if !reach_ret[0] {
        return None;
    }

    let takes_mut_input = func
        .params()
        .iter()
        .any(|&p| contains_mut_ref_or_mut_ptr(types, func.values[p].ty, 3));

    // Track frame-local objects/pointers, owned by-value parameters, `&mut`/`*mut`
    // parameter-derived pointers, and static pointers across ops, cells, and block-param edges.
    let n_vals = func.values.len();
    let n_cells = func.cells.len();
    let mut is_local_ptr: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut is_local_obj: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut is_owned_param: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut is_mut_param_ptr: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut is_static_ptr: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut cell_local_ptr: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut cell_mut_param: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut cell_static: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);

    for &p in func.params() {
        let p_ty = func.values[p].ty;
        if contains_mut_ref_or_mut_ptr(types, p_ty, 3) {
            is_mut_param_ptr[p] = true;
        } else if !is_any_ref_or_ptr(types, p_ty) && !is_host_handle_like(types, p_ty) {
            is_owned_param[p] = true;
        }
    }

    for _ in 0..16 {
        let mut changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::CellStore { cell, v: value } = &op.kind {
                    if is_local_ptr[*value] && !cell_local_ptr[*cell] {
                        cell_local_ptr[*cell] = true;
                        changed = true;
                    }
                    if is_mut_param_ptr[*value] && !cell_mut_param[*cell] {
                        cell_mut_param[*cell] = true;
                        changed = true;
                    }
                    if is_static_ptr[*value] && !cell_static[*cell] {
                        cell_static[*cell] = true;
                        changed = true;
                    }
                }
                let Some(res) = op.result else { continue };
                match &op.kind {
                    OpKind::Const(
                        ConstTree::Global {
                            target: GlobalReference::Static(_),
                            ..
                        }
                        | ConstTree::StaticField { .. }
                        | ConstTree::StaticSlice { .. },
                    ) => {
                        if !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        if !is_local_obj[res] {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if fields.iter().any(|&f| is_mut_param_ptr[f]) && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if fields.iter().any(|&f| is_static_ptr[f]) && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if fields.iter().any(|&f| is_local_ptr[f]) && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Const(_) | OpKind::Repeat { .. } => {
                        if !is_local_obj[res] {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        if !is_local_obj[res] && !is_any_ref_or_ptr(types, func.values[res].ty) {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if cell_local_ptr[*cell] && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if cell_mut_param[*cell] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if cell_static[*cell] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(_),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(_),
                        ..
                    } => {
                        if !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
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
                    } => {
                        if is_static_ptr[*v] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        let owned_param_local =
                            is_owned_param[*v] && !path.iter().any(|p| matches!(p, Proj::Deref));
                        if (is_local_obj[*v] || is_local_ptr[*v] || owned_param_local)
                            && !is_local_ptr[res]
                        {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*v] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Copy(s) | OpKind::Move(s) => {
                        if is_static_ptr[*s] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if is_local_ptr[*s] && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*s] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if is_local_obj[*s] && !is_local_obj[res] {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if is_owned_param[*s] && !is_owned_param[res] {
                            is_owned_param[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: s,
                        ..
                    }
                    | OpKind::SliceView { ptr: s, .. } => {
                        if is_static_ptr[*s] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if is_local_ptr[*s] && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*s] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        if let Some(iname) = interns.str(*name) {
                            if matches!(iname, "offset" | "arith_offset") {
                                if let Some(&s) = args.first() {
                                    if is_static_ptr[s] && !is_static_ptr[res] {
                                        is_static_ptr[res] = true;
                                        changed = true;
                                    }
                                    if is_local_ptr[s] && !is_local_ptr[res] {
                                        is_local_ptr[res] = true;
                                        changed = true;
                                    }
                                    if is_mut_param_ptr[s] && !is_mut_param_ptr[res] {
                                        is_mut_param_ptr[res] = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Cast { v: s, .. } => {
                        if is_static_ptr[*s] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if is_local_ptr[*s] && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*s] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if is_local_obj[*s] && !is_local_obj[res] {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        let res_ty = func.values[res].ty;
                        let single_field_match =
                            super::common::single_non_zst_field(types, func.values[*base].ty)
                                .map(|(f, _)| f)
                                == Some(*field);
                        if (is_local_obj[*base] || is_owned_param[*base])
                            && !is_any_ref_or_ptr(types, func.values[*base].ty)
                            && !is_local_obj[res]
                            && !is_any_ref_or_ptr(types, res_ty)
                            && (single_field_match || !is_host_handle_like(types, res_ty))
                        {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if is_static_ptr[*base]
                            && is_any_ref_or_ptr(types, res_ty)
                            && !is_static_ptr[res]
                        {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*base]
                            && (contains_mut_ref_or_mut_ptr(types, res_ty, 2)
                                || is_any_ref_or_ptr(types, res_ty))
                            && !is_mut_param_ptr[res]
                        {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if (is_local_obj[*base] || is_local_ptr[*base] || is_owned_param[*base])
                            && (contains_mut_ref_or_mut_ptr(types, res_ty, 2)
                                || is_any_ref_or_ptr(types, res_ty))
                            && !is_local_ptr[res]
                        {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Field { base, .. } | OpKind::Deref(base) => {
                        let res_ty = func.values[res].ty;
                        let is_deref = matches!(op.kind, OpKind::Deref(_));
                        if !is_local_obj[res]
                            && !is_any_ref_or_ptr(types, res_ty)
                            && !is_host_handle_like(types, res_ty)
                            && ((is_deref && is_local_ptr[*base])
                                || (!is_deref
                                    && (is_local_obj[*base] || is_owned_param[*base])
                                    && !is_any_ref_or_ptr(types, func.values[*base].ty)))
                        {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if is_static_ptr[*base]
                            && is_any_ref_or_ptr(types, res_ty)
                            && !is_static_ptr[res]
                        {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*base]
                            && (contains_mut_ref_or_mut_ptr(types, res_ty, 2)
                                || is_any_ref_or_ptr(types, res_ty))
                            && !is_mut_param_ptr[res]
                        {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if (is_local_obj[*base] || is_local_ptr[*base] || is_owned_param[*base])
                            && (contains_mut_ref_or_mut_ptr(types, res_ty, 2)
                                || is_any_ref_or_ptr(types, res_ty))
                            && !is_local_ptr[res]
                        {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Call { args, semantic, .. } => {
                        if !is_local_obj[res]
                            && (matches!(
                                call_host_intrinsic(op, interns),
                                Some(HostIntrinsic::ObjLit | HostIntrinsic::ArrLit)
                            ) || !is_any_ref_or_ptr(types, func.values[res].ty))
                        {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if matches!(semantic, CallSemantic::GlobalAllocator) && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if let CallSemantic::Standard(std_op) = semantic {
                            if is_mut_std_return(*std_op) {
                                if let Some(&recv) = args.first() {
                                    if (is_local_ptr[recv]
                                        || is_local_obj[recv]
                                        || is_owned_param[recv])
                                        && !is_local_ptr[res]
                                    {
                                        is_local_ptr[res] = true;
                                        changed = true;
                                    }
                                    if is_mut_param_ptr[recv] && !is_mut_param_ptr[res] {
                                        is_mut_param_ptr[res] = true;
                                        changed = true;
                                    }
                                    if is_static_ptr[recv] && !is_static_ptr[res] {
                                        is_static_ptr[res] = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            block.term.for_each_target(|target| {
                let target_params = &func.blocks[target.block].params;
                for (&arg, &param) in target.args.iter().zip(target_params.iter()) {
                    if is_local_ptr[arg] && !is_local_ptr[param] {
                        is_local_ptr[param] = true;
                        changed = true;
                    }
                    if is_local_obj[arg] && !is_local_obj[param] {
                        is_local_obj[param] = true;
                        changed = true;
                    }
                    if is_owned_param[arg] && !is_owned_param[param] {
                        is_owned_param[param] = true;
                        changed = true;
                    }
                    if is_mut_param_ptr[arg] && !is_mut_param_ptr[param] {
                        is_mut_param_ptr[param] = true;
                        changed = true;
                    }
                    if is_static_ptr[arg] && !is_static_ptr[param] {
                        is_static_ptr[param] = true;
                        changed = true;
                    }
                }
            });
        }
        if !changed {
            break;
        }
    }

    let mut direct_callees: Vec<JsName> = Vec::new();
    let mut nontrivial = false;
    let mut real_ops = 0usize;

    for (bi, block) in func.blocks.iter_enumerated() {
        if !reach_ret[bi.0 as usize] {
            continue;
        }
        if matches!(block.term, RTerm::Switch { .. }) {
            nontrivial = true;
        }
        for op in block.all_ops() {
            if !matches!(
                op.kind,
                OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Field { .. }
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
            ) {
                real_ops += 1;
                if real_ops >= 8 {
                    nontrivial = true;
                }
            }
            match &op.kind {
                OpKind::StoreThrough { ptr, .. } => {
                    if is_static_ptr[*ptr] || (!is_local_ptr[*ptr] && !is_mut_param_ptr[*ptr]) {
                        return None;
                    }
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    if !is_local_obj[*base] && !is_mut_param_ptr[*base] && !is_owned_param[*base] {
                        return None;
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let iname = interns.str(*name)?;
                    if iname.starts_with("atomic_store")
                        || iname.starts_with("atomic_xchg")
                        || iname.starts_with("atomic_cxchg")
                        || iname.starts_with("atomic_xadd")
                        || iname.starts_with("atomic_xsub")
                        || iname.starts_with("atomic_and")
                        || iname.starts_with("atomic_or")
                        || iname.starts_with("atomic_xor")
                        || iname.starts_with("atomic_max")
                        || iname.starts_with("atomic_min")
                        || iname.starts_with("volatile_store")
                    {
                        return None;
                    }
                    if args.iter().any(|&a| is_static_ptr[a]) && !iname.starts_with("atomic_load") {
                        return None;
                    }
                }
                OpKind::Host { .. } => return None,
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intrinsic) = call_host_intrinsic(op, interns) {
                        if intrinsic.is_async_driver() {
                            return None;
                        }
                        match intrinsic {
                            HostIntrinsic::BoxMut
                            | HostIntrinsic::BoxTake
                            | HostIntrinsic::BoxDrop
                            | HostIntrinsic::Throw
                            | HostIntrinsic::Invoke
                            | HostIntrinsic::Construct => return None,
                            HostIntrinsic::PropSet | HostIntrinsic::SlotSet => {
                                if !args.first().is_some_and(|&a| is_local_obj[a]) {
                                    return None;
                                }
                            }
                            HostIntrinsic::BoxNew
                            | HostIntrinsic::Callback0
                            | HostIntrinsic::Callback1
                            | HostIntrinsic::Callback2
                            | HostIntrinsic::Callback3
                            | HostIntrinsic::Callback4 => {
                                nontrivial = true;
                            }
                            HostIntrinsic::BoxRef => {
                                nontrivial = true;
                                let clos_arg = *args.get(1)?;
                                if contains_mut_ref_or_mut_ptr(types, func.values[clos_arg].ty, 3)
                                    && (is_static_ptr[clos_arg]
                                        || (!is_local_ptr[clos_arg]
                                            && !is_mut_param_ptr[clos_arg]
                                            && !is_local_obj[clos_arg]))
                                {
                                    return None;
                                }
                                let clos_fn = resolve_closure_fn_name(
                                    func.values[clos_arg].ty,
                                    interns,
                                    items,
                                )?;
                                direct_callees.push(clos_fn);
                            }
                            _ => {}
                        }
                        continue;
                    }
                    if let Some(HostPayload::Extern(_)) = semantic.host_payload() {
                        let desc = decode_extern_desc(op, interns)?;
                        if is_direct_react_hook_call(op, interns)
                            || is_memo_cache_alloc(op, interns).is_some()
                        {
                            return None;
                        }
                        if matches!(desc.op, JsOp::Set { .. } | JsOp::IndexSet { .. }) {
                            return None;
                        }
                        nontrivial = true;
                        continue;
                    }
                    if matches!(semantic.host_payload(), Some(HostPayload::Block(_))) {
                        return None;
                    }
                    if matches!(semantic, CallSemantic::GlobalAllocator) {
                        nontrivial = true;
                        continue;
                    }
                    // Verify every `&mut`/`*mut` argument passed to any Rust or stdlib call is
                    // strictly frame-local or derived from our own `&mut` parameter (never a
                    // static or unknown pointer).
                    for &arg in args {
                        if contains_mut_ref_or_mut_ptr(types, func.values[arg].ty, 3)
                            && (is_static_ptr[arg]
                                || (!is_local_ptr[arg] && !is_mut_param_ptr[arg]))
                        {
                            return None;
                        }
                    }
                    if let CallSemantic::Standard(std_op) = semantic {
                        nontrivial = true;
                        // All `StandardOperation`s operate purely on their arguments / allocator
                        // (never mutating statics or external JS state), except arbitrary
                        // formatting (`FormatArgsToString`/`StringFmtWriteFmt`) which may invoke
                        // user `Display` impls. When every `FormatArgumentNew*` in this function
                        // formats only primitives / `&str` / `String`, no user `Display` impl can
                        // run.
                        if !matches!(
                            std_op,
                            StandardOperation::FormatArgsToString
                                | StandardOperation::StringFmtWriteFmt
                        ) || func_only_formats_primitive_display(func, types)
                        {
                            continue;
                        }
                        if let RCallee::Direct { link_name, .. } = callee {
                            if let Some(cname) = interns.str(*link_name) {
                                if funcs.contains_key(cname) {
                                    direct_callees.push(JsName::new(cname.to_owned()));
                                }
                                continue;
                            }
                        }
                        continue;
                    }
                    match callee {
                        RCallee::Nop => {}
                        RCallee::Direct { link_name, .. } => {
                            let cname = interns.str(*link_name)?;
                            direct_callees.push(JsName::new(cname.to_owned()));
                        }
                        RCallee::Indirect { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Foreign { .. }
                        | RCallee::Runtime { .. } => return None,
                    }
                }
                _ => {}
            }
        }
    }

    Some(LocalPurityInfo {
        callees: direct_callees,
        nontrivial,
        takes_mut_input,
    })
}

/// Returns `true` if every `FormatArgumentNew*` op in `func` formats only built-in primitive /
/// `&str` / `String` types (never an arbitrary user `Display` impl that could have side effects).
fn func_only_formats_primitive_display(func: &Func, types: &TypeTable) -> bool {
    let mut saw_fmt_arg = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                args,
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::FormatArgumentNewDisplay
                        | StandardOperation::FormatArgumentNewLowerHex
                        | StandardOperation::FormatArgumentNewUpperHex,
                    ),
                ..
            } = &op.kind
            {
                saw_fmt_arg = true;
                let Some(&arg0) = args.first() else {
                    return false;
                };
                if !is_builtin_display_ref(types, func.values[arg0].ty) {
                    return false;
                }
            }
        }
    }
    saw_fmt_arg
}

fn is_builtin_display_ref(types: &TypeTable, mut ty: TypeId) -> bool {
    for _ in 0..4 {
        let peeled = types.peeled(ty);
        let Some(desc) = types.get(peeled) else {
            return false;
        };
        if desc.candidate() == RepresentationCandidate::String {
            return true;
        }
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str => return true,
            TypeKind::Reference { pointee, .. } => {
                ty = *pointee;
            }
            _ => return false,
        }
    }
    false
}

/// Checks whether a function body is strictly clone-pure locally: no hooks, no extern/block JS
/// calls, no mutating/allocating host intrinsics, no static writes, no atomics/volatile stores,
/// no writes outside frame-local storage or `&mut` parameters, and no indirect/foreign calls.
/// Returns all direct callee names that must transitively satisfy clone-purity (including
/// `StandardOperation::VecClone` / `SliceToVec` / `BTreeMapClone` direct callees when present in
/// `funcs` so custom element `Clone` impls are always audited).
#[expect(
    clippy::too_many_lines,
    reason = "local provenance fixpoint and exhaustive fail-closed clone-purity audit over JIR-R ops"
)]
pub(super) fn check_local_clone_pure(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> Option<Vec<JsName>> {
    let types = &interns.types;
    let reach_ret = can_reach_return(func);
    if !reach_ret[0] {
        return None;
    }

    let n_vals = func.values.len();
    let n_cells = func.cells.len();
    let mut is_local_ptr: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut is_local_obj: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut is_owned_param: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut is_mut_param_ptr: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut is_static_ptr: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut cell_local_ptr: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut cell_mut_param: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut cell_static: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);

    for &p in func.params() {
        let p_ty = func.values[p].ty;
        if contains_mut_ref_or_mut_ptr(types, p_ty, 3) {
            is_mut_param_ptr[p] = true;
        } else if !is_any_ref_or_ptr(types, p_ty) && !is_host_handle_like(types, p_ty) {
            is_owned_param[p] = true;
        }
    }

    for _ in 0..16 {
        let mut changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::CellStore { cell, v: value } = &op.kind {
                    if is_local_ptr[*value] && !cell_local_ptr[*cell] {
                        cell_local_ptr[*cell] = true;
                        changed = true;
                    }
                    if is_mut_param_ptr[*value] && !cell_mut_param[*cell] {
                        cell_mut_param[*cell] = true;
                        changed = true;
                    }
                    if is_static_ptr[*value] && !cell_static[*cell] {
                        cell_static[*cell] = true;
                        changed = true;
                    }
                }
                let Some(res) = op.result else { continue };
                match &op.kind {
                    OpKind::Const(
                        ConstTree::Global {
                            target: GlobalReference::Static(_),
                            ..
                        }
                        | ConstTree::StaticField { .. }
                        | ConstTree::StaticSlice { .. },
                    ) => {
                        if !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        if !is_local_obj[res] {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if fields.iter().any(|&f| is_mut_param_ptr[f]) && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if fields.iter().any(|&f| is_static_ptr[f]) && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if fields.iter().any(|&f| is_local_ptr[f]) && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Const(_) | OpKind::Repeat { .. } => {
                        if !is_local_obj[res] {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        if !is_local_obj[res] && !is_any_ref_or_ptr(types, func.values[res].ty) {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if cell_local_ptr[*cell] && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if cell_mut_param[*cell] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if cell_static[*cell] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(_),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(_),
                        ..
                    } => {
                        if !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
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
                    } => {
                        if is_static_ptr[*v] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        let owned_param_local =
                            is_owned_param[*v] && !path.iter().any(|p| matches!(p, Proj::Deref));
                        if (is_local_obj[*v] || is_local_ptr[*v] || owned_param_local)
                            && !is_local_ptr[res]
                        {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*v] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Copy(s) | OpKind::Move(s) => {
                        if is_static_ptr[*s] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if is_local_ptr[*s] && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*s] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if is_local_obj[*s] && !is_local_obj[res] {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if is_owned_param[*s] && !is_owned_param[res] {
                            is_owned_param[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Cast { v: s, .. } => {
                        if is_static_ptr[*s] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if is_local_ptr[*s] && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*s] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if is_local_obj[*s] && !is_local_obj[res] {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: s,
                        ..
                    }
                    | OpKind::SliceView { ptr: s, .. } => {
                        if is_static_ptr[*s] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if is_local_ptr[*s] && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*s] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        let res_ty = func.values[res].ty;
                        if is_local_obj[*base]
                            && !is_local_obj[res]
                            && !is_any_ref_or_ptr(types, res_ty)
                            && super::common::single_non_zst_field(types, func.values[*base].ty)
                                .map(|(f, _)| f)
                                == Some(*field)
                        {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if is_static_ptr[*base]
                            && is_any_ref_or_ptr(types, res_ty)
                            && !is_static_ptr[res]
                        {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*base]
                            && (contains_mut_ref_or_mut_ptr(types, res_ty, 2)
                                || is_any_ref_or_ptr(types, res_ty))
                            && !is_mut_param_ptr[res]
                        {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if (is_local_obj[*base] || is_local_ptr[*base])
                            && (contains_mut_ref_or_mut_ptr(types, res_ty, 2)
                                || is_any_ref_or_ptr(types, res_ty))
                            && !is_local_ptr[res]
                        {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Field { base, .. } | OpKind::Deref(base) => {
                        let res_ty = func.values[res].ty;
                        if is_static_ptr[*base]
                            && is_any_ref_or_ptr(types, res_ty)
                            && !is_static_ptr[res]
                        {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*base]
                            && (contains_mut_ref_or_mut_ptr(types, res_ty, 2)
                                || is_any_ref_or_ptr(types, res_ty))
                            && !is_mut_param_ptr[res]
                        {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if (is_local_obj[*base] || is_local_ptr[*base])
                            && (contains_mut_ref_or_mut_ptr(types, res_ty, 2)
                                || is_any_ref_or_ptr(types, res_ty))
                            && !is_local_ptr[res]
                        {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Call { args, semantic, .. } => {
                        if !is_local_obj[res] && !is_any_ref_or_ptr(types, func.values[res].ty) {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if (matches!(semantic, CallSemantic::GlobalAllocator)
                            || matches!(
                                semantic,
                                CallSemantic::Standard(
                                    StandardOperation::TypedAlloc | StandardOperation::TypedRealloc,
                                )
                            ))
                            && !is_local_ptr[res]
                        {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if let CallSemantic::Standard(std_op) = semantic {
                            if is_mut_std_return(*std_op) {
                                if let Some(&recv) = args.first() {
                                    if is_local_ptr[recv] && !is_local_ptr[res] {
                                        is_local_ptr[res] = true;
                                        changed = true;
                                    }
                                    if is_mut_param_ptr[recv] && !is_mut_param_ptr[res] {
                                        is_mut_param_ptr[res] = true;
                                        changed = true;
                                    }
                                    if is_static_ptr[recv] && !is_static_ptr[res] {
                                        is_static_ptr[res] = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            block.term.for_each_target(|target| {
                let target_params = &func.blocks[target.block].params;
                for (&arg, &param) in target.args.iter().zip(target_params.iter()) {
                    if is_local_ptr[arg] && !is_local_ptr[param] {
                        is_local_ptr[param] = true;
                        changed = true;
                    }
                    if is_local_obj[arg] && !is_local_obj[param] {
                        is_local_obj[param] = true;
                        changed = true;
                    }
                    if is_owned_param[arg] && !is_owned_param[param] {
                        is_owned_param[param] = true;
                        changed = true;
                    }
                    if is_mut_param_ptr[arg] && !is_mut_param_ptr[param] {
                        is_mut_param_ptr[param] = true;
                        changed = true;
                    }
                    if is_static_ptr[arg] && !is_static_ptr[param] {
                        is_static_ptr[param] = true;
                        changed = true;
                    }
                }
            });
        }
        if !changed {
            break;
        }
    }

    let mut direct_callees: Vec<JsName> = Vec::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        if !reach_ret[bi.0 as usize] {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::StoreThrough { ptr, .. } => {
                    if is_static_ptr[*ptr] || (!is_local_ptr[*ptr] && !is_mut_param_ptr[*ptr]) {
                        return None;
                    }
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    if !is_local_obj[*base] && !is_mut_param_ptr[*base] && !is_owned_param[*base] {
                        return None;
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let iname = interns.str(*name)?;
                    if iname.starts_with("atomic_")
                        || iname.starts_with("volatile_")
                        || iname == "nontemporal_store"
                    {
                        return None;
                    }
                    match iname {
                        "copy_nonoverlapping" | "copy" => {
                            if args.len() < 3
                                || is_static_ptr[args[1]]
                                || (!is_local_ptr[args[1]] && !is_mut_param_ptr[args[1]])
                            {
                                return None;
                            }
                        }
                        "write_bytes" | "write_via_move" => {
                            if args.is_empty()
                                || is_static_ptr[args[0]]
                                || (!is_local_ptr[args[0]] && !is_mut_param_ptr[args[0]])
                            {
                                return None;
                            }
                        }
                        _ => {
                            if args.iter().any(|&a| is_static_ptr[a]) {
                                return None;
                            }
                        }
                    }
                }
                OpKind::Host { .. } => return None,
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        if !matches!(
                            intr,
                            HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::StrictEq
                                | HostIntrinsic::IsUndefined
                                | HostIntrinsic::IsNull
                        ) {
                            return None;
                        }
                        continue;
                    }
                    if semantic.host_payload().is_some() {
                        return None;
                    }
                    if matches!(semantic, CallSemantic::GlobalAllocator) {
                        continue;
                    }
                    for &arg in args {
                        if contains_mut_ref_or_mut_ptr(types, func.values[arg].ty, 3)
                            && (is_static_ptr[arg]
                                || (!is_local_ptr[arg] && !is_mut_param_ptr[arg]))
                        {
                            return None;
                        }
                    }
                    if let CallSemantic::Standard(std_op) = semantic {
                        if matches!(
                            std_op,
                            StandardOperation::FormatArgsToString
                                | StandardOperation::StringFmtWriteFmt
                        ) {
                            return None;
                        }
                        if matches!(
                            std_op,
                            StandardOperation::VecClone
                                | StandardOperation::SliceToVec
                                | StandardOperation::BTreeMapClone
                        ) {
                            if let RCallee::Direct { link_name, .. } = callee {
                                if let Some(cname) = interns.str(*link_name) {
                                    if funcs.contains_key(cname) {
                                        direct_callees.push(JsName::new(cname.to_owned()));
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    match callee {
                        RCallee::Nop => {}
                        RCallee::Direct { link_name, .. } => {
                            let cname = interns.str(*link_name)?;
                            direct_callees.push(JsName::new(cname.to_owned()));
                        }
                        RCallee::Indirect { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Foreign { .. }
                        | RCallee::Runtime { .. } => return None,
                    }
                }
                _ => {}
            }
        }
    }

    Some(direct_callees)
}

/// Checks whether a `Vec` or `String` clone function (already proven `clone_pure`) never applies
/// value-mutating arithmetic (`Binary`/`Unary` other than pointer offsets/comparisons/metadata) to
/// elements loaded from `src_ref`, and never synthesizes constant non-ZST element fields.
#[expect(
    clippy::too_many_lines,
    reason = "element-taint propagation over Vec/String clone bodies to reject non-identity custom element clones"
)]
pub(super) fn is_identity_vec_or_str_clone_body(
    func: &Func,
    interns: &Interns,
    src_ref: ValueId,
    ret_ty: TypeId,
) -> bool {
    let types = &interns.types;
    let elem_ty = match types.get(types.peeled(ret_ty)).map(|d| &d.kind) {
        Some(TypeKind::Adt { args, .. }) if is_global_vec_ty(types, ret_ty) => {
            args.first().copied()
        }
        _ => None,
    };

    let n_vals = func.values.len();
    let n_cells = func.cells.len();
    let mut ptr_from_src: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut elem_tainted: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut cell_ptr: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut cell_elem: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    ptr_from_src[src_ref] = true;

    for _ in 0..16 {
        let mut changed = false;
        for blk in &func.blocks {
            for op in blk.all_ops() {
                if let OpKind::CellStore { cell, v } = &op.kind {
                    if ptr_from_src[*v] && !cell_ptr[*cell] {
                        cell_ptr[*cell] = true;
                        changed = true;
                    }
                    if elem_tainted[*v] && !cell_elem[*cell] {
                        cell_elem[*cell] = true;
                        changed = true;
                    }
                }
                let Some(res) = op.result else { continue };
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => {
                        if ptr_from_src[*s] && !ptr_from_src[res] {
                            ptr_from_src[res] = true;
                            changed = true;
                        }
                        if elem_tainted[*s] && !elem_tainted[res] {
                            elem_tainted[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::CellLoad(c) => {
                        if cell_ptr[*c] && !ptr_from_src[res] {
                            ptr_from_src[res] = true;
                            changed = true;
                        }
                        if cell_elem[*c] && !elem_tainted[res] {
                            elem_tainted[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    }
                    | OpKind::SliceView { ptr: l, .. } => {
                        if ptr_from_src[*l] && !ptr_from_src[res] {
                            ptr_from_src[res] = true;
                            changed = true;
                        }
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
                    } => {
                        let projects_len = path.iter().any(|p| {
                            matches!(p, Proj::Field { field, .. }
                                if is_vec_len_field(types, interns, func.values[*v].ty, *field))
                        });
                        if !projects_len && ptr_from_src[*v] && !ptr_from_src[res] {
                            ptr_from_src[res] = true;
                            changed = true;
                        }
                        if elem_tainted[*v] && !elem_tainted[res] {
                            elem_tainted[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => {
                        if cell_ptr[*c] && !ptr_from_src[res] {
                            ptr_from_src[res] = true;
                            changed = true;
                        }
                        if cell_elem[*c] && !elem_tainted[res] {
                            elem_tainted[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Field { base, field, .. } => {
                        let base_ty = func.values[*base].ty;
                        if ptr_from_src[*base]
                            && !is_vec_len_field(types, interns, base_ty, *field)
                            && !ptr_from_src[res]
                        {
                            ptr_from_src[res] = true;
                            changed = true;
                        }
                        if elem_tainted[*base] && !elem_tainted[res] {
                            elem_tainted[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Deref(p) => {
                        if elem_tainted[*p] && !elem_tainted[res] {
                            elem_tainted[res] = true;
                            changed = true;
                        } else if ptr_from_src[*p] {
                            let res_ty = func.values[res].ty;
                            if res_ty == ret_ty
                                || types
                                    .get(types.peeled(res_ty))
                                    .is_some_and(|d| d.candidate() == RepresentationCandidate::Vec)
                            {
                                if !ptr_from_src[res] {
                                    ptr_from_src[res] = true;
                                    changed = true;
                                }
                            } else if !elem_tainted[res] {
                                elem_tainted[res] = true;
                                changed = true;
                            }
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        if fields.iter().any(|&f| elem_tainted[f]) && !elem_tainted[res] {
                            elem_tainted[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        if let Some(iname) = interns.str(*name) {
                            if matches!(iname, "offset" | "arith_offset")
                                && args.first().is_some_and(|&a| ptr_from_src[a])
                                && !ptr_from_src[res]
                            {
                                ptr_from_src[res] = true;
                                changed = true;
                            } else if iname == "read_via_copy"
                                && args.first().is_some_and(|&a| ptr_from_src[a])
                                && !elem_tainted[res]
                            {
                                elem_tainted[res] = true;
                                changed = true;
                            }
                        }
                    }
                    OpKind::Call { args, semantic, .. } => {
                        if let CallSemantic::Standard(std_op) = semantic {
                            if matches!(
                                std_op,
                                StandardOperation::VecAsSlice
                                    | StandardOperation::NativeVecAsSlice
                                    | StandardOperation::NativeVecAsPtr
                                    | StandardOperation::StringAsStr
                                    | StandardOperation::NativeStrAsStr
                            ) && args.first().is_some_and(|&a| ptr_from_src[a])
                                && !ptr_from_src[res]
                            {
                                ptr_from_src[res] = true;
                                changed = true;
                            } else if matches!(
                                std_op,
                                StandardOperation::NativeStrFromStr
                                    | StandardOperation::VecClone
                                    | StandardOperation::SliceToVec
                            ) && args
                                .first()
                                .is_some_and(|&a| elem_tainted[a] || ptr_from_src[a])
                                && !elem_tainted[res]
                            {
                                elem_tainted[res] = true;
                                changed = true;
                            }
                        } else if args.iter().any(|&a| elem_tainted[a]) && !elem_tainted[res] {
                            elem_tainted[res] = true;
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
            blk.term.for_each_target(|t| {
                let tparams = &func.blocks[t.block].params;
                for (&arg, &param) in t.args.iter().zip(tparams.iter()) {
                    if ptr_from_src[arg] && !ptr_from_src[param] {
                        ptr_from_src[param] = true;
                        changed = true;
                    }
                    if elem_tainted[arg] && !elem_tainted[param] {
                        elem_tainted[param] = true;
                        changed = true;
                    }
                }
            });
        }
        if !changed {
            break;
        }
    }

    let reach_ret = can_reach_return(func);
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !reach_ret[bi.0 as usize] {
            continue;
        }
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::Binary { op: bop, l, r, .. } => {
                    if !matches!(
                        bop,
                        BinaryOp::Offset
                            | BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                    ) && (elem_tainted[*l] || elem_tainted[*r])
                    {
                        return false;
                    }
                }
                OpKind::Unary { op: uop, v, .. } => {
                    if !matches!(uop, UnaryOp::PtrMetadata) && elem_tainted[*v] {
                        return false;
                    }
                }
                OpKind::Aggregate { ty, fields, .. }
                    if Some(*ty) == elem_ty
                        && fields
                            .iter()
                            .any(|&f| !types.is_zst(func.values[f].ty) && !elem_tainted[f]) =>
                {
                    return false;
                }
                _ => {}
            }
        }
    }
    true
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct FieldStep {
    pub(super) variant: Option<u32>,
    pub(super) field: u32,
}

/// Checks whether `val` traces to a reference/pointer/value reading `root_ref` along exact
/// `expected_steps` (`Deref(root_ref).step0.step1...`).
pub(super) fn value_matches_root_path(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut v: ValueId,
    root_ref: ValueId,
    expected_steps: &[FieldStep],
    want_ref: bool,
) -> bool {
    let types = &interns.types;
    let mut collected: Vec<FieldStep> = Vec::new();
    let mut saw_deref = false;
    let mut current_is_ref = want_ref;

    for _ in 0..24 {
        if v == root_ref {
            collected.reverse();
            return (!want_ref || !saw_deref || current_is_ref)
                && collected.as_slice() == expected_steps;
        }
        let Some((bi, oi)) = du.defs[v] else {
            if let Some(arg) = unique_block_param_arg(func, v) {
                v = arg;
                continue;
            }
            return false;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                ..
            } => v = *s,
            OpKind::CellLoad(c) => {
                let Some(sv) = unique_cell_store_val(func, *c) else {
                    return false;
                };
                v = sv;
            }
            OpKind::Call { args, .. }
                if matches!(
                    call_host_intrinsic(op, interns),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) && args.len() == 1 =>
            {
                v = args[0];
            }
            OpKind::Deref(p) => {
                saw_deref = true;
                current_is_ref = false;
                v = *p;
            }
            OpKind::Aggregate { fields, .. } => {
                let Some((sf, fty)) = single_non_zst_field(types, func.values[v].ty) else {
                    return false;
                };
                if !is_any_ref_or_ptr(types, fty) {
                    return false;
                }
                let Some(&inner) = fields.get(sf as usize) else {
                    return false;
                };
                v = inner;
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let unwrap_ref_tuple = single_non_zst_field(types, func.values[*base].ty)
                    .is_some_and(|(sf, fty)| {
                        sf == *field
                            && variant.is_none()
                            && (expected_steps.is_empty() || is_any_ref_or_ptr(types, fty))
                    });
                if unwrap_ref_tuple {
                    v = *base;
                } else {
                    collected.push(FieldStep {
                        variant: *variant,
                        field: *field,
                    });
                    v = *base;
                }
            }
            OpKind::BorrowView {
                root,
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root,
                path,
                mutable: false,
            } => {
                let mut cur_variant: Option<u32> = None;
                let mut step_buf: Vec<FieldStep> = Vec::new();
                for p in path {
                    match *p {
                        Proj::Deref => {
                            saw_deref = true;
                            cur_variant = None;
                        }
                        Proj::Downcast { variant } => cur_variant = Some(variant),
                        Proj::Field { field, .. } => {
                            step_buf.push(FieldStep {
                                variant: cur_variant.take(),
                                field,
                            });
                        }
                        Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                            return false;
                        }
                    }
                }
                for s in step_buf.into_iter().rev() {
                    collected.push(s);
                }
                match *root {
                    Root::Value(rv) => v = rv,
                    Root::Cell(c) => {
                        let Some(sv) = unique_cell_store_val(func, c) else {
                            return false;
                        };
                        v = sv;
                    }
                }
            }
            _ => return false,
        }
    }
    false
}

/// Verifies that `expr` in a `clone_pure` function body constructs an exact structural identity
/// clone of `*root_ref` at `steps` (never fabricating non-ZST constants, doing arithmetic on
/// fields, or swapping fields/variants).
#[expect(
    clippy::too_many_arguments,
    reason = "recursive structural-identity clone verifier over JIR-R expressions"
)]
pub(super) fn expr_clones_from_root(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: &HeapPlan,
    identity_clone_fns: &BTreeSet<JsName>,
    expr: ValueId,
    root_ref: ValueId,
    expected_ty: TypeId,
    steps: &[FieldStep],
    depth: u8,
    visiting: &mut BTreeSet<ValueId>,
) -> bool {
    if depth > 12 || !visiting.insert(expr) {
        return false;
    }
    let types = &interns.types;
    if types.is_zst(expected_ty) {
        visiting.remove(&expr);
        return true;
    }
    if value_matches_root_path(func, interns, du, expr, root_ref, steps, false) {
        visiting.remove(&expr);
        return true;
    }
    let res = if let Some((bi, oi)) = du.defs[expr] {
        if let Some(op) = func.blocks[bi].op(oi) {
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) => expr_clones_from_root(
                    func,
                    interns,
                    du,
                    funcs,
                    heap,
                    identity_clone_fns,
                    *s,
                    root_ref,
                    expected_ty,
                    steps,
                    depth + 1,
                    visiting,
                ),
                OpKind::CellLoad(c) => {
                    if let Some((vec_src, _)) =
                        match_inline_vec_clone_cell(func, interns, du, funcs, heap, *c, expected_ty)
                    {
                        value_matches_root_path(func, interns, du, vec_src, root_ref, steps, false)
                    } else if let Some(sv) = unique_cell_store_val(func, *c) {
                        expr_clones_from_root(
                            func,
                            interns,
                            du,
                            funcs,
                            heap,
                            identity_clone_fns,
                            sv,
                            root_ref,
                            expected_ty,
                            steps,
                            depth + 1,
                            visiting,
                        )
                    } else if let Some(CellAggregateFieldWrites {
                        non_zst_fields: field_tys,
                        field_writes,
                        ..
                    }) = extract_cell_aggregate_field_writes(
                        func,
                        interns,
                        du,
                        funcs,
                        heap,
                        *c,
                        expected_ty,
                    ) {
                        field_tys.into_iter().all(|(fi, fty)| {
                            let Some(&(stored, _)) = field_writes.get(&fi) else {
                                return false;
                            };
                            let mut next_steps = steps.to_vec();
                            next_steps.push(FieldStep {
                                variant: None,
                                field: fi,
                            });
                            expr_clones_from_root(
                                func,
                                interns,
                                du,
                                funcs,
                                heap,
                                identity_clone_fns,
                                stored,
                                root_ref,
                                fty,
                                &next_steps,
                                depth + 1,
                                visiting,
                            )
                        })
                    } else {
                        false
                    }
                }
                OpKind::Aggregate {
                    ty,
                    variant,
                    fields,
                    ..
                } if *ty == expected_ty => {
                    let is_enum = matches!(
                        types.get(types.peeled(*ty)).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        })
                    );
                    let var_opt = is_enum.then_some(*variant);
                    fields.iter().enumerate().all(|(fi, &fv)| {
                        let fty = func.values[fv].ty;
                        if types.is_zst(fty) {
                            return true;
                        }
                        let mut next_steps = steps.to_vec();
                        next_steps.push(FieldStep {
                            variant: var_opt,
                            field: fi as u32,
                        });
                        expr_clones_from_root(
                            func,
                            interns,
                            du,
                            funcs,
                            heap,
                            identity_clone_fns,
                            fv,
                            root_ref,
                            fty,
                            &next_steps,
                            depth + 1,
                            visiting,
                        )
                    })
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) && args.len() == 1
                    {
                        expr_clones_from_root(
                            func,
                            interns,
                            du,
                            funcs,
                            heap,
                            identity_clone_fns,
                            args[0],
                            root_ref,
                            expected_ty,
                            steps,
                            depth + 1,
                            visiting,
                        )
                    } else if args.len() == 1 {
                        let is_ident_callee = match semantic {
                            CallSemantic::Standard(
                                StandardOperation::NativeStrFromStr
                                | StandardOperation::VecClone
                                | StandardOperation::SliceToVec,
                            ) => {
                                // Callee purity was already verified in `clone_pure`; for
                                // `VecClone`/`SliceToVec` with a body in `funcs`, also require it
                                // to be in `identity_clone_fns` if direct.
                                if let RCallee::Direct { link_name, .. } = callee {
                                    interns.str(*link_name).is_some_and(|s| {
                                        identity_clone_fns.contains(s)
                                            || matches!(
                                                semantic,
                                                CallSemantic::Standard(
                                                    StandardOperation::NativeStrFromStr
                                                )
                                            )
                                    })
                                } else {
                                    false
                                }
                            }
                            CallSemantic::Ordinary => {
                                if let RCallee::Direct { link_name, .. } = callee {
                                    interns
                                        .str(*link_name)
                                        .is_some_and(|s| identity_clone_fns.contains(s))
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };
                        if is_ident_callee {
                            value_matches_root_path(
                                func, interns, du, args[0], root_ref, steps, true,
                            )
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
                _ => false,
            }
        } else {
            false
        }
    } else {
        // Check if `expr` is a non-entry block parameter (e.g. enum variant merge or inline Vec
        // clone join).
        let mut found_bp = false;
        let mut all_edges_ok = true;
        for (bbi, bblk) in func.blocks.iter_enumerated() {
            if let Some(pos) = bblk.params.iter().position(|&p| p == expr) {
                found_bp = true;
                if bbi == RBlockId(0) {
                    all_edges_ok = false;
                    break;
                }
                let mut any_edge = false;
                for pblk in &func.blocks {
                    pblk.term.for_each_target(|t| {
                        if t.block == bbi {
                            if let Some(&arg) = t.args.get(pos) {
                                any_edge = true;
                                if !expr_clones_from_root(
                                    func,
                                    interns,
                                    du,
                                    funcs,
                                    heap,
                                    identity_clone_fns,
                                    arg,
                                    root_ref,
                                    expected_ty,
                                    steps,
                                    depth + 1,
                                    visiting,
                                ) {
                                    all_edges_ok = false;
                                }
                            } else {
                                all_edges_ok = false;
                            }
                        }
                    });
                }
                all_edges_ok &= any_edge;
                break;
            }
        }
        found_bp && all_edges_ok
    };
    visiting.remove(&expr);
    res
}

/// Whether `ty` carries zero runtime data beyond ZSTs and references to ZSTs (e.g. a closure
/// capturing `&FnDef` for `HostBox::with_ref_fn(Clone::clone)`).
pub(super) fn is_zst_only_carrier_ty(types: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if types.is_zst(ty) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let peeled = types.peeled(ty);
    if types.is_zst(peeled) {
        return true;
    }
    match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) => {
            is_zst_only_carrier_ty(types, *pointee, depth - 1)
        }
        Some(TypeKind::Closure { upvars, .. }) => upvars
            .iter()
            .all(|&u| is_zst_only_carrier_ty(types, u, depth - 1)),
        Some(TypeKind::Tuple(elems)) => elems
            .iter()
            .all(|&e| is_zst_only_carrier_ty(types, e, depth - 1)),
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) => fields
            .iter()
            .all(|f| is_zst_only_carrier_ty(types, f.ty, depth - 1)),
        _ => false,
    }
}

/// Identifies the `&T` parameter of a `Clone::clone(&T) -> T` function or a 2-param `BoxRef`
/// clone closure `(env, &T) -> T` (where `env` is unused/ZST or a ZST-only carrier like `&FnDef`).
pub(super) fn clone_fn_ref_param(func: &Func, types: &TypeTable) -> Option<ValueId> {
    let ret_ty = func.sig.result;
    let params = func.params();
    let cand = match params {
        [p0] => *p0,
        [env, p1]
            if types.is_zst(func.values[*env].ty)
                || is_unused_param(func, *env)
                || is_zst_only_carrier_ty(types, func.values[*env].ty, 4) =>
        {
            *p1
        }
        _ => return None,
    };
    match types
        .get(types.peeled(func.values[cand].ty))
        .map(|d| &d.kind)
    {
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if *pointee == ret_ty => Some(cand),
        _ => None,
    }
}

pub(super) fn is_unused_param(func: &Func, param: ValueId) -> bool {
    for blk in &func.blocks {
        for op in blk.all_ops() {
            let mut used = false;
            op.kind.for_each_use(|v| {
                if v == param {
                    used = true;
                }
            });
            if used
                && !matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                )
            {
                return false;
            }
        }
        let mut used = false;
        blk.term.for_each_use(|v| {
            if v == param {
                used = true;
            }
        });
        if used {
            return false;
        }
    }
    true
}

/// Computes whole-program `(render_pure, identity_clone_fns)` bottom-up over `graph.sccs`.
pub(super) fn compute_purity_sets(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    graph: &callgraph::Callgraph,
) -> (BTreeSet<JsName>, BTreeSet<JsName>) {
    let mut local_render: BTreeMap<JsName, LocalPurityInfo> = BTreeMap::new();
    let mut local_clone: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
    for name in live {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        if !func_has_memo_cache(func, interns) {
            if let Some(info) = check_local_render_pure(func, interns, items, funcs) {
                local_render.insert(name.clone(), info);
            }
            if let Some(callees) = check_local_clone_pure(func, interns, funcs) {
                local_clone.insert(name.clone(), callees);
            }
        }
    }

    let mut arg_mut_pure: BTreeSet<JsName> = BTreeSet::new();
    let mut render_pure: BTreeSet<JsName> = BTreeSet::new();
    for _ in 0..16 {
        let mut progress = false;
        for scc in &graph.sccs {
            if scc.iter().all(|m| arg_mut_pure.contains(m)) {
                continue;
            }
            let scc_set: BTreeSet<&JsName> = scc.iter().collect();
            if !scc.iter().all(|m| local_render.contains_key(m)) {
                continue;
            }
            let all_ok = scc.iter().all(|m| {
                local_render[m]
                    .callees
                    .iter()
                    .all(|c| scc_set.contains(c) || arg_mut_pure.contains(c))
            });
            if all_ok {
                for m in scc {
                    if arg_mut_pure.insert(m.clone()) {
                        progress = true;
                    }
                    if !local_render[m].takes_mut_input {
                        render_pure.insert(m.clone());
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }

    let mut clone_pure: BTreeSet<JsName> = BTreeSet::new();
    for _ in 0..16 {
        let mut progress = false;
        for scc in &graph.sccs {
            if scc.iter().all(|m| clone_pure.contains(m)) {
                continue;
            }
            let scc_set: BTreeSet<&JsName> = scc.iter().collect();
            if !scc.iter().all(|m| local_clone.contains_key(m)) {
                continue;
            }
            let all_ok = scc.iter().all(|m| {
                local_clone[m]
                    .iter()
                    .all(|c| scc_set.contains(c) || clone_pure.contains(c))
            });
            if all_ok {
                for m in scc {
                    if clone_pure.insert(m.clone()) {
                        progress = true;
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }

    let mut identity_clone_fns: BTreeSet<JsName> = BTreeSet::new();
    let mut du_map: BTreeMap<JsName, DefsAndUses> = BTreeMap::new();
    for _ in 0..16 {
        let mut progress = false;
        for name in &clone_pure {
            if identity_clone_fns.contains(name) {
                continue;
            }
            let (Some(Ok(func)), Some(item)) = (funcs.get(name), table.get(name)) else {
                continue;
            };
            let Some(interns) = item.jir.interns() else {
                continue;
            };
            let Some(ref_param) = clone_fn_ref_param(func, &interns.types) else {
                continue;
            };
            let ret_ty = func.sig.result;
            let is_vec_or_str = matches!(
                item.jir.semantic(),
                Some(BodySemantic::Standard(
                    StandardOperation::VecClone
                        | StandardOperation::SliceToVec
                        | StandardOperation::NativeStrFromStr
                ))
            ) || interns.types.get(interns.types.peeled(ret_ty)).is_some_and(
                |d| {
                    d.candidate() == RepresentationCandidate::String
                        || is_global_vec_ty(&interns.types, ret_ty)
                },
            );

            let ok = if is_vec_or_str {
                // Any direct non-stdlib element-clone callee inside `Vec::clone` must itself be
                // an identity clone if it matches `&E -> E` signature, and no element arithmetic.
                let callees_ok = local_clone[name].iter().all(|c| {
                    let Some(Ok(cf)) = funcs.get(c) else {
                        return false;
                    };
                    let Some(ci) = table.get(c).and_then(|it| it.jir.interns()) else {
                        return false;
                    };
                    if clone_fn_ref_param(cf, &ci.types).is_some() {
                        identity_clone_fns.contains(c)
                    } else {
                        true
                    }
                });
                callees_ok && is_identity_vec_or_str_clone_body(func, interns, ref_param, ret_ty)
            } else {
                let du = du_map
                    .entry(name.clone())
                    .or_insert_with(|| build_defs_and_uses(func));
                let mut saw_ret = false;
                let mut all_ok = true;
                for blk in &func.blocks {
                    if let RTerm::Return(Some(rv)) = blk.term {
                        saw_ret = true;
                        let mut visiting = BTreeSet::new();
                        if !expr_clones_from_root(
                            func,
                            interns,
                            du,
                            funcs,
                            heap,
                            &identity_clone_fns,
                            rv,
                            ref_param,
                            ret_ty,
                            &[],
                            0,
                            &mut visiting,
                        ) {
                            all_ok = false;
                            break;
                        }
                    }
                }
                saw_ret && all_ok
            };
            if ok && identity_clone_fns.insert(name.clone()) {
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }

    (render_pure, identity_clone_fns)
}
