//! Independent fail-closed static monotonicity verifier for [`PtrWorldPlan`].
//!
//! Under `MIRES_WITNESS_CHECK=1`, independently walks every reachable function and checks that
//! every SSA def-use edge, block-parameter phi edge, cell store/load, ADT field store/load,
//! dereference, raw allocation, cast, and call edge obeys the pointer-world monotonicity lattice.
//! Returns an unforgeable [`PtrWorldWitness`] proof token on success.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use mires_jir_ssa::repr::{Func, OpKind, Proj, RCallee, RTerm, Root};
use mires_object::index_vec::Idx;
use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, ItemId};

use crate::analysis::byte_views::reachable_blocks;
use crate::analysis::heap::HeapPlan;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::lower::js::value;

use super::graph::{
    classify_raw_alloc_call, const_tree_is_pure_scalar, field_node_for_type, is_direct_ptr_or_ref,
    single_ptr_field_tuple, ty_is_linear_storable_pointee, ty_is_numeric_raw_u8_pointee,
    ty_is_thin_raw_ptr, ty_may_carry_ptr, PtrSkipContext, RawAllocOpKind,
};
use super::{ComponentSummary, PtrNode, PtrWorldKind, PtrWorldPlan};

/// Unforgeable proof token witnessing that [`PtrWorldPlan`] passed independent whole-program
/// monotonicity and soundness verification (House Pattern #2).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PtrWorldWitness(());

/// Concrete witness verification failure describing the exact function, site, and violation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PtrWorldVerifyError {
    pub item: Option<ItemId>,
    pub function: Option<String>,
    pub detail: String,
}

impl fmt::Display for PtrWorldVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.function {
            Some(name) => write!(f, "ptr_world witness failed in `{name}`: {}", self.detail),
            None => write!(f, "ptr_world witness failed: {}", self.detail),
        }
    }
}

impl std::error::Error for PtrWorldVerifyError {}

/// Independently verifies [`PtrWorldPlan`] across all reachable functions.
///
/// Fails closed with [`PtrWorldVerifyError`] on any monotonicity or representation-soundness
/// violation (e.g. a `RawByteDerefs` producer flowing into a `ProxyFreeElideScalar` consumer,
/// a `may_be_raw_alloc` node classified `World1Managed`, or a non-linear pointee / World-1 source
/// classified `World2Linear`).
#[expect(
    clippy::too_many_lines,
    reason = "independent fail-closed static verifier checking every SSA op, phi, call, field, and component invariant"
)]
pub fn verify_ptr_world_plan<F: Borrow<Func>>(
    plan: &PtrWorldPlan,
    items: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    heap: &HeapPlan,
) -> Result<PtrWorldWitness, PtrWorldVerifyError> {
    // 1. Check component-level internal invariants.
    for (cid, &cs) in plan.components.iter_enumerated() {
        if cs.world.is_world2_linear() && !cs.may_be_raw_alloc {
            return Err(PtrWorldVerifyError {
                item: None,
                function: None,
                detail: format!(
                    "component {} is World2Linear without may_be_raw_alloc",
                    cid.0
                ),
            });
        }
        if cs.world.is_world1_managed() && cs.may_be_raw_alloc {
            return Err(PtrWorldVerifyError {
                item: None,
                function: None,
                detail: format!(
                    "component {} is World1Managed but may_be_raw_alloc is true",
                    cid.0
                ),
            });
        }
        if cs.scalar_only_raw_alloc && (!cs.may_be_raw_alloc || cs.world.is_world2_linear()) {
            return Err(PtrWorldVerifyError {
                item: None,
                function: None,
                detail: format!(
                    "component {} has invalid scalar_only_raw_alloc={:?}",
                    cid.0, cs
                ),
            });
        }
    }

    let skip = PtrSkipContext::from_heap(heap);

    // 2. Independently walk every reachable function and check every SSA/call/field/phi edge.
    for name in reachable {
        let Some(item) = items.get(name) else {
            continue;
        };
        if heap.skips_hook(Some(item)) {
            continue;
        }
        let func_opt = funcs
            .get(name)
            .and_then(|r| r.as_ref().ok())
            .map(Borrow::borrow);
        let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) else {
            continue;
        };
        let table = &interns.types;
        let mut memo = BTreeMap::new();
        let fn_world = plan.resolve_func(func.item, func, interns, items, heap);
        let reached = reachable_blocks(func, table);

        let err = |detail: String| PtrWorldVerifyError {
            item: Some(func.item),
            function: Some(name.as_str().to_owned()),
            detail,
        };
        let check_edge = |src: ComponentSummary, dst: ComponentSummary, why: &str| {
            if !src.flows_into(dst) {
                return Err(err(format!(
                    "monotonicity violation on {why}: {src:?} cannot flow into {dst:?}"
                )));
            }
            Ok(())
        };

        // Check function parameters against canonical `FnParam` nodes.
        for (pi, &param) in func.params().iter().enumerate() {
            if !func
                .ty(param)
                .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
            {
                continue;
            }
            if let Ok(idx) = u16::try_from(pi) {
                let pnode = PtrNode::FnParam {
                    item: func.item,
                    param_idx: idx,
                };
                if let Some(plan_s) = plan.node_summary(&pnode) {
                    let resolved = fn_world.summary_of(param);
                    check_edge(plan_s, resolved, "fn param entry")?;
                    check_edge(resolved, plan_s, "fn param plan dominance")?;
                }
            }
        }

        // Track cell summaries as the join of all `CellStore`s to independently check `CellLoad`.
        let mut cell_store_join: BTreeMap<_, ComponentSummary> = BTreeMap::new();
        for (bid, block) in func.blocks.iter_enumerated() {
            if !reached.contains(&bid) {
                continue;
            }
            for op in block.all_ops() {
                if let OpKind::CellStore { cell, v } = &op.kind {
                    if func
                        .ty(*v)
                        .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                    {
                        let vs = fn_world.summary_of(*v);
                        cell_store_join
                            .entry(*cell)
                            .and_modify(|s| {
                                let raw_u8 = s.scalar_only_raw_alloc || vs.scalar_only_raw_alloc;
                                *s = s.join(vs);
                                s.scalar_only_raw_alloc = raw_u8;
                            })
                            .or_insert(vs);
                    }
                }
            }
        }

        for (bid, block) in func.blocks.iter_enumerated() {
            if !reached.contains(&bid) {
                continue;
            }
            for (op_idx, op) in block.all_ops().enumerate() {
                match &op.kind {
                    OpKind::Const(tree) => {
                        if let Some(res) = op.result {
                            if func
                                .ty(res)
                                .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                                && !const_tree_is_pure_scalar(tree)
                                && fn_world.summary_of(res).world.is_world2_linear()
                            {
                                return Err(PtrWorldVerifyError {
                                    item: Some(func.item),
                                    function: Some(name.as_str().to_owned()),
                                    detail: "non-scalar pointer Const classified as World2Linear"
                                        .to_owned(),
                                });
                            }
                        }
                    }
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if let Some(res) = op.result {
                            if func
                                .ty(*src)
                                .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                            {
                                check_edge(
                                    fn_world.summary_of(*src),
                                    fn_world.summary_of(res),
                                    "Copy/Move",
                                )?;
                            }
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        if let (Some(res), Some(&cs)) = (op.result, cell_store_join.get(cell)) {
                            if func
                                .ty(res)
                                .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                            {
                                check_edge(cs, fn_world.summary_of(res), "CellStore->CellLoad")?;
                            }
                        }
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        fields,
                        ..
                    } => {
                        let peeled = table.peeled(*ty);
                        let is_raw_ptr_agg = matches!(
                            table.get(peeled).map(|d| &d.kind),
                            Some(mires_object::jir::types::TypeKind::RawPointer { .. })
                        );
                        if is_raw_ptr_agg {
                            if let (Some(&first), Some(res)) = (fields.first(), op.result) {
                                let rs = fn_world.summary_of(res);
                                check_edge(fn_world.summary_of(first), rs, "RawPointer Aggregate")?;
                                if let Some(rty) = func.ty(res) {
                                    if rs.world.is_world2_linear()
                                        && !ty_is_thin_raw_ptr(table, rty)
                                    {
                                        return Err(err(
                                            "World2Linear fat RawPointer Aggregate".to_owned()
                                        ));
                                    }
                                    if rs.scalar_only_raw_alloc {
                                        if let Some(pt) = value::pointee_of(table, rty) {
                                            if !ty_is_numeric_raw_u8_pointee(table, pt) {
                                                return Err(err(format!(
                                                    "scalar_only_raw_alloc RawPointer Aggregate with non-numeric pointee {pt:?}"
                                                )));
                                            }
                                        }
                                    }
                                }
                            }
                        } else if let Some(ptr_field) =
                            single_ptr_field_tuple(table, peeled, &mut memo)
                        {
                            if let (Some(&fv), Some(res)) =
                                (fields.get(ptr_field as usize), op.result)
                            {
                                check_edge(
                                    fn_world.summary_of(fv),
                                    fn_world.summary_of(res),
                                    "single-ptr Tuple Aggregate",
                                )?;
                            }
                        } else {
                            let var_opt = match table.get(peeled).map(|d| &d.kind) {
                                Some(mires_object::jir::types::TypeKind::Adt {
                                    kind: mires_object::jir::types::AdtKind::Enum { .. },
                                    ..
                                }) => Some(*variant),
                                _ => None,
                            };
                            for (fi, &fv) in fields.iter().enumerate() {
                                if func
                                    .ty(fv)
                                    .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                                {
                                    if let Some(fnode) =
                                        field_node_for_type(table, peeled, var_opt, fi as u32)
                                    {
                                        if let Some(fs) = plan.node_summary(&fnode) {
                                            check_edge(
                                                fn_world.summary_of(fv),
                                                fs,
                                                "Aggregate field store",
                                            )?;
                                        }
                                    }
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
                        if func
                            .ty(*v)
                            .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                        {
                            if let Some(bty) = func.ty(*base) {
                                if single_ptr_field_tuple(table, bty, &mut memo) == Some(*field) {
                                    check_edge(
                                        fn_world.summary_of(*v),
                                        fn_world.summary_of(*base),
                                        "single-ptr Tuple SetField",
                                    )?;
                                } else if let Some(fnode) =
                                    field_node_for_type(table, bty, *variant, *field)
                                {
                                    if let Some(fs) = plan.node_summary(&fnode) {
                                        check_edge(fn_world.summary_of(*v), fs, "SetField store")?;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } => {
                        if let Some(res) = op.result {
                            if func
                                .ty(res)
                                .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                            {
                                if let Some(bty) = func.ty(*base) {
                                    if single_ptr_field_tuple(table, bty, &mut memo) == Some(*field)
                                    {
                                        check_edge(
                                            fn_world.summary_of(*base),
                                            fn_world.summary_of(res),
                                            "single-ptr Tuple Field",
                                        )?;
                                    } else if let Some(fnode) =
                                        field_node_for_type(table, bty, *variant, *field)
                                    {
                                        if let Some(fs) = plan.node_summary(&fnode) {
                                            check_edge(fs, fn_world.summary_of(res), "Field load")?;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        if let Some(res) = op.result {
                            let rs = fn_world.summary_of(res);
                            let has_deref = path.iter().any(|p| matches!(p, Proj::Deref));
                            if has_deref {
                                if let Root::Value(v) = root {
                                    check_edge(
                                        fn_world.summary_of(*v),
                                        rs,
                                        "Borrow/RawView deref",
                                    )?;
                                }
                                if matches!(op.kind, OpKind::BorrowView { .. })
                                    && rs.world.is_world2_linear()
                                {
                                    return Err(err(
                                        "BorrowView on deref classified as World2Linear".to_owned(),
                                    ));
                                }
                                if path.len() > 1 && rs.scalar_only_raw_alloc {
                                    return Err(err(
                                        "scalar_only_raw_alloc Borrow/RawView with nested field/index projection"
                                            .to_owned(),
                                    ));
                                }
                            } else if rs.world.is_world2_linear() {
                                return Err(err(
                                    "stack Borrow/RawView source classified as World2Linear"
                                        .to_owned(),
                                ));
                            }
                        }
                    }
                    OpKind::SliceView { ptr, .. } => {
                        if let Some(res) = op.result {
                            let ps = fn_world.summary_of(*ptr);
                            let rs = fn_world.summary_of(res);
                            check_edge(ps, rs, "SliceView")?;
                            if rs.world.is_world2_linear() {
                                return Err(err("SliceView classified as World2Linear".to_owned()));
                            }
                            if rs.scalar_only_raw_alloc {
                                if let Some(pt) =
                                    func.ty(res).and_then(|t| value::pointee_of(table, t))
                                {
                                    if !ty_is_numeric_raw_u8_pointee(table, pt) {
                                        return Err(err(format!(
                                            "scalar_only_raw_alloc SliceView with non-numeric pointee {pt:?}"
                                        )));
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Deref(ptr) => {
                        let ps = fn_world.summary_of(*ptr);
                        if let Some(res) = op.result {
                            if let Some(rty) = func.ty(res) {
                                if ps.world.is_world2_linear() {
                                    if !ty_is_linear_storable_pointee(table, rty) {
                                        return Err(err(format!(
                                            "World2Linear deref of non-linear pointee {rty:?}"
                                        )));
                                    }
                                    if ty_is_thin_raw_ptr(table, rty)
                                        && !fn_world.summary_of(res).world.is_world2_linear()
                                    {
                                        return Err(err(format!(
                                            "World2Linear deref loaded non-World2Linear thin pointer {rty:?}"
                                        )));
                                    }
                                }
                                if ps.scalar_only_raw_alloc
                                    && !ty_is_numeric_raw_u8_pointee(table, rty)
                                {
                                    return Err(err(format!(
                                        "scalar_only_raw_alloc deref of non-numeric pointee {rty:?}"
                                    )));
                                }
                            }
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        let ps = fn_world.summary_of(*ptr);
                        if let Some(vty) = func.ty(*v) {
                            if ps.world.is_world2_linear() {
                                if !ty_is_linear_storable_pointee(table, vty) {
                                    return Err(err(format!(
                                        "World2Linear store of non-linear pointee {vty:?}"
                                    )));
                                }
                                if ty_is_thin_raw_ptr(table, vty)
                                    && !fn_world.summary_of(*v).world.is_world2_linear()
                                {
                                    return Err(err(format!(
                                        "World2Linear store of non-World2Linear thin pointer {vty:?}"
                                    )));
                                }
                            }
                            if ps.scalar_only_raw_alloc && !ty_is_numeric_raw_u8_pointee(table, vty)
                            {
                                return Err(err(format!(
                                    "scalar_only_raw_alloc store of non-numeric pointee {vty:?}"
                                )));
                            }
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    } => {
                        let ls = fn_world.summary_of(*l);
                        if let Some(res) = op.result {
                            check_edge(ls, fn_world.summary_of(res), "BinaryOp::Offset")?;
                        }
                    }
                    OpKind::Cast { kind, v, from, to } => {
                        if let Some(res) = op.result {
                            let rs = fn_world.summary_of(res);
                            match kind {
                                CastKind::PointerWithExposedProvenance => {
                                    if !rs.has_int_to_ptr {
                                        return Err(err(
                                            "PointerWithExposedProvenance missing has_int_to_ptr"
                                                .to_owned(),
                                        ));
                                    }
                                }
                                CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::Subtype
                                | CastKind::DynUpcast { .. }
                                | CastKind::Transmute
                                    if is_direct_ptr_or_ref(table, *from)
                                        && is_direct_ptr_or_ref(table, *to) =>
                                {
                                    check_edge(fn_world.summary_of(*v), rs, "ptr Cast")?;
                                    if rs.scalar_only_raw_alloc {
                                        if let (Some(fpt), Some(tpt)) = (
                                            value::pointee_of(table, *from),
                                            value::pointee_of(table, *to),
                                        ) {
                                            if !ty_is_numeric_raw_u8_pointee(table, fpt)
                                                || !ty_is_numeric_raw_u8_pointee(table, tpt)
                                            {
                                                return Err(err(format!(
                                                    "scalar_only_raw_alloc ptr cast between non-numeric pointees {fpt:?} -> {tpt:?}"
                                                )));
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if skip.call_is_intercepted(
                            semantic, callee, table, interns, items, args, op.result, func,
                        ) {
                            continue;
                        }
                        if let Some(alloc_kind) =
                            classify_raw_alloc_call(callee, interns, args.len())
                        {
                            match alloc_kind {
                                RawAllocOpKind::Alloc | RawAllocOpKind::AllocZeroed => {
                                    if let Some(res) = op.result {
                                        let rs = fn_world.summary_of(res);
                                        if !rs.may_be_raw_alloc {
                                            return Err(err(format!(
                                                "raw alloc at {:?}#{} missing may_be_raw_alloc",
                                                bid, op_idx
                                            )));
                                        }
                                        let site_node = PtrNode::AllocSite {
                                            item: func.item,
                                            block: bid.index() as u32,
                                            op_idx: op_idx as u32,
                                        };
                                        if let Some(plan_s) = plan.node_summary(&site_node) {
                                            if !plan_s.may_be_raw_alloc {
                                                return Err(err(format!(
                                                    "AllocSite node {:?}#{} missing may_be_raw_alloc in plan",
                                                    bid, op_idx
                                                )));
                                            }
                                            check_edge(plan_s, rs, "AllocSite->result")?;
                                            check_edge(rs, plan_s, "AllocSite plan dominance")?;
                                        }
                                    }
                                }
                                RawAllocOpKind::Realloc => {
                                    if let (Some(&p_arg), Some(res)) = (args.first(), op.result) {
                                        check_edge(
                                            fn_world.summary_of(p_arg),
                                            fn_world.summary_of(res),
                                            "realloc ptr->result",
                                        )?;
                                    }
                                }
                                RawAllocOpKind::Dealloc => {}
                            }
                            continue;
                        }
                        if matches!(semantic, CallSemantic::RawParts) {
                            if let (Some(&a0), Some(res)) = (args.first(), op.result) {
                                let rs = fn_world.summary_of(res);
                                check_edge(fn_world.summary_of(a0), rs, "RawParts")?;
                                if rs.scalar_only_raw_alloc {
                                    if let Some(pt) =
                                        func.ty(res).and_then(|t| value::pointee_of(table, t))
                                    {
                                        if !ty_is_numeric_raw_u8_pointee(table, pt) {
                                            return Err(err(format!(
                                                "scalar_only_raw_alloc RawParts with non-numeric pointee {pt:?}"
                                            )));
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                        if matches!(semantic, CallSemantic::Host(_)) {
                            for &arg in args {
                                if func
                                    .ty(arg)
                                    .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                                    && fn_world.summary_of(arg).world.is_world2_linear()
                                {
                                    return Err(err(
                                        "Host call arg classified as World2Linear".to_owned()
                                    ));
                                }
                            }
                            if let Some(res) = op.result {
                                if func
                                    .ty(res)
                                    .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                                    && fn_world.summary_of(res).world.is_world2_linear()
                                {
                                    return Err(err(
                                        "Host call result classified as World2Linear".to_owned()
                                    ));
                                }
                            }
                            continue;
                        }
                        if let RCallee::Direct {
                            item: callee_id, ..
                        } = callee
                        {
                            for (ai, &arg) in args.iter().enumerate() {
                                if !func
                                    .ty(arg)
                                    .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                                {
                                    continue;
                                }
                                if let Ok(idx) = u16::try_from(ai) {
                                    let pnode = PtrNode::FnParam {
                                        item: *callee_id,
                                        param_idx: idx,
                                    };
                                    if let Some(callee_s) = plan.node_summary(&pnode) {
                                        check_edge(
                                            fn_world.summary_of(arg),
                                            callee_s,
                                            "direct call arg->FnParam",
                                        )?;
                                    }
                                }
                            }
                            if let Some(res) = op.result {
                                if func
                                    .ty(res)
                                    .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                                {
                                    let rnode = PtrNode::FnRet { item: *callee_id };
                                    if let Some(ret_s) = plan.node_summary(&rnode) {
                                        check_edge(
                                            ret_s,
                                            fn_world.summary_of(res),
                                            "direct call FnRet->result",
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        let iname = interns.str(*name).unwrap_or("");
                        match iname {
                            "offset" | "arith_offset" | "ptr_mask" => {
                                if let (Some(&p), Some(res)) = (args.first(), op.result) {
                                    check_edge(
                                        fn_world.summary_of(p),
                                        fn_world.summary_of(res),
                                        iname,
                                    )?;
                                }
                            }
                            "read_via_copy" => {
                                if let (Some(&ptr), Some(res)) = (args.first(), op.result) {
                                    let ps = fn_world.summary_of(ptr);
                                    if let Some(rty) = func.ty(res) {
                                        if ps.world.is_world2_linear() {
                                            if !ty_is_linear_storable_pointee(table, rty) {
                                                return Err(err(format!(
                                                    "World2Linear read_via_copy of non-linear pointee {rty:?}"
                                                )));
                                            }
                                            if ty_is_thin_raw_ptr(table, rty)
                                                && !fn_world
                                                    .summary_of(res)
                                                    .world
                                                    .is_world2_linear()
                                            {
                                                return Err(err(format!(
                                                    "World2Linear read_via_copy loaded non-World2Linear thin pointer {rty:?}"
                                                )));
                                            }
                                        }
                                        if ps.scalar_only_raw_alloc
                                            && !ty_is_numeric_raw_u8_pointee(table, rty)
                                        {
                                            return Err(err(format!(
                                                "scalar_only_raw_alloc read_via_copy of non-numeric pointee {rty:?}"
                                            )));
                                        }
                                    }
                                }
                            }
                            "write_via_move" => {
                                if let (Some(&ptr), Some(&val)) = (args.first(), args.get(1)) {
                                    let ps = fn_world.summary_of(ptr);
                                    if let Some(vty) = func.ty(val) {
                                        if ps.world.is_world2_linear() {
                                            if !ty_is_linear_storable_pointee(table, vty) {
                                                return Err(err(format!(
                                                    "World2Linear write_via_move of non-linear pointee {vty:?}"
                                                )));
                                            }
                                            if ty_is_thin_raw_ptr(table, vty)
                                                && !fn_world
                                                    .summary_of(val)
                                                    .world
                                                    .is_world2_linear()
                                            {
                                                return Err(err(format!(
                                                    "World2Linear write_via_move stored non-World2Linear thin pointer {vty:?}"
                                                )));
                                            }
                                        }
                                        if ps.scalar_only_raw_alloc
                                            && !ty_is_numeric_raw_u8_pointee(table, vty)
                                        {
                                            return Err(err(format!(
                                                "scalar_only_raw_alloc write_via_move of non-numeric pointee {vty:?}"
                                            )));
                                        }
                                    }
                                }
                            }
                            "typed_swap_nonoverlapping" => {
                                if let (Some(&src), Some(&dst)) = (args.first(), args.get(1)) {
                                    let ss = fn_world.summary_of(src);
                                    let ds = fn_world.summary_of(dst);
                                    check_edge(ss, ds, "typed_swap_nonoverlapping")?;
                                    check_edge(ds, ss, "typed_swap_nonoverlapping")?;
                                    if ss.world.is_world2_linear() || ds.world.is_world2_linear() {
                                        return Err(err(
                                            "World2Linear pointer passed to typed_swap_nonoverlapping"
                                                .to_owned(),
                                        ));
                                    }
                                    if ss.scalar_only_raw_alloc || ds.scalar_only_raw_alloc {
                                        if let Some(pt) =
                                            func.ty(src).and_then(|t| value::pointee_of(table, t))
                                        {
                                            if !ty_is_numeric_raw_u8_pointee(table, pt) {
                                                return Err(err(format!(
                                                    "scalar_only_raw_alloc typed_swap_nonoverlapping of non-numeric pointee {pt:?}"
                                                )));
                                            }
                                        }
                                    }
                                }
                            }
                            "aggregate_raw_ptr" => {
                                if let (Some(&data), Some(res)) = (args.first(), op.result) {
                                    let rs = fn_world.summary_of(res);
                                    check_edge(fn_world.summary_of(data), rs, "aggregate_raw_ptr")?;
                                    if rs.scalar_only_raw_alloc {
                                        if let Some(pt) =
                                            func.ty(res).and_then(|t| value::pointee_of(table, t))
                                        {
                                            if !ty_is_numeric_raw_u8_pointee(table, pt) {
                                                return Err(err(format!(
                                                    "scalar_only_raw_alloc aggregate_raw_ptr with non-numeric pointee {pt:?}"
                                                )));
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }

            // Check Return value against canonical `FnRet`.
            if let RTerm::Return(Some(v)) = &block.term {
                if func
                    .ty(*v)
                    .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                {
                    let rnode = PtrNode::FnRet { item: func.item };
                    if let Some(ret_s) = plan.node_summary(&rnode) {
                        check_edge(fn_world.summary_of(*v), ret_s, "Return->FnRet")?;
                    }
                }
            }

            // Check block-parameter phi edges.
            let mut phi_err: Option<PtrWorldVerifyError> = None;
            block.term.for_each_target(|target| {
                if phi_err.is_some() {
                    return;
                }
                let Some(dst_block) = func.blocks.get(target.block) else {
                    return;
                };
                for (&arg, &param) in target.args.iter().zip(dst_block.params.iter()) {
                    if func
                        .ty(param)
                        .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                    {
                        let a_s = fn_world.summary_of(arg);
                        let p_s = fn_world.summary_of(param);
                        if !a_s.flows_into(p_s) {
                            phi_err = Some(err(format!(
                                "phi edge monotonicity violation: {a_s:?} cannot flow into {p_s:?}"
                            )));
                            return;
                        }
                    }
                }
            });
            if let Some(e) = phi_err {
                return Err(e);
            }
        }
    }

    // Also verify `any_world2_linear` flag consistency.
    let actual_any_w2 = plan
        .components
        .iter()
        .any(|c| matches!(c.world, PtrWorldKind::World2Linear));
    if actual_any_w2 != plan.any_world2_linear {
        return Err(PtrWorldVerifyError {
            item: None,
            function: None,
            detail: format!(
                "any_world2_linear flag mismatch: plan={}, actual={}",
                plan.any_world2_linear, actual_any_w2
            ),
        });
    }

    Ok(PtrWorldWitness(()))
}
