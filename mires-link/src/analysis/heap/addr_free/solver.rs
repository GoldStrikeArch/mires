//! Per-function / vtable summary extraction, offset-0-only analysis, and fixpoint solvers.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, OpKind, RCallee, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, CallSemantic, CastKind, DefinitionId, DropGlue, StandardOperation,
    VtableMethod,
};
use mires_object::jir::types::TypeId;
use mires_object::object::ItemKind;

use crate::item::{JsName, LinkItem};
use crate::lower::js::value;

use super::collector::AddrFreeEnv;
use super::std_op::{
    is_ever_intercepted_std_op, is_rc_cell_std_op, std_op_addr_free_arg_mode,
    std_op_deep_param0_addr_mode,
};
use super::types::{is_ref_or_raw_ptr, ty_may_contain_tracked_ref, AddrTrackState, FuncAddrAux};
use super::{
    AddrFreeParamSummary, AddrFreeRefParams, AddrFreeUnsizeDep, Offset0CallDep,
    Offset0ParamSummary, SolvedAddrFreeRefParams, StdOpArgAddrMode, UnsizeVtableKey,
    DEEP_PARAM0_SLOT, UNSIZE_VTABLE_DEEP_BIT, UNSIZE_VTABLE_DIRECT_BIT,
};
use crate::analysis::heap::boxes::{
    canonicalize_field_ref_deps, FieldRefCallDep, FieldRefUse, FnRefUses,
};

/// Extracts partition-serializable address-free summaries for a [`ItemKind::Vtable`] item:
/// slot `0` requires every concrete vtable method to be `NoAddrNoRet` on `param 0`; slot
/// `DEEP_PARAM0_SLOT` requires every method to be `NoAddrNoRet` on `DEEP_PARAM0_SLOT`.
/// Fails closed (returns empty) if the vtable contains any supertrait upcast entry (`TraitVPtr`)
/// or an unresolved method link name.
pub(in crate::analysis::heap) fn extract_vtable_addr_free_param_summaries(
    item: &LinkItem,
) -> Vec<AddrFreeParamSummary> {
    if item.kind != ItemKind::Vtable {
        return Vec::new();
    }
    let (Some(vtable), Some(interns)) = (
        item.jir.body().and_then(Body::as_vtable),
        item.jir.interns(),
    ) else {
        return Vec::new();
    };
    let mut direct_deps = BTreeSet::new();
    let mut deep_deps = BTreeSet::new();
    for entry in &vtable.methods {
        match entry {
            VtableMethod::Method(method) => {
                let Some(link_name) = interns.str(method.link_name) else {
                    return Vec::new();
                };
                let callee = JsName::new(link_name.to_owned());
                direct_deps.insert(FieldRefCallDep {
                    callee: callee.clone(),
                    arg_idx: 0,
                    needs_no_ret: true,
                });
                deep_deps.insert(FieldRefCallDep {
                    callee,
                    arg_idx: DEEP_PARAM0_SLOT as u8,
                    needs_no_ret: true,
                });
            }
            VtableMethod::Vacant => {}
            VtableMethod::TraitVPtr(_) => return Vec::new(),
        }
    }
    let direct = canonicalize_field_ref_deps(direct_deps);
    let deep = canonicalize_field_ref_deps(deep_deps);
    vec![
        AddrFreeParamSummary {
            param_idx: 0,
            deps_may_ret: direct.clone(),
            deps_no_ret: Some(direct),
            unsize_deps_may_ret: Vec::new(),
            unsize_deps_no_ret: Some(Vec::new()),
        },
        AddrFreeParamSummary {
            param_idx: DEEP_PARAM0_SLOT as u8,
            deps_may_ret: deep.clone(),
            deps_no_ret: Some(deep),
            unsize_deps_may_ret: Vec::new(),
            unsize_deps_no_ret: Some(Vec::new()),
        },
    ]
}

/// Extracts partition-serializable address-free parameter summaries for a single JIR function.
pub(in crate::analysis::heap) fn extract_func_addr_free_ref_param_summaries(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
) -> Vec<AddrFreeParamSummary> {
    if item.kind != ItemKind::Fn {
        return Vec::new();
    }
    if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
        // `SliceSortCmp` is NOT replaced by a synthetic runtime body: `lower/js/slice_sort.rs`
        // lowers and calls its real JIR body directly (passing `&T` / `&T` comparator arguments).
        // Analyze its real body just like an ordinary function so address-free comparators prove
        // `NoAddrNoRet` on `(a, b)` and unlock direct Tier-1 `.sort()`, while keeping `SliceSort`
        // (whose body IS replaced by the generated sorter) short-circuited.
        if (is_ever_intercepted_std_op(op) && op != StandardOperation::SliceSortCmp)
            || is_rc_cell_std_op(op)
        {
            let mut out = Vec::new();
            for i in 0..func.params().len().min(DEEP_PARAM0_SLOT) {
                match std_op_addr_free_arg_mode(op, i) {
                    StdOpArgAddrMode::NoAddrNoRet => out.push(AddrFreeParamSummary {
                        param_idx: i as u8,
                        deps_may_ret: Vec::new(),
                        deps_no_ret: Some(Vec::new()),
                        unsize_deps_may_ret: Vec::new(),
                        unsize_deps_no_ret: Some(Vec::new()),
                    }),
                    StdOpArgAddrMode::NoAddrMayRet => out.push(AddrFreeParamSummary {
                        param_idx: i as u8,
                        deps_may_ret: Vec::new(),
                        deps_no_ret: None,
                        unsize_deps_may_ret: Vec::new(),
                        unsize_deps_no_ret: None,
                    }),
                    StdOpArgAddrMode::MayObserveOrEscape => {}
                }
            }
            if !func.params().is_empty() {
                match std_op_deep_param0_addr_mode(op) {
                    StdOpArgAddrMode::NoAddrNoRet => out.push(AddrFreeParamSummary {
                        param_idx: DEEP_PARAM0_SLOT as u8,
                        deps_may_ret: Vec::new(),
                        deps_no_ret: Some(Vec::new()),
                        unsize_deps_may_ret: Vec::new(),
                        unsize_deps_no_ret: Some(Vec::new()),
                    }),
                    StdOpArgAddrMode::NoAddrMayRet => out.push(AddrFreeParamSummary {
                        param_idx: DEEP_PARAM0_SLOT as u8,
                        deps_may_ret: Vec::new(),
                        deps_no_ret: None,
                        unsize_deps_may_ret: Vec::new(),
                        unsize_deps_no_ret: None,
                    }),
                    StdOpArgAddrMode::MayObserveOrEscape => {}
                }
            }
            return out;
        }
    }
    let table = &interns.types;
    let mut candidate_params: Vec<(usize, ValueId, AddrTrackState)> = Vec::new();
    for (i, &param) in func.params().iter().take(DEEP_PARAM0_SLOT).enumerate() {
        let Some(ty) = func.ty(param) else {
            continue;
        };
        if is_ref_or_raw_ptr(table, ty) {
            candidate_params.push((i, param, AddrTrackState::DirectRef));
            if i == 0
                && value::pointee_of(table, table.peeled(ty))
                    .is_some_and(|pt| ty_may_contain_tracked_ref(table, pt))
            {
                candidate_params.push((DEEP_PARAM0_SLOT, param, AddrTrackState::RefToWrappedAgg));
            }
        } else if ty_may_contain_tracked_ref(table, ty) {
            candidate_params.push((i, param, AddrTrackState::WrappedInAgg));
        }
    }
    if candidate_params.is_empty() {
        return Vec::new();
    }
    let uses = FnRefUses::build(func);
    let aux = FuncAddrAux::build(func, table);
    let env = AddrFreeEnv {
        uses: &uses,
        aux: &aux,
        func,
        table,
        interns,
        std_crate_ids,
        oracle: None,
    };
    let mut out = Vec::new();
    for (slot_idx, param, seed_state) in candidate_params {
        let Some((deps_may_ret, unsize_deps_may_ret)) =
            env.extract_ref_deps(param, seed_state, true)
        else {
            continue;
        };
        let (deps_no_ret, unsize_deps_no_ret) = match env.extract_ref_deps(param, seed_state, false)
        {
            Some((d, u)) => (Some(d), Some(u)),
            None => (None, None),
        };
        out.push(AddrFreeParamSummary {
            param_idx: slot_idx as u8,
            deps_may_ret,
            deps_no_ret,
            unsize_deps_may_ret,
            unsize_deps_no_ret,
        });
    }
    out
}

/// Solves the whole-program monotone greatest fixpoint over extracted per-function and vtable
/// summaries.
pub(in crate::analysis::heap) fn solve_addr_free_ref_params_from_summaries_with_vtables<'a>(
    fn_items: impl IntoIterator<Item = (&'a JsName, &'a [AddrFreeParamSummary])>,
    vtable_items: impl IntoIterator<Item = ((TypeId, Option<DefinitionId>), &'a [AddrFreeParamSummary])>,
) -> SolvedAddrFreeRefParams {
    let mut fns: Vec<(&'a JsName, &'a [AddrFreeParamSummary])> = Vec::new();
    let mut no_addr_may_ret: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut no_addr_no_ret: BTreeMap<JsName, u64> = BTreeMap::new();
    for (name, params) in fn_items {
        if params.is_empty() {
            continue;
        }
        let mut init_may = 0u64;
        let mut init_no = 0u64;
        for p in params {
            if p.param_idx >= 64 {
                continue;
            }
            let bit = 1u64 << p.param_idx;
            init_may |= bit;
            if p.deps_no_ret.is_some() && p.unsize_deps_no_ret.is_some() {
                init_no |= bit;
            }
        }
        if init_may != 0 || init_no != 0 {
            no_addr_may_ret.insert(name.clone(), init_may);
            if init_no != 0 {
                no_addr_no_ret.insert(name.clone(), init_no);
            }
            fns.push((name, params));
        }
    }

    let mut vtables: Vec<(UnsizeVtableKey, &'a [AddrFreeParamSummary])> = Vec::new();
    let mut vtable_bits: BTreeMap<UnsizeVtableKey, u8> = BTreeMap::new();
    let mut seen_vtable_keys: BTreeSet<UnsizeVtableKey> = BTreeSet::new();
    let mut collided_vtable_keys: BTreeSet<UnsizeVtableKey> = BTreeSet::new();
    for (key, params) in vtable_items {
        if !seen_vtable_keys.insert(key) {
            // Multiple distinct generic-trait vtables sharing `(concrete, def)` fail closed
            // so coarse `DefinitionId`-keyed `addr_free` queries never conflate impls.
            collided_vtable_keys.insert(key);
            vtable_bits.remove(&key);
            continue;
        }
        if params.is_empty() {
            continue;
        }
        let mut init = 0u8;
        for p in params {
            if p.param_idx == 0 && p.deps_no_ret.is_some() {
                init |= UNSIZE_VTABLE_DIRECT_BIT;
            } else if p.param_idx as usize == DEEP_PARAM0_SLOT && p.deps_no_ret.is_some() {
                init |= UNSIZE_VTABLE_DEEP_BIT;
            }
        }
        if init != 0 {
            vtable_bits.insert(key, init);
            vtables.push((key, params));
        }
    }
    if !collided_vtable_keys.is_empty() {
        vtables.retain(|(key, _)| !collided_vtable_keys.contains(key));
    }

    let dep_satisfied = |dep: &FieldRefCallDep,
                         no_ret_map: &BTreeMap<JsName, u64>,
                         may_ret_map: &BTreeMap<JsName, u64>|
     -> bool {
        if dep.arg_idx >= 64 {
            return false;
        }
        let bit = 1u64 << dep.arg_idx;
        let mask = if dep.needs_no_ret {
            no_ret_map.get(&dep.callee).copied().unwrap_or(0)
        } else {
            may_ret_map.get(&dep.callee).copied().unwrap_or(0)
        };
        (mask & bit) != 0
    };

    let unsize_dep_satisfied =
        |dep: &AddrFreeUnsizeDep, vt_map: &BTreeMap<(TypeId, Option<DefinitionId>), u8>| -> bool {
            let bit = if dep.is_deep {
                UNSIZE_VTABLE_DEEP_BIT
            } else {
                UNSIZE_VTABLE_DIRECT_BIT
            };
            let concrete_key = (dep.concrete, Some(dep.principal));
            if seen_vtable_keys.contains(&concrete_key) {
                return vt_map.get(&concrete_key).is_some_and(|&m| (m & bit) != 0);
            }
            if dep.peeled != dep.concrete {
                let peeled_key = (dep.peeled, Some(dep.principal));
                if seen_vtable_keys.contains(&peeled_key) {
                    return vt_map.get(&peeled_key).is_some_and(|&m| (m & bit) != 0);
                }
            }
            false
        };

    loop {
        let mut changed = false;
        for &(key, params) in &vtables {
            let cur = vtable_bits.get(&key).copied().unwrap_or(0);
            if cur == 0 {
                continue;
            }
            let mut next = cur;
            for p in params {
                let bit = if p.param_idx == 0 {
                    UNSIZE_VTABLE_DIRECT_BIT
                } else if p.param_idx as usize == DEEP_PARAM0_SLOT {
                    UNSIZE_VTABLE_DEEP_BIT
                } else {
                    continue;
                };
                if (cur & bit) != 0
                    && !p.deps_no_ret.as_ref().is_some_and(|ds| {
                        ds.iter()
                            .all(|d| dep_satisfied(d, &no_addr_no_ret, &no_addr_may_ret))
                    })
                {
                    next &= !bit;
                }
            }
            if next != cur {
                if next == 0 {
                    vtable_bits.remove(&key);
                } else {
                    vtable_bits.insert(key, next);
                }
                changed = true;
            }
        }
        for &(name, params) in &fns {
            let cur_may = no_addr_may_ret.get(name).copied().unwrap_or(0);
            let cur_no = no_addr_no_ret.get(name).copied().unwrap_or(0);
            if cur_may == 0 && cur_no == 0 {
                continue;
            }
            let mut next_may = cur_may;
            let mut next_no = cur_no;
            for p in params {
                if p.param_idx >= 64 {
                    continue;
                }
                let bit = 1u64 << p.param_idx;
                let may_ok = p
                    .deps_may_ret
                    .iter()
                    .all(|d| dep_satisfied(d, &no_addr_no_ret, &no_addr_may_ret))
                    && p.unsize_deps_may_ret
                        .iter()
                        .all(|u| unsize_dep_satisfied(u, &vtable_bits));
                if (cur_may & bit) != 0 && !may_ok {
                    next_may &= !bit;
                    next_no &= !bit;
                } else if (cur_no & bit) != 0 {
                    let no_ok = p.deps_no_ret.as_ref().is_some_and(|ds| {
                        ds.iter()
                            .all(|d| dep_satisfied(d, &no_addr_no_ret, &no_addr_may_ret))
                    }) && p
                        .unsize_deps_no_ret
                        .as_ref()
                        .is_some_and(|us| us.iter().all(|u| unsize_dep_satisfied(u, &vtable_bits)));
                    if !no_ok {
                        next_no &= !bit;
                    }
                }
            }
            if next_may != cur_may {
                if next_may == 0 {
                    no_addr_may_ret.remove(name);
                } else {
                    no_addr_may_ret.insert(name.clone(), next_may);
                }
                changed = true;
            }
            if next_no != cur_no {
                if next_no == 0 {
                    no_addr_no_ret.remove(name);
                } else {
                    no_addr_no_ret.insert(name.clone(), next_no);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    SolvedAddrFreeRefParams {
        params: AddrFreeRefParams {
            no_addr_no_ret,
            no_addr_may_ret,
        },
        unsize_vtables: vtable_bits,
        offset0_only_read: BTreeMap::new(),
        offset0_only_rw: BTreeMap::new(),
        std_crate_ids: BTreeSet::new(),
    }
}

/// Extracts partition-serializable offset-0-only pointer parameter summaries for a single JIR
/// function (e.g. out-of-line `core::sync::atomic::atomic_*` wrappers and pure single-element
/// load/store helpers).
pub(in crate::analysis::heap) fn extract_func_offset0_only_param_summaries(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> Vec<Offset0ParamSummary> {
    if item.kind != ItemKind::Fn {
        return Vec::new();
    }
    if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
        if (is_ever_intercepted_std_op(op) && op != StandardOperation::SliceSortCmp)
            || is_rc_cell_std_op(op)
        {
            return Vec::new();
        }
    }
    let table = &interns.types;
    let mut candidates: Vec<(usize, ValueId, TypeId)> = Vec::new();
    for (i, &param) in func.params().iter().take(64).enumerate() {
        let Some(ty) = func.ty(param) else {
            continue;
        };
        if !is_ref_or_raw_ptr(table, ty) {
            continue;
        }
        let Some(pt) = value::pointee_of(table, table.peeled(ty)) else {
            continue;
        };
        let pt_p = table.peeled(pt);
        if table.is_zst(pt_p)
            || !table.get(pt_p).is_some_and(|d| d.layout.is_sized())
            || table.unsized_tail(pt_p).is_some()
        {
            continue;
        }
        candidates.push((i, param, pt_p));
    }
    if candidates.is_empty() {
        return Vec::new();
    }
    let uses = FnRefUses::build(func);
    let mut out = Vec::new();
    'cand: for (param_idx, param, root_pt) in candidates {
        let mut queue = vec![param];
        let mut seen = BTreeSet::new();
        let mut writes = false;
        let mut deps: BTreeSet<Offset0CallDep> = BTreeSet::new();
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            let Some(cur_uses) = uses.val_uses.get(cur.0 as usize) else {
                continue 'cand;
            };
            for &site in cur_uses {
                match site {
                    FieldRefUse::EdgeArg(phi) => queue.push(phi),
                    FieldRefUse::Return | FieldRefUse::Escape => continue 'cand,
                    FieldRefUse::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) => {
                            let Some(r) = op.result else {
                                continue 'cand;
                            };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            ..
                        } => {
                            let Some(r) = op.result else {
                                continue 'cand;
                            };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                            to,
                            ..
                        } => {
                            let Some(next_pt_raw) = value::pointee_of(table, table.peeled(*to))
                            else {
                                continue 'cand;
                            };
                            let next_pt = table.peeled(next_pt_raw);
                            if next_pt != root_pt
                                || table.is_zst(next_pt)
                                || !table.get(next_pt).is_some_and(|d| d.layout.is_sized())
                                || table.unsized_tail(next_pt).is_some()
                            {
                                continue 'cand;
                            }
                            let Some(r) = op.result else {
                                continue 'cand;
                            };
                            queue.push(r);
                        }
                        OpKind::Aggregate {
                            variant: 0,
                            active_field: None,
                            fields,
                            ..
                        } => {
                            let non_zst_count = fields
                                .iter()
                                .filter(|&&f| func.ty(f).is_some_and(|t| !table.is_zst(t)))
                                .count();
                            if non_zst_count != 1 {
                                continue 'cand;
                            }
                            let Some(r) = op.result else {
                                continue 'cand;
                            };
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == cur => {
                            let Some(r) = op.result else {
                                continue 'cand;
                            };
                            queue.push(r);
                        }
                        OpKind::Deref(p) if *p == cur => {}
                        OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {
                            writes = true;
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if args.first() == Some(&cur) && !args[1..].contains(&cur) =>
                        {
                            let Some(n) = interns.str(*name) else {
                                continue 'cand;
                            };
                            if matches!(
                                n,
                                "read_via_copy" | "volatile_load" | "unaligned_volatile_load"
                            ) || n.starts_with("atomic_load")
                            {
                                // Read-only offset-0 access.
                            } else if matches!(
                                n,
                                "write_via_move"
                                    | "volatile_store"
                                    | "unaligned_volatile_store"
                                    | "nontemporal_store"
                            ) || n.starts_with("atomic_")
                            {
                                writes = true;
                            } else {
                                continue 'cand;
                            }
                        }
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            args,
                            semantic: CallSemantic::Ordinary,
                            ..
                        } => {
                            let Some(cname) = interns.str(*link_name) else {
                                continue 'cand;
                            };
                            let mut matched = false;
                            for (arg_idx, &arg) in args.iter().enumerate() {
                                if arg == cur {
                                    if arg_idx >= 64 {
                                        continue 'cand;
                                    }
                                    matched = true;
                                    deps.insert(Offset0CallDep {
                                        callee: JsName::new(cname.to_owned()),
                                        arg_idx: arg_idx as u8,
                                    });
                                }
                            }
                            if !matched {
                                continue 'cand;
                            }
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        _ => continue 'cand,
                    },
                }
            }
        }
        out.push(Offset0ParamSummary {
            param_idx: param_idx as u8,
            writes,
            deps: deps.into_iter().collect(),
        });
    }
    out
}

/// Solves the whole-program monotone greatest fixpoint for offset-0-only pointer parameters,
/// returning `(offset0_only_read, offset0_only_rw)`.
pub(in crate::analysis::heap) fn solve_offset0_only_params_from_summaries<'a>(
    fn_items: impl IntoIterator<Item = (&'a JsName, &'a [Offset0ParamSummary])>,
) -> (BTreeMap<JsName, u64>, BTreeMap<JsName, u64>) {
    let mut fns: Vec<(&'a JsName, &'a [Offset0ParamSummary])> = Vec::new();
    let mut read_map: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut rw_map: BTreeMap<JsName, u64> = BTreeMap::new();
    for (name, params) in fn_items {
        if params.is_empty() {
            continue;
        }
        let mut init_read = 0u64;
        let mut init_rw = 0u64;
        for p in params {
            if p.param_idx >= 64 {
                continue;
            }
            let bit = 1u64 << p.param_idx;
            init_rw |= bit;
            if !p.writes {
                init_read |= bit;
            }
        }
        if init_rw != 0 {
            rw_map.insert(name.clone(), init_rw);
            if init_read != 0 {
                read_map.insert(name.clone(), init_read);
            }
            fns.push((name, params));
        }
    }
    loop {
        let mut changed = false;
        for &(name, params) in &fns {
            let cur_rw = rw_map.get(name).copied().unwrap_or(0);
            let cur_read = read_map.get(name).copied().unwrap_or(0);
            if cur_rw == 0 {
                continue;
            }
            let mut next_rw = cur_rw;
            let mut next_read = cur_read;
            for p in params {
                if p.param_idx >= 64 {
                    continue;
                }
                let bit = 1u64 << p.param_idx;
                if (cur_rw & bit) == 0 {
                    continue;
                }
                let rw_ok = p.deps.iter().all(|d| {
                    d.arg_idx < 64
                        && (rw_map.get(&d.callee).copied().unwrap_or(0) & (1u64 << d.arg_idx)) != 0
                });
                if !rw_ok {
                    next_rw &= !bit;
                    next_read &= !bit;
                } else if (cur_read & bit) != 0 {
                    let read_ok = p.deps.iter().all(|d| {
                        d.arg_idx < 64
                            && (read_map.get(&d.callee).copied().unwrap_or(0) & (1u64 << d.arg_idx))
                                != 0
                    });
                    if !read_ok {
                        next_read &= !bit;
                    }
                }
            }
            if next_rw != cur_rw {
                if next_rw == 0 {
                    rw_map.remove(name);
                } else {
                    rw_map.insert(name.clone(), next_rw);
                }
                changed = true;
            }
            if next_read != cur_read {
                if next_read == 0 {
                    read_map.remove(name);
                } else {
                    read_map.insert(name.clone(), next_read);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (read_map, rw_map)
}

/// Computes the whole-program [`SolvedAddrFreeRefParams`] over reachable JIR functions and
/// reachable vtables in parallel, using the exact same summary extractor and greatest-fixpoint
/// solver as ThinLTO `partition_facts`.
pub(in crate::analysis::heap) fn compute_addr_free_ref_params_with_vtables(
    jir_items: &[(&JsName, &LinkItem, &Func, &Interns)],
    reachable_vtables: &[((TypeId, Option<DefinitionId>), &LinkItem)],
    std_crate_ids: &BTreeSet<u64>,
) -> SolvedAddrFreeRefParams {
    if jir_items.is_empty() && reachable_vtables.is_empty() {
        return SolvedAddrFreeRefParams {
            std_crate_ids: std_crate_ids.clone(),
            ..SolvedAddrFreeRefParams::default()
        };
    }
    let extracted: Vec<(&JsName, Vec<AddrFreeParamSummary>, Vec<Offset0ParamSummary>)> =
        if jir_items.is_empty() {
            Vec::new()
        } else {
            let n_chunks = (crate::par::num_threads() * 4).clamp(1, jir_items.len());
            let chunk_size = jir_items.len().div_ceil(n_chunks);
            let chunks: Vec<std::ops::Range<usize>> = (0..jir_items.len())
                .step_by(chunk_size)
                .map(|start| start..(start + chunk_size).min(jir_items.len()))
                .collect();
            type FuncParamSummaries<'b> = (
                &'b JsName,
                Vec<AddrFreeParamSummary>,
                Vec<Offset0ParamSummary>,
            );
            let partials: Vec<Vec<FuncParamSummaries<'_>>> = crate::par::map(&chunks, |r| {
                let mut local = Vec::new();
                for &(name, item, func, interns) in &jir_items[r.clone()] {
                    let params = extract_func_addr_free_ref_param_summaries(
                        item,
                        func,
                        interns,
                        std_crate_ids,
                    );
                    let off0 = extract_func_offset0_only_param_summaries(item, func, interns);
                    if !params.is_empty() || !off0.is_empty() {
                        local.push((name, params, off0));
                    }
                }
                local
            });
            partials.into_iter().flatten().collect()
        };
    let extracted_vtables: Vec<(UnsizeVtableKey, Vec<AddrFreeParamSummary>)> = reachable_vtables
        .iter()
        .filter_map(|&(key, item)| {
            let params = extract_vtable_addr_free_param_summaries(item);
            (!params.is_empty()).then_some((key, params))
        })
        .collect();
    let mut solved = solve_addr_free_ref_params_from_summaries_with_vtables(
        extracted.iter().map(|(name, ps, _)| (*name, ps.as_slice())),
        extracted_vtables
            .iter()
            .map(|(key, ps)| (*key, ps.as_slice())),
    );
    let (offset0_only_read, offset0_only_rw) = solve_offset0_only_params_from_summaries(
        extracted
            .iter()
            .map(|(name, _, off0)| (*name, off0.as_slice())),
    );
    solved.offset0_only_read = offset0_only_read;
    solved.offset0_only_rw = offset0_only_rw;
    solved.std_crate_ids = std_crate_ids.clone();
    solved
}

/// Computes the whole-program [`AddrFreeRefParams`] over reachable JIR items without vtables.
#[cfg(test)]
pub(in crate::analysis::heap) fn compute_addr_free_ref_params(
    jir_items: &[(&JsName, &LinkItem, &Func, &Interns)],
) -> AddrFreeRefParams {
    compute_addr_free_ref_params_with_vtables(jir_items, &[], &BTreeSet::new()).params
}

#[cfg(test)]
mod slice_sort_cmp_tests {
    use super::*;
    use crate::item::LinkJir;
    use mires_jir_ssa::repr::{FuncBuilder, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::AllocatorProvider;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, BinaryOp, FnBody, ItemId, Signature};
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeKind,
    };
    use mires_object::object::Linkage;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    fn mk_cmp_fixture(
        name: &str,
        semantic: BodySemantic,
        expose_addr: bool,
    ) -> (JsName, LinkItem, Func, Interns) {
        const T_I32: TypeId = TypeId(1);
        const T_REF_I32: TypeId = TypeId(2);
        const T_USIZE: TypeId = TypeId(3);
        const T_ORD: TypeId = TypeId(4);
        const T_RAW_I32: TypeId = TypeId(5);

        let mut interns = Interns::new();
        let mk_int = |id, signed, width, bytes| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(bytes, NonZeroU64::new(bytes).expect("non-zero")),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                shape: JsShape::Int(IntFacts { signed, width }),
                ..JsFacts::plain(id)
            },
        };
        interns.intern_type(mk_int(T_I32, true, IntWidth::W32, 4));
        interns.intern_type(TypeDescriptor {
            id: T_REF_I32,
            name: None,
            kind: TypeKind::Reference {
                pointee: T_I32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts::plain(T_REF_I32),
        });
        interns.intern_type(mk_int(T_USIZE, false, IntWidth::W32, 4));
        interns.intern_type(mk_int(T_ORD, true, IntWidth::W8, 1));
        interns.intern_type(TypeDescriptor {
            id: T_RAW_I32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: T_I32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts::plain(T_RAW_I32),
        });

        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 77,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: vec![T_USIZE, T_REF_I32, T_REF_I32],
            result: T_ORD,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item_id, sig.clone());
        let entry = FuncBuilder::ENTRY;
        let _cap = b.param(T_USIZE, OriginId(0));
        let pa = b.param(T_REF_I32, OriginId(0));
        let pb = b.param(T_REF_I32, OriginId(0));
        let ord = if expose_addr {
            let raw_a = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: pa,
                    from: T_REF_I32,
                    to: T_RAW_I32,
                },
                T_RAW_I32,
                OriginId(0),
            );
            let addr_a = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: raw_a,
                    from: T_RAW_I32,
                    to: T_USIZE,
                },
                T_USIZE,
                OriginId(0),
            );
            let vb = b.op(entry, OpKind::Deref(pb), T_I32, OriginId(0));
            let vb_u = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: vb,
                    from: T_I32,
                    to: T_USIZE,
                },
                T_USIZE,
                OriginId(0),
            );
            b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Cmp,
                    l: addr_a,
                    r: vb_u,
                    ty: T_USIZE,
                },
                T_ORD,
                OriginId(0),
            )
        } else {
            let va = b.op(entry, OpKind::Deref(pa), T_I32, OriginId(0));
            let vb = b.op(entry, OpKind::Deref(pb), T_I32, OriginId(0));
            b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Cmp,
                    l: va,
                    r: vb,
                    ty: T_I32,
                },
                T_ORD,
                OriginId(0),
            )
        };
        b.terminate(entry, RTerm::Return(Some(ord)));
        let func = b.finish();

        let body = Body::Function(FnBody {
            item: item_id,
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic,
        });
        let js_name = JsName::new(name.to_owned());
        let linkage = Linkage::rooted(name.into());
        let summary =
            crate::jir::summary::ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
                .with_kind(ItemKind::Fn)
                .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
            Arc::new(interns.clone()),
        );
        let link_item = LinkItem {
            name: js_name.clone(),
            kind: ItemKind::Fn,
            crate_name: "test".to_owned(),
            debug_path: name.to_owned(),
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage,
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir,
        };
        (js_name, link_item, func, interns)
    }

    #[test]
    fn slice_sort_cmp_body_is_analyzed_while_slice_sort_stays_short_circuited() {
        let (clean_name, clean_item, clean_func, clean_interns) = mk_cmp_fixture(
            "mires_sort_cmp_clean",
            BodySemantic::Standard(StandardOperation::SliceSortCmp),
            false,
        );
        let (addr_name, addr_item, addr_func, addr_interns) = mk_cmp_fixture(
            "mires_sort_cmp_addr",
            BodySemantic::Standard(StandardOperation::SliceSortCmp),
            true,
        );
        let (sort_name, sort_item, sort_func, sort_interns) = mk_cmp_fixture(
            "mires_slice_sort_body",
            BodySemantic::Standard(StandardOperation::SliceSort),
            false,
        );

        let solved = compute_addr_free_ref_params(&[
            (&clean_name, &clean_item, &clean_func, &clean_interns),
            (&addr_name, &addr_item, &addr_func, &addr_interns),
            (&sort_name, &sort_item, &sort_func, &sort_interns),
        ]);

        assert!(
            solved.lookup(clean_name.as_str(), 1) == StdOpArgAddrMode::NoAddrNoRet
                && solved.lookup(clean_name.as_str(), 2) == StdOpArgAddrMode::NoAddrNoRet,
            "clean SliceSortCmp body must prove NoAddrNoRet on both (&T, &T) params"
        );
        assert!(
            solved.lookup(addr_name.as_str(), 1) != StdOpArgAddrMode::NoAddrNoRet
                && solved.lookup(addr_name.as_str(), 2) == StdOpArgAddrMode::NoAddrNoRet,
            "SliceSortCmp observing param 1 address must fail closed on param 1 while keeping clean param 2"
        );
        assert!(
            solved.lookup(sort_name.as_str(), 1) != StdOpArgAddrMode::NoAddrNoRet
                && solved.lookup(sort_name.as_str(), 2) != StdOpArgAddrMode::NoAddrNoRet,
            "SliceSort itself must remain short-circuited conservatively"
        );
    }
}
