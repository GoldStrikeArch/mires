//! Provenance and non-escape audits for detached per-key inner `MemoCache` slot arrays.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Func, Op, OpKind, PreAbi, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{CallSemantic, CastKind};
use crate::opt::memo_slots::call_host_intrinsic;

use super::super::common::*;
use super::helpers::{
    for_each_cell_trivial_alias, forward_trivial_alias_result, is_fresh_detached_array_val,
    is_new_js_global_call, js_arg_method_name, unique_cell_store_val, unwrap_trivial_value,
};
use super::private_cache::PrivateCacheIndex;

pub(in super::super) fn is_retrieved_sub_cache_slot(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    private_caches: &PrivateCacheIndex,
    fname: &JsName,
    v: ValueId,
) -> bool {
    let types = &interns.types;
    let u = unwrap_trivial_value(func, interns, defs, v, |_| false);
    let Some((bi, oi)) = defs[u] else {
        return false;
    };
    let Some(op) = func.blocks[bi].op(oi) else {
        return false;
    };
    let OpKind::Call { args, .. } = &op.kind else {
        return false;
    };
    if call_host_intrinsic(op, interns) != Some(HostIntrinsic::SlotGet) || args.len() != 2 {
        return false;
    }
    if const_u32_val(func, types, defs, args[1]).is_none() {
        return false;
    }
    // `subs = SlotGet(prev_entry, 1)` where `(fname, prev_entry)` is in `private_caches.retrieved_entries`.
    let subs_u = unwrap_trivial_value(func, interns, defs, args[0], |_| false);
    let Some((sbi, soi)) = defs[subs_u] else {
        return false;
    };
    let Some(sop) = func.blocks[sbi].op(soi) else {
        return false;
    };
    let OpKind::Call { args: sargs, .. } = &sop.kind else {
        return false;
    };
    if call_host_intrinsic(sop, interns) != Some(HostIntrinsic::SlotGet) || sargs.len() != 2 {
        return false;
    }
    if const_u32_val(func, types, defs, sargs[1]) != Some(1) {
        return false;
    }
    let prev_u = unwrap_trivial_value(func, interns, defs, sargs[0], |cand| {
        private_caches
            .retrieved_entries
            .values()
            .any(|set| set.contains(&(fname.clone(), cand)))
    });
    private_caches
        .retrieved_entries
        .values()
        .any(|set| set.contains(&(fname.clone(), prev_u)))
}

fn is_pure_entry_inner_helper_body(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    cf: &Func,
    ci: &Interns,
) -> bool {
    let types = &ci.types;
    for blk in &cf.blocks {
        for cop in blk.all_ops() {
            match &cop.kind {
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Field { .. }
                | OpKind::Cast { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::Deref(_)
                | OpKind::Discriminant(_)
                | OpKind::Unary { .. }
                | OpKind::Binary { .. } => {}
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, ci) => {}
                OpKind::Call {
                    callee,
                    args: cargs,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(cop, ci) {
                        if !matches!(
                            intr,
                            HostIntrinsic::SlotGet
                                | HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::IsUndefined
                                | HostIntrinsic::IsNull
                                | HostIntrinsic::StrictEq
                                | HostIntrinsic::Once
                                | HostIntrinsic::Init
                                | HostIntrinsic::ArrLit
                                | HostIntrinsic::Undefined
                                | HostIntrinsic::Null
                        ) {
                            return false;
                        }
                    } else if is_new_js_global_call(cop, ci, "Array")
                        || js_arg_method_name(cop, ci).as_deref() == Some("fill")
                    {
                    } else if matches!(semantic, CallSemantic::Ordinary)
                        && cargs.iter().all(|&a| types.is_zst(cf.values[a].ty))
                    {
                        // Allow zero-arg/ZST-arg sentinel helper calls (`memo_sentinel()`).
                        if !matches!(callee, RCallee::Direct { .. }) {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

/// Caller IR bundle passed to [`is_entry_inner_cache_helper_call`].
#[derive(Clone, Copy)]
pub(in super::super) struct InnerCacheCaller<'a> {
    pub(in super::super) name: &'a JsName,
    pub(in super::super) func: &'a Func,
    pub(in super::super) interns: &'a Interns,
    pub(in super::super) defs: &'a IndexVec<ValueId, Option<(RBlockId, usize)>>,
}

/// Recognizes an uninlined `KeyedCache::entry_inner_cache(prev_entry, sub_idx, size) -> MemoCache`
/// helper call whose `prev_entry` is a verified retrieved entry from `private_caches` and whose
/// body returns ONLY `prev_entry[1][sub_idx]` or a freshly allocated detached `new Array(size)`.
pub(in super::super) fn is_entry_inner_cache_helper_call(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    caller: InnerCacheCaller<'_>,
    private_caches: &PrivateCacheIndex,
    v: ValueId,
) -> bool {
    let InnerCacheCaller {
        name: caller_fn,
        func: caller_f,
        interns: caller_interns,
        defs: caller_defs,
    } = caller;
    let u = unwrap_trivial_value(caller_f, caller_interns, caller_defs, v, |_| false);
    let Some((bi, oi)) = caller_defs[u] else {
        return false;
    };
    let Some(op) = caller_f.blocks[bi].op(oi) else {
        return false;
    };
    let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    else {
        return false;
    };
    if args.len() != 3
        || const_u32_val(caller_f, &caller_interns.types, caller_defs, args[1]).is_none()
    {
        return false;
    }
    let prev_u = unwrap_trivial_value(caller_f, caller_interns, caller_defs, args[0], |cand| {
        private_caches
            .retrieved_entries
            .values()
            .any(|set| set.contains(&(caller_fn.clone(), cand)))
    });
    if !private_caches
        .retrieved_entries
        .values()
        .any(|set| set.contains(&(caller_fn.clone(), prev_u)))
    {
        return false;
    }
    let Some(cs) = caller_interns.str(*link_name) else {
        return false;
    };
    let cname = JsName::new(cs.to_owned());
    let (Some(Ok(cf)), Some(ci)) = (
        funcs.get(&cname),
        table.get(&cname).and_then(|it| it.jir.interns()),
    ) else {
        return false;
    };
    if cf.params().len() != 3 || !is_pure_entry_inner_helper_body(funcs, cf, ci) {
        return false;
    }
    let types = &ci.types;
    let du = build_defs_and_uses(cf);
    let p0 = cf.params()[0];
    let p1 = cf.params()[1];

    // Collect every value that is `SlotGet(SlotGet(p0, 1), p1)`.
    let is_p0 = |val: ValueId| unwrap_trivial_value(cf, ci, &du.defs, val, |x| x == p0) == p0;
    let is_p1 = |val: ValueId| unwrap_trivial_value(cf, ci, &du.defs, val, |x| x == p1) == p1;
    let is_subs_slot = |val: ValueId| -> bool {
        let su = unwrap_trivial_value(cf, ci, &du.defs, val, |_| false);
        let Some((sbi, soi)) = du.defs[su] else {
            return false;
        };
        let Some(sop) = cf.blocks[sbi].op(soi) else {
            return false;
        };
        let OpKind::Call { args: sargs, .. } = &sop.kind else {
            return false;
        };
        call_host_intrinsic(sop, ci) == Some(HostIntrinsic::SlotGet)
            && sargs.len() == 2
            && is_p0(sargs[0])
            && const_u32_val(cf, types, &du.defs, sargs[1]) == Some(1)
    };
    let is_existing_inner = |val: ValueId| -> bool {
        let eu = unwrap_trivial_value(cf, ci, &du.defs, val, |_| false);
        let Some((ebi, eoi)) = du.defs[eu] else {
            return false;
        };
        let Some(eop) = cf.blocks[ebi].op(eoi) else {
            return false;
        };
        let OpKind::Call { args: eargs, .. } = &eop.kind else {
            return false;
        };
        call_host_intrinsic(eop, ci) == Some(HostIntrinsic::SlotGet)
            && eargs.len() == 2
            && is_subs_slot(eargs[0])
            && is_p1(eargs[1])
    };

    // Walk backwards from every `Return(Some(rv))` through trivial ops & block params, proving
    // every root is either `existing_inner` (`p0[1][p1]`) or `is_fresh_detached_array_val`.
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    let mut work: Vec<ValueId> = Vec::new();
    let mut saw_ret = false;
    for blk in &cf.blocks {
        if let RTerm::Return(Some(rv)) = blk.term {
            saw_ret = true;
            if visited.insert(rv) {
                work.push(rv);
            }
        }
    }
    if !saw_ret {
        return false;
    }
    while let Some(cur) = work.pop() {
        if visited.len() > 64 {
            return false;
        }
        let ucur = unwrap_trivial_value(cf, ci, &du.defs, cur, |_| false);
        if is_fresh_detached_array_val(cf, ci, &du.defs, ucur) || is_existing_inner(ucur) {
            continue;
        }
        let mut found_bp = false;
        for (bbi, bblk) in cf.blocks.iter_enumerated() {
            if let Some(pos) = bblk.params.iter().position(|&p| p == ucur) {
                found_bp = true;
                if bbi == RBlockId(0) {
                    return false;
                }
                let mut any_edge = false;
                for pblk in &cf.blocks {
                    pblk.term.for_each_target(|t| {
                        if t.block == bbi {
                            if let Some(&arg) = t.args.get(pos) {
                                any_edge = true;
                                if visited.insert(arg) {
                                    work.push(arg);
                                }
                            }
                        }
                    });
                }
                if !any_edge {
                    return false;
                }
                break;
            }
        }
        if !found_bp {
            return false;
        }
    }
    true
}

struct SlotAliasWalkState {
    aliases: BTreeSet<ValueId>,
    visited_cells: BTreeSet<CellId>,
    q: Vec<ValueId>,
    param_roots: BTreeSet<usize>,
    non_param_roots: BTreeSet<ValueId>,
}

impl SlotAliasWalkState {
    fn push(&mut self, v: ValueId) {
        if self.aliases.insert(v) {
            self.q.push(v);
        }
    }

    fn walk_backward(
        &mut self,
        func: &Func,
        interns: &Interns,
        du: &DefsAndUses,
        v: ValueId,
    ) -> bool {
        let types = &interns.types;
        if let Some((bi, oi)) = du.defs[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => self.push(*s),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } => self.push(*s),
                OpKind::Aggregate { fields, .. } => {
                    if let Some((f, _)) = single_non_zst_field(types, func.values[v].ty) {
                        let Some(&inner) = fields.get(f as usize) else {
                            return false;
                        };
                        self.push(inner);
                    } else {
                        self.non_param_roots.insert(v);
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    if single_non_zst_field(types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field)
                    {
                        self.push(*base);
                    } else {
                        self.non_param_roots.insert(v);
                    }
                }
                OpKind::CellLoad(c) => {
                    let Some(sv) = unique_cell_store_val(func, *c) else {
                        return false;
                    };
                    self.push(sv);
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
                } if is_single_field_proj_path(types, func.cells[*c].ty, path) => {
                    let Some(sv) = unique_cell_store_val(func, *c) else {
                        return false;
                    };
                    self.push(sv);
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
                } if is_single_field_proj_path(types, func.values[*s].ty, path) => self.push(*s),
                OpKind::Call { args, .. }
                    if matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) && args.len() == 1 =>
                {
                    self.push(args[0]);
                }
                _ => {
                    self.non_param_roots.insert(v);
                }
            }
            return true;
        }
        if let Some(pos) = func.params().iter().position(|&p| p == v) {
            self.param_roots.insert(pos);
            return true;
        }
        // Non-entry block param: pull in every predecessor edge argument.
        let mut found_bp = false;
        let mut incoming = Vec::new();
        for (bi, blk) in func.blocks.iter_enumerated() {
            if let Some(pidx) = blk.params.iter().position(|&p| p == v) {
                found_bp = true;
                for pred in &func.blocks {
                    pred.term.for_each_target(|t| {
                        if t.block == bi {
                            if let Some(&arg) = t.args.get(pidx) {
                                incoming.push(arg);
                            }
                        }
                    });
                }
            }
        }
        if !found_bp {
            return false;
        }
        for arg in incoming {
            self.push(arg);
        }
        true
    }

    fn walk_forward(&mut self, func: &Func, interns: &Interns, du: &DefsAndUses, v: ValueId) {
        if du.term_uses[v] {
            let mut params = Vec::new();
            for blk in &func.blocks {
                blk.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                params.push(param);
                            }
                        }
                    }
                });
            }
            for param in params {
                self.push(param);
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                continue;
            };
            if let OpKind::CellStore { cell, v: value } = &op.kind {
                if *value == v && self.visited_cells.insert(*cell) {
                    let mut cell_res = Vec::new();
                    for_each_cell_trivial_alias(func, &interns.types, *cell, |res| {
                        cell_res.push(res);
                    });
                    for res in cell_res {
                        self.push(res);
                    }
                }
                continue;
            }
            if let Some(res) = forward_trivial_alias_result(func, interns, op, v) {
                self.push(res);
            }
        }
    }
}

pub(in super::super) fn collect_local_slot_array_aliases(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    seed: ValueId,
) -> Option<(BTreeSet<ValueId>, BTreeSet<usize>, BTreeSet<ValueId>)> {
    let mut state = SlotAliasWalkState {
        aliases: BTreeSet::from([seed]),
        visited_cells: BTreeSet::new(),
        q: vec![seed],
        param_roots: BTreeSet::new(),
        non_param_roots: BTreeSet::new(),
    };
    while let Some(v) = state.q.pop() {
        if state.aliases.len() > 64 {
            return None;
        }
        if !state.walk_backward(func, interns, du, v) {
            return None;
        }
        state.walk_forward(func, interns, du, v);
    }
    Some((state.aliases, state.param_roots, state.non_param_roots))
}

pub(in super::super) fn verify_entry_stored_only_in_private_cache(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    func_cache: &mut BTreeMap<JsName, DefsAndUses>,
    private_caches: &PrivateCacheIndex,
    start_fn: &JsName,
    entry_val: ValueId,
) -> bool {
    let mut visited: BTreeSet<(JsName, ValueId)> = BTreeSet::from([(start_fn.clone(), entry_val)]);
    let mut work: Vec<(JsName, ValueId)> = vec![(start_fn.clone(), entry_val)];
    while let Some((fname, val)) = work.pop() {
        if visited.len() > 64 {
            return false;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&fname),
            table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            return false;
        };
        let types = &interns.types;
        if !func_cache.contains_key(&fname) {
            func_cache.insert(fname.clone(), build_defs_and_uses(func));
        }
        let du = &func_cache[&fname];
        if du.term_uses[val] {
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == val => return false,
                    RTerm::Switch { scrut, .. } if *scrut == val => return false,
                    _ => {}
                }
                let mut ok = true;
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                if visited.insert((fname.clone(), param)) {
                                    work.push((fname.clone(), param));
                                }
                            } else {
                                ok = false;
                            }
                        }
                    }
                });
                if !ok {
                    return false;
                }
            }
        }
        let uses_copy: Vec<(RBlockId, usize)> = du.uses[val].clone();
        for (bi, oi) in uses_copy {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == val => {
                    let Some(res) = op.result else { return false };
                    if visited.insert((fname.clone(), res)) {
                        work.push((fname.clone(), res));
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, func.values[res].ty)
                        .is_some_and(|(f, _)| fields.get(f as usize) == Some(&val))
                    {
                        if visited.insert((fname.clone(), res)) {
                            work.push((fname.clone(), res));
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == val => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field)
                    {
                        if visited.insert((fname.clone(), res)) {
                            work.push((fname.clone(), res));
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Drop { glue, .. } => {
                    if !is_noop_drop_glue(glue, funcs, interns) {
                        return false;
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
                            HostIntrinsic::Erase | HostIntrinsic::Read
                                if args.as_slice() == [val] =>
                            {
                                let Some(res) = op.result else { return false };
                                if visited.insert((fname.clone(), res)) {
                                    work.push((fname.clone(), res));
                                }
                            }
                            HostIntrinsic::SlotSet if args.len() == 3 && args[2] == val => {
                                let ok = private_caches
                                    .array_stores
                                    .contains_key(&(fname.clone(), args[0]))
                                    || (private_caches
                                        .boxed_entry_stores
                                        .contains_key(&(fname.clone(), args[0]))
                                        && const_u32_val(
                                            func,
                                            types,
                                            &func_cache[&fname].defs,
                                            args[1],
                                        ) == Some(1));
                                if !ok {
                                    return false;
                                }
                            }
                            HostIntrinsic::ArrLit if args.contains(&val) => {
                                let Some(res) = op.result else { return false };
                                let du_now = &func_cache[&fname];
                                if !du_now.term_uses[res]
                                    && !du_now.uses[res].is_empty()
                                    && args.len() == 2
                                    && args[1] == val
                                    && args[0] != val
                                    && du_now.uses[res].iter().all(|&(mbi, moi)| {
                                        func.blocks[mbi].op(moi).is_some_and(|mop| {
                                            let OpKind::Call { args: margs, .. } = &mop.kind else {
                                                return false;
                                            };
                                            margs.len() == 3
                                                && margs[2] == res
                                                && js_arg_method_name(mop, interns).as_deref()
                                                    == Some("set")
                                                && private_caches
                                                    .map_stores
                                                    .contains_key(&(fname.clone(), margs[0]))
                                        })
                                    })
                                {
                                    continue;
                                }
                                if visited.insert((fname.clone(), res)) {
                                    work.push((fname.clone(), res));
                                }
                            }
                            _ => return false,
                        }
                        continue;
                    }
                    if semantic.is_host() {
                        return false;
                    }
                    if !private_caches
                        .call_site_kc_slots
                        .contains_key(&(fname.clone(), bi, oi))
                    {
                        return false;
                    }
                    let RCallee::Direct { link_name, .. } = callee else {
                        return false;
                    };
                    let Some(cs) = interns.str(*link_name) else {
                        return false;
                    };
                    let cname = JsName::new(cs.to_owned());
                    let Some(Ok(cf)) = funcs.get(&cname) else {
                        return false;
                    };
                    for (pos, &arg) in args.iter().enumerate() {
                        if arg == val {
                            let Some(&param) = cf.params().get(pos) else {
                                return false;
                            };
                            if visited.insert((cname.clone(), param)) {
                                work.push((cname.clone(), param));
                            }
                        }
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

pub(super) type InnerSlotGets = BTreeMap<usize, Vec<(JsName, ValueId)>>;
pub(super) type InnerCacheMemo = BTreeMap<(JsName, ValueId, u32), Option<InnerSlotGets>>;

pub(super) struct InnerSlotArrayAuditEnv<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    pub(super) private_caches: &'a PrivateCacheIndex,
    pub(super) stacks: &'a CallStackPool,
}

fn check_alias_no_escape_term(func: &Func, du: &DefsAndUses, alias: ValueId) -> bool {
    if !du.term_uses[alias] {
        return true;
    }
    for blk in &func.blocks {
        match &blk.term {
            RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == alias => return false,
            RTerm::Switch { scrut, .. } if *scrut == alias => return false,
            _ => {}
        }
    }
    true
}

/// Checks whether a non-call op using a slot-array `alias` is a harmless forwarding/view/drop op.
/// Returns `Some(true)` if handled & safe, `Some(false)` if rejected, or `None` for `OpKind::Call`.
fn check_common_slot_alias_non_call(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    func: &Func,
    interns: &Interns,
    aliases: &BTreeSet<ValueId>,
    alias: ValueId,
    op: &Op,
) -> Option<bool> {
    match &op.kind {
        OpKind::Copy(_) | OpKind::Move(_) | OpKind::Deref(_) | OpKind::CellStore { .. } => {
            Some(true)
        }
        OpKind::Cast {
            kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
            ..
        } => Some(true),
        OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => Some(
            is_single_field_proj_path(&interns.types, func.values[alias].ty, path),
        ),
        OpKind::Aggregate { .. } | OpKind::Field { .. } => {
            Some(op.result.is_some_and(|r| aliases.contains(&r)))
        }
        OpKind::Drop { glue, .. } => Some(is_noop_drop_glue(glue, funcs, interns)),
        OpKind::Call { .. } => None,
        _ => Some(false),
    }
}

struct CallerFnCtx<'a> {
    fn_name: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
}

impl<'a> InnerSlotArrayAuditEnv<'a> {
    fn is_valid_non_param_root(
        &self,
        func: &Func,
        interns: &Interns,
        defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
        fname: &JsName,
        r: ValueId,
    ) -> bool {
        is_fresh_detached_array_val(func, interns, defs, r)
            || is_retrieved_sub_cache_slot(func, interns, defs, self.private_caches, fname, r)
            || is_entry_inner_cache_helper_call(
                self.table,
                self.funcs,
                InnerCacheCaller {
                    name: fname,
                    func,
                    interns,
                    defs,
                },
                self.private_caches,
                r,
            )
    }

    fn audit_local_alias_uses(
        &self,
        fname: &JsName,
        func: &Func,
        interns: &Interns,
        du: &DefsAndUses,
        aliases: &BTreeSet<ValueId>,
    ) -> Option<InnerSlotGets> {
        let mut slot_gets: InnerSlotGets = BTreeMap::new();
        for &a in aliases {
            if !check_alias_no_escape_term(func, du, a) {
                return None;
            }
            for &(bi, oi) in &du.uses[a] {
                let op = func.blocks[bi].op(oi)?;
                if let Some(ok) =
                    check_common_slot_alias_non_call(self.funcs, func, interns, aliases, a, op)
                {
                    if !ok {
                        return None;
                    }
                    continue;
                }
                let OpKind::Call { args, .. } = &op.kind else {
                    return None;
                };
                match call_host_intrinsic(op, interns) {
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.as_slice() == [a] => {}
                    Some(
                        HostIntrinsic::StrictEq
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull,
                    ) => {}
                    Some(HostIntrinsic::SlotGet) if args.len() == 2 && args[0] == a => {
                        let idx = const_u32_val(func, &interns.types, &du.defs, args[1])?;
                        if let Some(res) = op.result {
                            slot_gets.entry(idx).or_default().push((fname.clone(), res));
                        }
                    }
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3 && args[0] == a && args[2] != a =>
                    {
                        const_u32_val(func, &interns.types, &du.defs, args[1])?;
                    }
                    _ => return None,
                }
            }
        }
        Some(slot_gets)
    }

    fn audit_caller_param_roots(
        &self,
        func_cache: &mut BTreeMap<JsName, DefsAndUses>,
        callee_fn: &JsName,
        stack: u32,
        param_roots: &BTreeSet<usize>,
    ) -> bool {
        let Some(frame) = self.stacks.top(stack).cloned() else {
            return false;
        };
        let (Some(Ok(caller_f)), Some(caller_interns)) = (
            self.funcs.get(&frame.caller_fn),
            self.table
                .get(&frame.caller_fn)
                .and_then(|it| it.jir.interns()),
        ) else {
            return false;
        };
        if !func_cache.contains_key(&frame.caller_fn) {
            func_cache.insert(frame.caller_fn.clone(), build_defs_and_uses(caller_f));
        }
        let Some(call_op) = caller_f.blocks[frame.call_bi].op(frame.call_oi) else {
            return false;
        };
        let OpKind::Call {
            args: call_args, ..
        } = &call_op.kind
        else {
            return false;
        };

        for &param_pos in param_roots {
            let Some(&arg_val) = call_args.get(param_pos) else {
                return false;
            };
            let Some((c_aliases, c_param_roots, c_non_param_roots)) =
                collect_local_slot_array_aliases(
                    caller_f,
                    caller_interns,
                    &func_cache[&frame.caller_fn],
                    arg_val,
                )
            else {
                return false;
            };
            if !c_param_roots.is_empty() {
                return false;
            }
            let caller_ctx = CallerFnCtx {
                fn_name: &frame.caller_fn,
                func: caller_f,
                interns: caller_interns,
                du: &func_cache[&frame.caller_fn],
            };
            let Some(entries_to_verify) = self.audit_caller_arg_aliases(
                &caller_ctx,
                callee_fn,
                param_pos,
                &c_aliases,
                &c_non_param_roots,
            ) else {
                return false;
            };
            for entry_v in entries_to_verify {
                if !verify_entry_stored_only_in_private_cache(
                    self.table,
                    self.funcs,
                    func_cache,
                    self.private_caches,
                    &frame.caller_fn,
                    entry_v,
                ) {
                    return false;
                }
            }
        }
        true
    }

    fn audit_caller_arg_aliases(
        &self,
        caller: &CallerFnCtx<'_>,
        callee_fn: &JsName,
        param_pos: usize,
        c_aliases: &BTreeSet<ValueId>,
        c_non_param_roots: &BTreeSet<ValueId>,
    ) -> Option<Vec<ValueId>> {
        let caller_fn = caller.fn_name;
        let caller_f = caller.func;
        let caller_interns = caller.interns;
        let cdu = caller.du;
        for &r in c_non_param_roots {
            if !self.is_valid_non_param_root(caller_f, caller_interns, &cdu.defs, caller_fn, r) {
                return None;
            }
        }
        let mut entries_to_verify: Vec<ValueId> = Vec::new();
        for &ca in c_aliases {
            if !check_alias_no_escape_term(caller_f, cdu, ca) {
                return None;
            }
            for &(cbi, coi) in &cdu.uses[ca] {
                let cop = caller_f.blocks[cbi].op(coi)?;
                if let Some(ok) = check_common_slot_alias_non_call(
                    self.funcs,
                    caller_f,
                    caller_interns,
                    c_aliases,
                    ca,
                    cop,
                ) {
                    if !ok {
                        return None;
                    }
                    continue;
                }
                let OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } = &cop.kind
                else {
                    return None;
                };
                if let Some(intr) = call_host_intrinsic(cop, caller_interns) {
                    match intr {
                        HostIntrinsic::Erase | HostIntrinsic::Read if args.as_slice() == [ca] => {}
                        HostIntrinsic::StrictEq
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull => {}
                        HostIntrinsic::ArrLit => {
                            // `subs = ArrLit([..., inner_c, ...])` -> used ONLY in
                            // `entry = ArrLit([el, subs, ...])` stored into `private_caches`!
                            let subs_res = cop.result?;
                            if cdu.term_uses[subs_res] || cdu.uses[subs_res].is_empty() {
                                return None;
                            }
                            for &(sbi, soi) in &cdu.uses[subs_res] {
                                let sop = caller_f.blocks[sbi].op(soi)?;
                                match &sop.kind {
                                    OpKind::Drop { glue, .. } => {
                                        if !is_noop_drop_glue(glue, self.funcs, caller_interns) {
                                            return None;
                                        }
                                    }
                                    OpKind::Call { args: sargs, .. }
                                        if call_host_intrinsic(sop, caller_interns)
                                            == Some(HostIntrinsic::ArrLit)
                                            && sargs.get(1) == Some(&subs_res) =>
                                    {
                                        entries_to_verify.push(sop.result?);
                                    }
                                    _ => return None,
                                }
                            }
                        }
                        _ => return None,
                    }
                    continue;
                }
                if semantic.is_host() {
                    return None;
                }
                let RCallee::Direct { link_name, .. } = callee else {
                    return None;
                };
                if caller_interns.str(*link_name) != Some(callee_fn.as_str()) {
                    return None;
                }
                if args
                    .iter()
                    .enumerate()
                    .any(|(p, &a)| a == ca && p != param_pos)
                {
                    return None;
                }
            }
        }
        Some(entries_to_verify)
    }

    /// Fail-closed audit proving that a JS slot-array `arr_val` used in `fname` (such as a
    /// flattened component's per-key detached `MemoCache` stored inside `owner_fn`'s `KeyedCache`
    /// `entry[1]`) never escapes, is only read inside `fname`, and returns every
    /// `(fname, SlotGet_result)` per constant slot index.
    pub(super) fn audit(
        &self,
        func_cache: &mut BTreeMap<JsName, DefsAndUses>,
        memo: &mut InnerCacheMemo,
        fname: &JsName,
        arr_val: ValueId,
        stack: u32,
    ) -> Option<InnerSlotGets> {
        let key = (fname.clone(), arr_val, stack);
        if let Some(cached) = memo.get(&key) {
            return cached.clone();
        }
        // Insert `None` eagerly to prevent cycles.
        memo.insert(key.clone(), None);

        let (Some(Ok(func)), Some(interns)) = (
            self.funcs.get(fname),
            self.table.get(fname).and_then(|it| it.jir.interns()),
        ) else {
            return None;
        };
        if !func_cache.contains_key(fname) {
            func_cache.insert(fname.clone(), build_defs_and_uses(func));
        }
        let (aliases, param_roots, non_param_roots) = {
            let du = &func_cache[fname];
            collect_local_slot_array_aliases(func, interns, du, arr_val)?
        };
        {
            let du = &func_cache[fname];
            for &r in &non_param_roots {
                if !self.is_valid_non_param_root(func, interns, &du.defs, fname, r) {
                    return None;
                }
            }
        }
        let slot_gets =
            self.audit_local_alias_uses(fname, func, interns, &func_cache[fname], &aliases)?;

        if !param_roots.is_empty()
            && !self.audit_caller_param_roots(func_cache, fname, stack, &param_roots)
        {
            return None;
        }

        memo.insert(key, Some(slot_gets.clone()));
        Some(slot_gets)
    }
}
