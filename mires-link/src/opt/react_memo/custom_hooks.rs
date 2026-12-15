//! Pass 5.2: Whole-program custom-hook memoization.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use crate::analysis::callgraph;
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Dominators, Func, Op, OpKind, PreAbi, RBlock, RBlockId, RCallee,
    RTerm, Root, SwitchCase, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{CallSemantic, CastKind, ConstTree, HostPayload, ItemId, TypeId};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::call_host_intrinsic;
use crate::opt::tx::{try_rewrite_func, TxOutcome};
use crate::opt::witness;

use super::common::*;
use super::purity::*;
use super::read_only::*;
use super::MAX_CUSTOM_HOOK_DEPS;

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum DepSource {
    Value(ValueId),
    CellLoad(CellId),
}

pub(super) struct CustomHookMemoSite {
    pub(super) block: RBlockId,
    pub(super) start_oi: usize,
    pub(super) end_oi: usize,
    pub(super) deps: Vec<DepSource>,
    pub(super) out_val: ValueId,
    pub(super) out_ty: TypeId,
    pub(super) use_raw_js: bool,
}

pub(super) fn push_dep_unique(deps: &mut Vec<DepSource>, dep: DepSource) -> bool {
    if !deps.contains(&dep) {
        if deps.len() >= MAX_CUSTOM_HOOK_DEPS {
            return false;
        }
        deps.push(dep);
    }
    true
}

/// Checks whether a frame-local `cell` is initialized by a single `CellStore` dominating
/// `(site_block, site_oi)`, borrowed ONLY by `(borrow_bi, borrow_oi)`, never loaded directly,
/// and dropped only with no-op drop glue — returning that unique initializer `ValueId`.
///
/// Handles `HostBox::with_ref`'s `let mut slot = Some(f)` / `Cell<Option<F>>` wrapper pattern
/// fail-closed: any read or extra borrow of `cell` after `BoxRef` immediately rejects.
#[expect(
    clippy::too_many_arguments,
    reason = "verifies single-init dead-after-site local cell invariant for closure capture peeling"
)]
pub(super) fn unique_consumed_local_cell_init(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    doms: &Dominators,
    in_loop: &[bool],
    uses: &IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    term_uses: &IndexVec<ValueId, bool>,
    cell: CellId,
    borrow_bi: RBlockId,
    borrow_oi: usize,
    site_block: RBlockId,
    site_oi: usize,
) -> Option<ValueId> {
    let mut init_val: Option<(RBlockId, usize, ValueId)> = None;
    let mut borrow_res: Option<ValueId> = None;

    for (bi, blk) in func.blocks.iter_enumerated() {
        for (oi, op) in blk.plain_ops.iter().enumerate() {
            match &op.kind {
                OpKind::CellAlloc(c) if *c == cell => {}
                OpKind::CellStore { cell: c, v: value } if *c == cell => {
                    if init_val.is_some() || in_loop[bi.0 as usize] {
                        return None;
                    }
                    let dominates = (bi == site_block && oi < site_oi)
                        || (bi != site_block && doms.dominates(bi, site_block));
                    if !dominates {
                        return None;
                    }
                    init_val = Some((bi, oi, *value));
                }
                OpKind::CellLoad(c) if *c == cell => return None,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if *c == cell => {
                    if !is_single_field_proj_path(&interns.types, func.cells[*c].ty, path)
                        || bi != borrow_bi
                        || oi != borrow_oi
                    {
                        return None;
                    }
                    borrow_res = op.result;
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue,
                    ..
                } if *c == cell => {
                    if !is_noop_drop_glue(glue, funcs, interns) {
                        return None;
                    }
                }
                _ => {
                    // Any other op mentioning `cell` (e.g., `SpillRead` / nested cell root) fails
                    // closed.
                    let touches = match &op.kind {
                        OpKind::CellAlloc(c)
                        | OpKind::CellLoad(c)
                        | OpKind::CellStore { cell: c, .. } => *c == cell,
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            ..
                        }
                        | OpKind::Drop {
                            root: Root::Cell(c),
                            ..
                        } => *c == cell,
                        _ => false,
                    };
                    if touches {
                        return None;
                    }
                }
            }
        }
        if let Some(inv) = blk.invoke_op() {
            let touches = matches!(
                inv.kind,
                OpKind::Drop {
                    root: Root::Cell(c),
                    ..
                } if c == cell
            );
            if touches {
                if let OpKind::Drop { glue, .. } = &inv.kind {
                    if !is_noop_drop_glue(glue, funcs, interns) {
                        return None;
                    }
                }
            }
        }
    }

    let (_, _, val) = init_val?;
    let bres = borrow_res?;

    // Verify `bres` flows ONLY through pure construction ops (`Copy`/`Move`/`Aggregate`) straight
    // into `(site_block, site_oi)` and never escapes elsewhere.
    let mut visited: BTreeSet<ValueId> = BTreeSet::from([bres]);
    let mut stack: Vec<ValueId> = vec![bres];
    let mut reached_site = false;
    while let Some(v) = stack.pop() {
        if term_uses[v] {
            return None;
        }
        for &(ubi, uoi) in &uses[v] {
            if ubi == site_block && uoi == site_oi {
                reached_site = true;
                continue;
            }
            let uop = func.blocks[ubi].op(uoi)?;
            match &uop.kind {
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    ..
                } => {
                    let res = uop.result?;
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, interns) => {}
                _ => return None,
            }
        }
    }
    reached_site.then_some(val)
}

/// Recursively peels transparent wrappers, `Aggregate` structs/tuples/`Option::Some`/`Closure`
/// environments, and frame-local `Cell` borrows from an argument value `v`, extracting all
/// `strict_eq_dep_ty` dependency keys needed to soundly key a `c(N)` cache entry.
#[expect(
    clippy::too_many_arguments,
    reason = "recursive fail-closed dependency extractor over JIR-R values and local cells"
)]
pub(super) fn extract_arg_deps(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    doms: &Dominators,
    in_loop: &[bool],
    du: &DefsAndUses,
    site_block: RBlockId,
    site_oi: usize,
    mut v: ValueId,
    allow_consumed_mut_cell: bool,
    deps: &mut Vec<DepSource>,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    let types = &interns.types;
    let ty = func.values[v].ty;
    if types.is_zst(ty) {
        return true;
    }
    if is_strict_eq_dep_ty(types, ty) {
        return push_dep_unique(deps, DepSource::Value(v));
    }

    for _ in 0..8 {
        let Some((dbi, doi)) = du.defs[v] else {
            return false;
        };
        let Some(dop) = func.blocks[dbi].op(doi) else {
            return false;
        };
        match &dop.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            _ => break,
        }
    }

    let Some((dbi, doi)) = du.defs[v] else {
        return false;
    };
    let Some(op) = func.blocks[dbi].op(doi) else {
        return false;
    };
    match &op.kind {
        OpKind::Const(
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Variant { .. },
        ) => {
            if let OpKind::Const(ConstTree::Variant { fields, .. }) = &op.kind {
                fields.is_empty()
            } else {
                true
            }
        }
        OpKind::Aggregate { fields, .. } => {
            for &fv in fields {
                if !extract_arg_deps(
                    func,
                    interns,
                    funcs,
                    doms,
                    in_loop,
                    du,
                    site_block,
                    site_oi,
                    fv,
                    allow_consumed_mut_cell,
                    deps,
                    depth - 1,
                ) {
                    return false;
                }
            }
            true
        }
        OpKind::BorrowView {
            root: Root::Value(base),
            path,
            mutable,
        }
        | OpKind::RawView {
            root: Root::Value(base),
            path,
            mutable,
        } if path.is_empty() => {
            if *mutable {
                if !allow_consumed_mut_cell {
                    return false;
                }
                // Verify `base` is an unshared SSA value used only by this borrow (and noop drops)
                // and `v` flows solely into `(site_block, site_oi)`.
                if du.term_uses[*base] || du.term_uses[v] {
                    return false;
                }
                for &(bbi, boi) in &du.uses[*base] {
                    if bbi == dbi && boi == doi {
                        continue;
                    }
                    let Some(bop) = func.blocks[bbi].op(boi) else {
                        return false;
                    };
                    if !matches!(&bop.kind, OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, interns))
                    {
                        return false;
                    }
                }
                let mut bvis: BTreeSet<ValueId> = BTreeSet::from([v]);
                let mut bstack: Vec<ValueId> = vec![v];
                let mut reached = false;
                while let Some(bv) = bstack.pop() {
                    if du.term_uses[bv] {
                        return false;
                    }
                    for &(ubi, uoi) in &du.uses[bv] {
                        if ubi == site_block && uoi == site_oi {
                            reached = true;
                            continue;
                        }
                        let Some(uop) = func.blocks[ubi].op(uoi) else {
                            return false;
                        };
                        match &uop.kind {
                            OpKind::Copy(_)
                            | OpKind::Move(_)
                            | OpKind::Aggregate { .. }
                            | OpKind::Cast {
                                kind:
                                    CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                                ..
                            } => {
                                let Some(res) = uop.result else { return false };
                                if bvis.insert(res) {
                                    bstack.push(res);
                                }
                            }
                            OpKind::Drop { glue, .. }
                                if is_noop_drop_glue(glue, funcs, interns) => {}
                            _ => return false,
                        }
                    }
                }
                if !reached {
                    return false;
                }
            }
            extract_arg_deps(
                func,
                interns,
                funcs,
                doms,
                in_loop,
                du,
                site_block,
                site_oi,
                *base,
                *mutable && allow_consumed_mut_cell,
                deps,
                depth - 1,
            )
        }
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path,
            mutable,
        }
        | OpKind::RawView {
            root: Root::Cell(cell),
            path,
            mutable,
        } if is_single_field_proj_path(types, func.cells[*cell].ty, path) => {
            let cell_ty = func.cells[*cell].ty;
            if path.is_empty() && !mutable && is_strict_eq_dep_ty(types, cell_ty) {
                return push_dep_unique(deps, DepSource::CellLoad(*cell));
            }
            if *mutable && !allow_consumed_mut_cell {
                return false;
            }
            let Some(init_val) = unique_consumed_local_cell_init(
                func,
                interns,
                funcs,
                doms,
                in_loop,
                &du.uses,
                &du.term_uses,
                *cell,
                dbi,
                doi,
                site_block,
                site_oi,
            ) else {
                return false;
            };
            extract_arg_deps(
                func,
                interns,
                funcs,
                doms,
                in_loop,
                du,
                site_block,
                site_oi,
                init_val,
                allow_consumed_mut_cell,
                deps,
                depth - 1,
            )
        }
        OpKind::Call { args, .. }
            if matches!(
                call_host_intrinsic(op, interns),
                Some(HostIntrinsic::Erase | HostIntrinsic::Read)
            ) && args.len() == 1 =>
        {
            extract_arg_deps(
                func,
                interns,
                funcs,
                doms,
                in_loop,
                du,
                site_block,
                site_oi,
                args[0],
                allow_consumed_mut_cell,
                deps,
                depth - 1,
            )
        }
        _ => false,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "whole-program SCC hook discovery, render-purity classification, and transactional memo insertion"
)]
pub(super) fn memoize_custom_hooks(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> BTreeSet<JsName> {
    // Fail closed unless `react/compiler-runtime`'s `c` import is already prepared in `live`;
    // synthesizing an unprepared module import violates the linker's prepared-refs invariant.
    let c_import = JsName::new(mires_jsast::host::extern_import_name(
        "react/compiler-runtime",
        "c",
    ));
    if !live.contains(&c_import) {
        return BTreeSet::new();
    }

    let interns_map: BTreeMap<JsName, &Interns> = live
        .iter()
        .filter_map(|name| {
            let interns = table.get(name)?.jir.interns()?;
            Some((name.clone(), interns))
        })
        .collect();
    let graph = callgraph::build(funcs, &interns_map);

    // 1. Discover React hook callers bottom-up on `Callgraph::sccs`.
    let mut direct_hook: BTreeSet<JsName> = BTreeSet::new();
    let mut has_cache: BTreeSet<JsName> = BTreeSet::new();
    for name in live {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        if func_has_memo_cache(func, interns) {
            has_cache.insert(name.clone());
        }
        let calls_hook = func
            .blocks
            .iter()
            .any(|b| b.all_ops().any(|op| is_direct_react_hook_call(op, interns)));
        if calls_hook {
            direct_hook.insert(name.clone());
        }
    }

    let mut calls_react_hook: BTreeSet<JsName> = direct_hook;
    for scc in &graph.sccs {
        if scc.len() > 1 {
            continue;
        }
        let name = &scc[0];
        if graph.recursive(name) || calls_react_hook.contains(name) {
            continue;
        }
        if graph
            .callees
            .get(name)
            .is_some_and(|cs| cs.iter().any(|c| calls_react_hook.contains(c)))
        {
            calls_react_hook.insert(name.clone());
        }
    }

    let custom_hooks: Vec<JsName> = live
        .iter()
        .filter(|name| {
            calls_react_hook.contains(*name)
                && !has_cache.contains(*name)
                && !graph.recursive(name)
                && table.get(*name).is_some_and(|it| it.kind == ItemKind::Fn)
                && matches!(
                    (funcs.get(*name), interns_map.get(*name)),
                    (Some(Ok(f)), Some(&ins))
                        if calls_hook_unconditionally(f, ins, &calls_react_hook)
                )
        })
        .cloned()
        .collect();
    if custom_hooks.is_empty() {
        return BTreeSet::new();
    }

    // 2. Classify render-memoizable pure / arg-local-mutating functions bottom-up across
    //    `Callgraph::sccs`.
    let mut local_pure: BTreeMap<JsName, LocalPurityInfo> = BTreeMap::new();
    for name in live {
        if calls_react_hook.contains(name) || has_cache.contains(name) {
            continue;
        }
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        if let Some(info) = check_local_render_pure(func, interns, items, funcs) {
            local_pure.insert(name.clone(), info);
        }
    }

    let mut arg_mut_pure: BTreeSet<JsName> = BTreeSet::new();
    let mut render_pure: BTreeSet<JsName> = BTreeSet::new();
    let mut nontrivial_fn: BTreeSet<JsName> = BTreeSet::new();
    // Iterate to fixpoint over `graph.sccs` so implicit closure edges (such as `BoxRef` closures
    // not present in direct call-graph edges) converge regardless of SCC order.
    for _ in 0..8 {
        let mut progress = false;
        for scc in &graph.sccs {
            if scc.iter().all(|m| arg_mut_pure.contains(m)) {
                continue;
            }
            let scc_set: BTreeSet<&JsName> = scc.iter().collect();
            let all_local_ok = scc.iter().all(|m| local_pure.contains_key(m));
            if !all_local_ok {
                continue;
            }
            let all_callees_ok = scc.iter().all(|m| {
                let info = &local_pure[m];
                info.callees
                    .iter()
                    .all(|c| scc_set.contains(c) || arg_mut_pure.contains(c))
            });
            if all_callees_ok {
                let any_nontrivial = scc.len() > 1
                    || scc.iter().any(|m| {
                        let info = &local_pure[m];
                        info.nontrivial || info.callees.iter().any(|c| nontrivial_fn.contains(c))
                    });
                for m in scc {
                    if arg_mut_pure.insert(m.clone()) {
                        progress = true;
                    }
                    if !local_pure[m].takes_mut_input {
                        render_pure.insert(m.clone());
                    }
                    if any_nontrivial {
                        nontrivial_fn.insert(m.clone());
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }

    // 3. Plan memoizable call sites inside each custom hook.
    let mut planned: BTreeMap<JsName, Vec<CustomHookMemoSite>> = BTreeMap::new();
    for hook_name in custom_hooks {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(&hook_name), interns_map.get(&hook_name))
        else {
            continue;
        };
        let types = &interns.types;
        let in_loop = blocks_in_loops(func);
        let doms = Dominators::of(func);
        let du = build_defs_and_uses(func);

        let mut sites: Vec<CustomHookMemoSite> = Vec::new();
        for (bi, block) in func.blocks.iter_enumerated() {
            if in_loop[bi.0 as usize] {
                continue;
            }
            let mut oi = 0usize;
            while oi < block.plain_ops.len() {
                let op = &block.plain_ops[oi];
                let Some(call_res) = op.result else {
                    oi += 1;
                    continue;
                };
                // Pattern A: direct call to render-pure non-trivial callee (including uninlined
                // `HostBox::with_ref(&box_handle, closure)`).
                // Pattern B: `HostIntrinsic::BoxRef(box_handle, closure_agg)` where closure body
                // is arg-local-mutating non-trivial (`arg_mut_pure && nontrivial_fn`) and every
                // captured `&mut` cell is strictly local and consumed only by this `BoxRef`.
                let candidate_deps: Option<Vec<DepSource>> = match &op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    } => {
                        let cname = interns.str(*link_name).map(|s| JsName::new(s.to_owned()));
                        if cname
                            .as_ref()
                            .is_some_and(|c| render_pure.contains(c) && nontrivial_fn.contains(c))
                        {
                            let mut deps = Vec::new();
                            let mut ok = true;
                            for &arg in args {
                                if !extract_arg_deps(
                                    func, interns, funcs, &doms, &in_loop, &du, bi, oi, arg, false,
                                    &mut deps, 6,
                                ) {
                                    ok = false;
                                    break;
                                }
                            }
                            (ok && !deps.is_empty() && deps.len() <= MAX_CUSTOM_HOOK_DEPS)
                                .then_some(deps)
                        } else {
                            None
                        }
                    }
                    OpKind::Call { args, .. }
                        if call_host_intrinsic(op, interns) == Some(HostIntrinsic::BoxRef)
                            && args.len() == 2 =>
                    {
                        let box_handle = args[0];
                        let clos_arg = args[1];
                        let clos_fn =
                            resolve_closure_fn_name(func.values[clos_arg].ty, interns, items);
                        let pure_clos = clos_fn
                            .as_ref()
                            .is_some_and(|c| arg_mut_pure.contains(c) && nontrivial_fn.contains(c));
                        if pure_clos && is_host_handle_like(types, func.values[box_handle].ty) {
                            let mut deps = vec![DepSource::Value(box_handle)];
                            let ok = extract_arg_deps(
                                func, interns, funcs, &doms, &in_loop, &du, bi, oi, clos_arg, true,
                                &mut deps, 8,
                            );
                            (ok && deps.len() <= MAX_CUSTOM_HOOK_DEPS).then_some(deps)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

                let Some(deps) = candidate_deps else {
                    oi += 1;
                    continue;
                };

                // Determine memoized span `[oi..=end_oi]`:
                // 1. `call_res` is directly `StrictEq`-cacheable (`scalar` / `HostHandle`),
                // 2. `call_res` is immediately wrapped in `HostIntrinsic::BoxNew`, OR
                // 3. `call_res` is a deeply-`Freeze` owned GC aggregate/collection (e.g.,
                //    `Vec<Item>`) proven read-only with no observable drop across all callers,
                //    cached zero-copy via `RawToJs` / `RawFromJs`.
                let call_ty = func.values[call_res].ty;
                let (end_oi, out_val, out_ty, use_raw_js) = if is_cacheable_result_ty(
                    types, call_ty,
                ) {
                    (oi, call_res, call_ty, false)
                } else if oi + 1 < block.plain_ops.len()
                    && !du.term_uses[call_res]
                    && du.uses[call_res].as_slice() == [(bi, oi + 1)]
                {
                    let next_op = &block.plain_ops[oi + 1];
                    let is_box_new = call_host_intrinsic(next_op, interns)
                        == Some(HostIntrinsic::BoxNew)
                        && matches!(&next_op.kind, OpKind::Call { args, .. } if args.as_slice() == [call_res]);
                    if let (true, Some(box_res)) = (is_box_new, next_op.result) {
                        let box_ty = func.values[box_res].ty;
                        if is_cacheable_result_ty(types, box_ty) {
                            (oi + 1, box_res, box_ty, false)
                        } else {
                            oi += 1;
                            continue;
                        }
                    } else if is_deeply_freeze_gc_ty(types, call_ty, 6)
                        && is_read_only_gc_result(
                            table,
                            funcs,
                            live,
                            items,
                            &render_pure,
                            &hook_name,
                            call_res,
                        )
                    {
                        (oi, call_res, call_ty, true)
                    } else {
                        oi += 1;
                        continue;
                    }
                } else if is_deeply_freeze_gc_ty(types, call_ty, 6)
                    && is_read_only_gc_result(
                        table,
                        funcs,
                        live,
                        items,
                        &render_pure,
                        &hook_name,
                        call_res,
                    )
                {
                    (oi, call_res, call_ty, true)
                } else {
                    oi += 1;
                    continue;
                };

                sites.push(CustomHookMemoSite {
                    block: bi,
                    start_oi: oi,
                    end_oi,
                    deps,
                    out_val,
                    out_ty,
                    use_raw_js,
                });
                oi = end_oi + 1;
            }
        }
        if !sites.is_empty() {
            planned.insert(hook_name, sites);
        }
    }

    if planned.is_empty() {
        return BTreeSet::new();
    }

    // 4. Commit transactional rewrites for each planned custom hook.
    let mut touched = BTreeSet::new();
    for (hook_name, sites) in planned {
        let Some(orig_interns) = table.get(&hook_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let mut next_interns = orig_interns.clone();
        let ids = ensure_memo_interns(&mut next_interns);
        let Some(Ok(func)) = funcs.get_mut(&hook_name) else {
            continue;
        };

        let total_slots: usize = sites.iter().map(|s| s.deps.len() + 1).sum();
        if total_slots == 0 || total_slots > 4096 {
            continue;
        }
        let mut base_slots = Vec::with_capacity(sites.len());
        let mut cur_slot = 0usize;
        for s in &sites {
            base_slots.push(cur_slot);
            cur_slot += s.deps.len() + 1;
        }

        let outcome = try_rewrite_func(
            func,
            &next_interns.types,
            |candidate| {
                // 1. Prepend `let $ = c(total_slots);` at the entry block start.
                let entry_origin = candidate.blocks[RBlockId(0)]
                    .plain_ops
                    .first()
                    .map_or(OriginId(0), |op| op.origin);
                let n_val = candidate.push_value(ids.u32_ty, Carrier::Baseline, entry_origin);
                let cache_arr =
                    candidate.push_value(ids.js_val_ty, Carrier::Baseline, entry_origin);
                let c_def = synthetic_def(1);
                let prepend = [
                    Op {
                        result: Some(n_val),
                        origin: entry_origin,
                        kind: OpKind::Const(ConstTree::Scalar {
                            bits: total_slots as u128,
                            bytes: 4,
                        }),
                    },
                    Op {
                        result: Some(cache_arr),
                        origin: entry_origin,
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: c_def,
                                    instantiation: 0,
                                },
                                link_name: ids.s_memo_synth,
                            },
                            args: vec![n_val],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Extern(ids.c_extern_bytes)),
                        },
                    },
                ];
                let entry_shift = prepend.len();
                let old_entry = std::mem::take(&mut candidate.blocks[RBlockId(0)].plain_ops);
                candidate.blocks[RBlockId(0)].plain_ops =
                    prepend.into_iter().chain(old_entry).collect();

                // 2. Wrap each site in reverse order so block splits never shift earlier indices.
                for (site_idx, site) in sites.iter().enumerate().rev() {
                    let shift = if site.block == RBlockId(0) {
                        entry_shift
                    } else {
                        0
                    };
                    let bi = site.block;
                    let start_oi = site.start_oi + shift;
                    let end_oi = site.end_oi + shift;
                    let base_slot = base_slots[site_idx];
                    let origin = candidate.blocks[bi].plain_ops[start_oi].origin;

                    let old_ops = std::mem::take(&mut candidate.blocks[bi].plain_ops);
                    let old_term =
                        std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
                    let mut pre_ops = Vec::with_capacity(start_oi + site.deps.len() * 4);
                    let mut memo_ops = Vec::with_capacity(end_oi - start_oi + 1);
                    let mut post_ops = Vec::with_capacity(old_ops.len().saturating_sub(end_oi + 1));
                    for (idx, op) in old_ops.into_iter().enumerate() {
                        if idx < start_oi {
                            pre_ops.push(op);
                        } else if idx <= end_oi {
                            memo_ops.push(op);
                        } else {
                            post_ops.push(op);
                        }
                    }

                    // Materialize dep values before the dep comparison chain.
                    let mut dep_vals = Vec::with_capacity(site.deps.len());
                    for dep in &site.deps {
                        match *dep {
                            DepSource::Value(v) => dep_vals.push(v),
                            DepSource::CellLoad(cell) => {
                                let ty = candidate.cells[cell].ty;
                                let loaded = candidate.push_value(ty, Carrier::Baseline, origin);
                                pre_ops.push(Op {
                                    result: Some(loaded),
                                    origin,
                                    kind: OpKind::CellLoad(cell),
                                });
                                dep_vals.push(loaded);
                            }
                        }
                    }
                    candidate.blocks[bi].plain_ops = pre_ops;

                    let miss_bb = candidate.blocks.push(RBlock {
                        params: Vec::new(),
                        plain_ops: Vec::new(),
                        term: RTerm::Unreachable,
                    });
                    let hit_bb = candidate.blocks.push(RBlock {
                        params: Vec::new(),
                        plain_ops: Vec::new(),
                        term: RTerm::Unreachable,
                    });
                    let join_param = candidate.push_value(site.out_ty, Carrier::Baseline, origin);
                    let join_bb = candidate.blocks.push(RBlock {
                        params: vec![join_param],
                        plain_ops: post_ops,
                        term: old_term,
                    });

                    // Build short-circuiting dep-check chain: `c[s0] === d0 && c[s1] === d1 ...`.
                    let mut cur_chk_bb = bi;
                    for (j, &dep_v) in dep_vals.iter().enumerate() {
                        let slot_idx_v =
                            candidate.push_value(ids.u32_ty, Carrier::Baseline, origin);
                        let prev_dep =
                            candidate.push_value(ids.js_val_ty, Carrier::Baseline, origin);
                        let eq_v = candidate.push_value(ids.bool_ty, Carrier::Baseline, origin);
                        candidate.blocks[cur_chk_bb].plain_ops.push(Op {
                            result: Some(slot_idx_v),
                            origin,
                            kind: OpKind::Const(ConstTree::Scalar {
                                bits: (base_slot + j) as u128,
                                bytes: 4,
                            }),
                        });
                        candidate.blocks[cur_chk_bb].plain_ops.push(host_marker_op(
                            Some(prev_dep),
                            origin,
                            ids.s_slotget,
                            ids.s_memo_synth,
                            vec![cache_arr, slot_idx_v],
                            2,
                        ));
                        candidate.blocks[cur_chk_bb].plain_ops.push(host_marker_op(
                            Some(eq_v),
                            origin,
                            ids.s_stricteq,
                            ids.s_memo_synth,
                            vec![prev_dep, dep_v],
                            3,
                        ));
                        let next_on_match = if j + 1 < dep_vals.len() {
                            candidate.blocks.push(RBlock {
                                params: Vec::new(),
                                plain_ops: Vec::new(),
                                term: RTerm::Unreachable,
                            })
                        } else {
                            hit_bb
                        };
                        candidate.blocks[cur_chk_bb].term = RTerm::Switch {
                            scrut: eq_v,
                            scrut_ty: ids.bool_ty,
                            cases: vec![SwitchCase {
                                value: 1,
                                target: BlockTarget {
                                    block: next_on_match,
                                    args: Vec::new(),
                                },
                            }],
                            default: BlockTarget {
                                block: miss_bb,
                                args: Vec::new(),
                            },
                        };
                        cur_chk_bb = next_on_match;
                    }

                    // Populate `miss_bb`: execute memoized ops, write deps + result slots, jump
                    // to `join_bb(out_val)`.
                    let mut miss_ops = memo_ops;
                    for (j, &dep_v) in dep_vals.iter().enumerate() {
                        let slot_idx_v =
                            candidate.push_value(ids.u32_ty, Carrier::Baseline, origin);
                        miss_ops.push(Op {
                            result: Some(slot_idx_v),
                            origin,
                            kind: OpKind::Const(ConstTree::Scalar {
                                bits: (base_slot + j) as u128,
                                bytes: 4,
                            }),
                        });
                        miss_ops.push(host_marker_op(
                            None,
                            origin,
                            ids.s_slotset,
                            ids.s_memo_synth,
                            vec![cache_arr, slot_idx_v, dep_v],
                            4,
                        ));
                    }
                    let val_slot_idx = candidate.push_value(ids.u32_ty, Carrier::Baseline, origin);
                    miss_ops.push(Op {
                        result: Some(val_slot_idx),
                        origin,
                        kind: OpKind::Const(ConstTree::Scalar {
                            bits: (base_slot + dep_vals.len()) as u128,
                            bytes: 4,
                        }),
                    });
                    let stored_val = if site.use_raw_js {
                        let packed = candidate.push_value(ids.js_val_ty, Carrier::Baseline, origin);
                        miss_ops.push(host_marker_op(
                            Some(packed),
                            origin,
                            ids.s_rawtojs,
                            ids.s_memo_synth,
                            vec![site.out_val],
                            9,
                        ));
                        packed
                    } else {
                        site.out_val
                    };
                    miss_ops.push(host_marker_op(
                        None,
                        origin,
                        ids.s_slotset,
                        ids.s_memo_synth,
                        vec![cache_arr, val_slot_idx, stored_val],
                        5,
                    ));
                    candidate.blocks[miss_bb].plain_ops = miss_ops;
                    candidate.blocks[miss_bb].term = RTerm::Goto(BlockTarget {
                        block: join_bb,
                        args: vec![site.out_val],
                    });

                    // Populate `hit_bb`: load `$[val_slot]`, recover via `mires.host.rawfromjs`
                    // (for GC aggregates) or `mires.host.read` (for scalars/handles), jump to
                    // `join_bb(cached)`.
                    let hit_idx = candidate.push_value(ids.u32_ty, Carrier::Baseline, origin);
                    let raw_cached = candidate.push_value(ids.js_val_ty, Carrier::Baseline, origin);
                    let cached_val = candidate.push_value(site.out_ty, Carrier::Baseline, origin);
                    let recover_section = if site.use_raw_js {
                        ids.s_rawfromjs
                    } else {
                        ids.s_read
                    };
                    let recover_salt = if site.use_raw_js { 10 } else { 7 };
                    candidate.blocks[hit_bb].plain_ops = vec![
                        Op {
                            result: Some(hit_idx),
                            origin,
                            kind: OpKind::Const(ConstTree::Scalar {
                                bits: (base_slot + dep_vals.len()) as u128,
                                bytes: 4,
                            }),
                        },
                        host_marker_op(
                            Some(raw_cached),
                            origin,
                            ids.s_slotget,
                            ids.s_memo_synth,
                            vec![cache_arr, hit_idx],
                            6,
                        ),
                        host_marker_op(
                            Some(cached_val),
                            origin,
                            recover_section,
                            ids.s_memo_synth,
                            vec![raw_cached],
                            recover_salt,
                        ),
                    ];
                    candidate.blocks[hit_bb].term = RTerm::Goto(BlockTarget {
                        block: join_bb,
                        args: vec![cached_val],
                    });

                    // Substitute every downstream use of `site.out_val` (outside `miss_bb`) with
                    // `join_param`.
                    for (other_bi, other_blk) in candidate.blocks.iter_enumerated_mut() {
                        if other_bi == miss_bb {
                            continue;
                        }
                        other_blk.visit_values_mut(|v| {
                            if *v == site.out_val {
                                *v = join_param;
                            }
                        });
                    }
                }
                Some(())
            },
            |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
        );
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&hook_name) {
                item.jir.use_interns(next_interns);
            }
            *func = updated;
            touched.insert(hook_name);
        }
    }
    touched
}
