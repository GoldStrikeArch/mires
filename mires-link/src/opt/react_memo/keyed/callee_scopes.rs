//! Prop-subset callee sub-scope discovery (Form 1 straight-line derived scopes and Form 2 pure
//! SESE multi-block / loop regions) and multi-block region purity verification.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{JsOp, MemberRoot};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::jir::semantic::{BinaryOp, CallSemantic, TypeId, UnaryOp};

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Dominators, Func, Op, OpKind, RBlockId, RCallee, RTerm, Root, ValueId,
};
use crate::opt::cfg::Cfg;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};

use super::super::analysis::{
    eq_class_of_with_rcfree, is_raw_js_slot_storable_with_rcfree, is_react_element_ctor_call,
    op_produces_jsx, ElementCtorHelper,
};
use super::super::common::{
    build_defs_and_uses, can_reach_return, contains_mut_ref_or_mut_ptr, is_cacheable_result_ty,
    is_direct_react_hook_call, is_host_handle_like, is_jsx_element_creation_call,
    is_mut_ref_or_mut_ptr, resolve_closure_fn_name, DefsAndUses,
};
use super::super::eq_synth::is_direct_strict_eq_slot_ty;
use super::super::mutable_box::BoxReadCheckCtx;
use super::super::read_only::{
    are_read_only_gc_values, is_effectively_noop_drop_with_rcfree, is_read_only_gc_result,
    ReadOnlyAuditEnv, VecArrAuditEnv,
};
use super::discover::{build_func_mut_info, normal_post_dominators, peel_copy_move_wrappers};
use super::slice::{
    add_value_or_ref_dep, is_dep_leaf_projection, is_static_str_erase, is_zero_cost_leaf_val,
    op_is_keyed_absorbable, try_absorb_fresh_objlit_with_propsets, SliceFuncCtx, SliceWindowChecks,
};
use super::{
    FuncMutInfo, KeyedDep, KeyedProgramEnv, KeyedSubScope, KeyedSubScopeKind, NestedListKind,
    NestedListPlan, MAX_KEYED_DEPS,
};

pub(super) struct RegionPurityInput<'a> {
    pub(super) env: KeyedProgramEnv<'a>,
    pub(super) ctx: SliceFuncCtx<'a>,
    pub(super) region_blocks: &'a BTreeSet<RBlockId>,
    pub(super) cold_owned: &'a BTreeSet<RBlockId>,
    pub(super) entry_bb: RBlockId,
    pub(super) entry_keep_ops: &'a BTreeSet<usize>,
    pub(super) extra_mutable_val: Option<ValueId>,
    pub(super) include_entry_params_as_external: bool,
}

/// Checks whether a multi-block region `R` is strictly region-pure (no hooks, no writes to
/// external values or cells other than optional `extra_mutable_val`, all ops absorbable or
/// strictly `R`-internal mutations) and collects its external `ValueId` and `CellId` inputs.
pub(super) fn check_region_pure_and_collect_inputs(
    input: RegionPurityInput<'_>,
) -> Option<(Vec<ValueId>, Vec<CellId>)> {
    let mut mut_allowed_vals = BTreeSet::new();
    if let Some(ev) = input.extra_mutable_val {
        mut_allowed_vals.insert(ev);
    }
    RegionPurityChecker {
        inp: input,
        ext_vals: BTreeSet::new(),
        ext_cells: BTreeSet::new(),
        mut_allowed_vals,
    }
    .run()
}

struct RegionPurityChecker<'a> {
    inp: RegionPurityInput<'a>,
    ext_vals: BTreeSet<ValueId>,
    ext_cells: BTreeSet<CellId>,
    mut_allowed_vals: BTreeSet<ValueId>,
}

impl<'a> RegionPurityChecker<'a> {
    fn is_loc_in_r(&self, b: RBlockId, o: usize) -> bool {
        self.inp.region_blocks.contains(&b)
            && (b != self.inp.entry_bb || !self.inp.entry_keep_ops.contains(&o))
    }

    fn is_val_in_r(&self, v: ValueId) -> bool {
        if let Some((db, do_)) = self.inp.ctx.du.defs[v] {
            self.is_loc_in_r(db, do_)
        } else if let Some(&(pb, _)) = self.inp.ctx.mut_info.param_block.get(&v) {
            self.inp.region_blocks.contains(&pb)
                && (!self.inp.include_entry_params_as_external || pb != self.inp.entry_bb)
        } else {
            false
        }
    }

    fn is_cell_private_to_r(&self, c: CellId) -> bool {
        let doms = self.inp.ctx.doms;
        self.inp.ctx.mut_info.cell_uses[c].iter().all(|&(ub, uo)| {
            !doms.is_reachable(ub) || self.is_loc_in_r(ub, uo) || self.inp.cold_owned.contains(&ub)
        }) && self.inp.ctx.mut_info.cell_drop_locs[c]
            .iter()
            .all(|&(ub, uo, is_real)| {
                !is_real
                    || !doms.is_reachable(ub)
                    || self.is_loc_in_r(ub, uo)
                    || self.inp.cold_owned.contains(&ub)
            })
    }

    fn is_cell_alloc_private_to_r(&self, c: CellId) -> bool {
        let doms = self.inp.ctx.doms;
        self.is_cell_private_to_r(c)
            && self.inp.ctx.mut_info.cell_drop_locs[c]
                .iter()
                .all(|&(ub, uo, _)| {
                    !doms.is_reachable(ub)
                        || self.is_loc_in_r(ub, uo)
                        || self.inp.cold_owned.contains(&ub)
                })
    }

    fn check_external_cell(&mut self, c: CellId) -> Option<()> {
        let mut_info = self.inp.ctx.mut_info;
        if mut_info.cell_mutated_in_place[c] || mut_info.cell_stores[c].len() != 1 {
            return None;
        }
        let (sbi, soi, _) = mut_info.cell_stores[c][0];
        if !self.inp.ctx.doms.dominates(sbi, self.inp.entry_bb)
            || (sbi == self.inp.entry_bb && !self.inp.entry_keep_ops.contains(&soi))
        {
            return None;
        }
        self.ext_cells.insert(c);
        Some(())
    }

    fn run(mut self) -> Option<(Vec<ValueId>, Vec<CellId>)> {
        let func = self.inp.ctx.func;
        for &b in self.inp.region_blocks {
            let blk = &func.blocks[b];
            let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
            for oi in 0..max_oi {
                if b == self.inp.entry_bb && self.inp.entry_keep_ops.contains(&oi) {
                    continue;
                }
                let op = blk.op(oi)?;
                self.audit_op(op)?;
                self.collect_op_external_uses(op)?;
            }
            self.collect_term_external_uses(&blk.term)?;
        }
        Some((
            self.ext_vals.into_iter().collect(),
            self.ext_cells.into_iter().collect(),
        ))
    }

    fn audit_op(&mut self, op: &Op) -> Option<()> {
        let func = self.inp.ctx.func;
        let interns = self.inp.ctx.interns;
        let types = &interns.types;
        match &op.kind {
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Unary { .. }
            | OpKind::Binary { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::Deref(_)
            | OpKind::SliceView { .. }
            | OpKind::Assert { .. }
            | OpKind::VtableEq { .. } => Some(()),
            OpKind::Intrinsic { name, args, .. } => {
                let iname = interns.str(*name)?;
                if iname.starts_with("atomic_")
                    || iname.starts_with("volatile_")
                    || matches!(iname, "abort" | "breakpoint")
                {
                    return None;
                }
                if matches!(iname, "copy" | "copy_nonoverlapping") {
                    let dst = *args.get(1)?;
                    if !self.is_val_in_r(dst) && !self.mut_allowed_vals.contains(&dst) {
                        return None;
                    }
                } else if matches!(iname, "write_bytes" | "write_via_move") {
                    let dst = *args.first()?;
                    if !self.is_val_in_r(dst) && !self.mut_allowed_vals.contains(&dst) {
                        return None;
                    }
                }
                Some(())
            }
            OpKind::Cast { to, v: src, .. } => {
                if is_mut_ref_or_mut_ptr(types, *to)
                    && !self.is_val_in_r(*src)
                    && !self.mut_allowed_vals.contains(src)
                {
                    return None;
                }
                Some(())
            }
            OpKind::CellAlloc(c) => self.is_cell_alloc_private_to_r(*c).then_some(()),
            OpKind::CellStore { cell: c, .. } => self.is_cell_private_to_r(*c).then_some(()),
            OpKind::CellLoad(c) => {
                if !self.is_cell_private_to_r(*c) {
                    self.check_external_cell(*c)?;
                }
                Some(())
            }
            OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                (self.is_val_in_r(*base) || self.mut_allowed_vals.contains(base)).then_some(())
            }
            OpKind::BorrowView { root, mutable, .. } | OpKind::RawView { root, mutable, .. } => {
                match root {
                    Root::Value(v) => {
                        if *mutable && !self.is_val_in_r(*v) && !self.mut_allowed_vals.contains(v) {
                            return None;
                        }
                        Some(())
                    }
                    Root::Cell(c) => {
                        if *mutable {
                            self.is_cell_private_to_r(*c).then_some(())
                        } else if !self.is_cell_private_to_r(*c) {
                            self.check_external_cell(*c)
                        } else {
                            Some(())
                        }
                    }
                }
            }
            OpKind::StoreThrough { ptr, .. } => {
                (self.is_val_in_r(*ptr) || self.mut_allowed_vals.contains(ptr)).then_some(())
            }
            OpKind::Drop { root, path, glue } => is_effectively_noop_drop_with_rcfree(
                func,
                interns,
                self.inp.env.funcs,
                Some(self.inp.ctx.heap),
                &self.inp.ctx.facts.committed_rcfree,
                *root,
                path,
                glue,
            )
            .then_some(()),
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => self.audit_call_op(op, callee, args, semantic),
            OpKind::NativeVec(nv) => (!nv.effects().calls_unknown()).then_some(()),
            OpKind::SoaVec(soa) => (!soa.effects().calls_unknown()).then_some(()),
            _ => None,
        }
    }

    fn is_fresh_host_in_r(&self, v: ValueId) -> bool {
        let root = peel_copy_move_wrappers(
            self.inp.ctx.func,
            self.inp.ctx.interns,
            &self.inp.ctx.du.defs,
            v,
        );
        if self.mut_allowed_vals.contains(&root) {
            return true;
        }
        let Some((db, do_)) = self.inp.ctx.du.defs[root] else {
            return false;
        };
        if !self.is_loc_in_r(db, do_) {
            return false;
        }
        let Some(dop) = self.inp.ctx.func.blocks[db].op(do_) else {
            return false;
        };
        if matches!(
            call_host_intrinsic(dop, self.inp.ctx.interns),
            Some(HostIntrinsic::ObjLit | HostIntrinsic::ArrLit)
        ) || is_jsx_element_creation_call(dop, self.inp.ctx.interns)
            || is_react_element_ctor_call(
                dop,
                self.inp.ctx.interns,
                &self.inp.ctx.facts.element_ctors,
            )
        {
            return true;
        }
        if let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &dop.kind
        {
            if let Some(desc) = super::super::common::decode_extern_desc(dop, self.inp.ctx.interns)
            {
                return super::super::common::is_fresh_local_host_ctor_desc(&desc, args.len());
            }
            if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) = (semantic, callee)
            {
                if let Some(cname) = self.inp.ctx.interns.str(*link_name) {
                    return self.inp.ctx.facts.produces_jsx.contains(cname);
                }
            }
        }
        false
    }

    fn audit_call_op(
        &self,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
    ) -> Option<()> {
        let func = self.inp.ctx.func;
        let interns = self.inp.ctx.interns;
        if is_memo_cache_alloc(op, interns).is_some() || is_direct_react_hook_call(op, interns) {
            return None;
        }
        let check_ctx = BoxReadCheckCtx {
            func,
            interns,
            items: self.inp.env.items,
            mb_facts: &self.inp.ctx.facts.mutable_box,
            du: self.inp.ctx.du,
            stable_values: None,
        };
        if self
            .inp
            .ctx
            .mut_info
            .mutable_box
            .op_reads_mutable_host_box(op, &check_ctx)
        {
            return None;
        }
        if let Some(intr) = call_host_intrinsic(op, interns) {
            return match intr {
                HostIntrinsic::Undefined
                | HostIntrinsic::Null
                | HostIntrinsic::IsUndefined
                | HostIntrinsic::IsNull
                | HostIntrinsic::Truthy
                | HostIntrinsic::StrictEq
                | HostIntrinsic::Add
                | HostIntrinsic::Erase
                | HostIntrinsic::Read
                | HostIntrinsic::ObjLit
                | HostIntrinsic::ArrLit
                | HostIntrinsic::PropGet
                | HostIntrinsic::SlotGet
                | HostIntrinsic::VecArr
                | HostIntrinsic::RawToJs
                | HostIntrinsic::RawFromJs
                | HostIntrinsic::OpaqueToJs
                | HostIntrinsic::OpaqueFromJs
                | HostIntrinsic::Init
                | HostIntrinsic::Once => Some(()),
                HostIntrinsic::Callback0
                | HostIntrinsic::Callback1
                | HostIntrinsic::Callback2
                | HostIntrinsic::Callback3
                | HostIntrinsic::Callback4 => (args.len() == 1).then_some(()),
                HostIntrinsic::BoxNew if args.len() == 1 => op
                    .result
                    .is_none_or(|r| !self.inp.ctx.mut_info.mutable_box.vals[r])
                    .then_some(()),
                HostIntrinsic::PropSet | HostIntrinsic::SlotSet if args.len() == 3 => {
                    self.is_fresh_host_in_r(args[0]).then_some(())
                }
                HostIntrinsic::BoxRef if args.len() == 2 => {
                    let cfn = resolve_closure_fn_name(
                        func.values[args[1]].ty,
                        interns,
                        self.inp.env.items,
                    )?;
                    self.inp.ctx.facts.render_pure.contains(&cfn).then_some(())
                }
                _ => None,
            };
        }
        if matches!(callee, RCallee::Nop)
            || is_jsx_element_creation_call(op, interns)
            || is_react_element_ctor_call(op, interns, &self.inp.ctx.facts.element_ctors)
            || matches!(
                semantic,
                CallSemantic::GlobalAllocator | CallSemantic::Standard(_)
            )
        {
            // Standard/allocator/JSX calls are safe because every `&mut`/`*mut` value inside `R`
            // originates strictly from `R`-internal allocations or `extra_mutable_val`.
            return Some(());
        }
        if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) = (semantic, callee) {
            let cname = interns.str(*link_name)?;
            return (self.inp.ctx.facts.render_pure.contains(cname)
                || self.inp.ctx.facts.arg_mut_pure.contains(cname))
            .then_some(());
        }
        let desc = super::super::common::decode_extern_desc(op, interns)?;
        let is_read_only_extern = matches!(
            desc.op,
            JsOp::Get { .. } | JsOp::Index { .. } | JsOp::Has { .. }
        );
        let is_internal_arr_push = matches!(
            desc.op,
            JsOp::Method {
                root: MemberRoot::Argument,
                ..
            }
        ) && desc.name == "push"
            && args.first().is_some_and(|&a| self.is_fresh_host_in_r(a));
        (is_read_only_extern || is_internal_arr_push).then_some(())
    }

    fn record_external_val(&mut self, u: ValueId) -> bool {
        let func = self.inp.ctx.func;
        let types = &self.inp.ctx.interns.types;
        if types.is_zst(func.values[u].ty)
            || self.is_val_in_r(u)
            || Some(u) == self.inp.extra_mutable_val
            || is_zero_cost_leaf_val(func, self.inp.ctx.interns, self.inp.ctx.du, u)
        {
            return true;
        }
        if contains_mut_ref_or_mut_ptr(types, func.values[u].ty, 6) {
            return false;
        }
        self.ext_vals.insert(u);
        true
    }

    fn collect_op_external_uses(&mut self, op: &Op) -> Option<()> {
        let mut ok = true;
        op.kind.for_each_use(|u| {
            if !self.record_external_val(u) {
                ok = false;
            }
        });
        ok.then_some(())
    }

    fn collect_term_external_uses(&mut self, term: &RTerm) -> Option<()> {
        let mut ok = true;
        term.for_each_use(|u| {
            if !self.record_external_val(u) {
                ok = false;
            }
        });
        ok.then_some(())
    }
}

/// Returns `true` if `op` constructs a fresh JS object/element/closure whose `HandleStrictEq`
/// (`===`) identity is brand new on every execution, so caching a sub-scope keyed on it would
/// always miss.
fn is_fresh_uncached_dep_op(
    op: &Op,
    interns: &Interns,
    element_ctors: &BTreeMap<JsName, ElementCtorHelper>,
) -> bool {
    if is_jsx_element_creation_call(op, interns)
        || is_react_element_ctor_call(op, interns, element_ctors)
    {
        return true;
    }
    matches!(
        call_host_intrinsic(op, interns),
        Some(
            HostIntrinsic::ObjLit
                | HostIntrinsic::ArrLit
                | HostIntrinsic::BoxNew
                | HostIntrinsic::Callback0
                | HostIntrinsic::Callback1
                | HostIntrinsic::Callback2
                | HostIntrinsic::Callback3
                | HostIntrinsic::Callback4
        )
    )
}

/// Computes the set of non-ZST entry parameters transitively read by `deps`.
fn used_entry_params_of_deps(
    ctx: &SliceFuncCtx<'_>,
    deps: &[KeyedDep],
    prior_scopes: &[KeyedSubScope],
) -> BTreeSet<ValueId> {
    let func = ctx.func;
    let du = ctx.du;
    let mut_info = ctx.mut_info;
    let doms = ctx.doms;
    let entry_non_zst: BTreeSet<ValueId> = func.blocks[RBlockId(0)]
        .params
        .iter()
        .copied()
        .filter(|&p| !ctx.interns.types.is_zst(func.values[p].ty))
        .collect();
    let mut used = BTreeSet::new();
    let mut work: Vec<ValueId> = Vec::new();
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();

    let push_dep = |dep: &KeyedDep, work: &mut Vec<ValueId>| match *dep {
        KeyedDep::Val(v, _) | KeyedDep::RefDeref(v, _) | KeyedDep::ClosureUpvar { base: v, .. } => {
            work.push(v)
        }
        KeyedDep::CellLoad(c, _) => {
            for &(_, _, sv) in &mut_info.cell_stores[c] {
                work.push(sv);
            }
        }
        KeyedDep::DiamondArmTag(_) | KeyedDep::GuardedCond(_) => {}
    };

    for dep in deps {
        push_dep(dep, &mut work);
    }

    while let Some(v) = work.pop() {
        if !seen.insert(v) || seen.len() > 512 {
            continue;
        }
        if entry_non_zst.contains(&v) {
            used.insert(v);
            continue;
        }
        // Prior pure sub-scopes summarize all external inputs to their `out_val`.
        if let Some(sc) = prior_scopes.iter().find(|sc| sc.out_val == v) {
            for d in &sc.deps {
                push_dep(d, &mut work);
            }
            continue;
        }
        // Trace in-place mutations on containers (e.g. `vec.push(elem)` / `&mut vec` calls) so
        // values flowing into a mutated aggregate/Vec contribute their entry-param provenance.
        for &(mb, mo) in &mut_info.val_mut_locs[v] {
            if let Some(mop) = func.blocks[mb].op(mo) {
                mop.kind.for_each_use(|u| work.push(u));
                if matches!(mop.kind, OpKind::BorrowView { .. } | OpKind::RawView { .. }) {
                    if let Some(ref_val) = mop.result {
                        for &(ub, uo) in &du.uses[ref_val] {
                            if let Some(uop) = func.blocks[ub].op(uo) {
                                uop.kind.for_each_use(|u| work.push(u));
                            }
                        }
                    }
                }
            }
        }
        if let Some((db, do_)) = du.defs[v] {
            if let Some(op) = func.blocks[db].op(do_) {
                match &op.kind {
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => {
                        for &(_, _, sv) in &mut_info.cell_stores[*c] {
                            work.push(sv);
                        }
                        for &(ub, uo) in &mut_info.cell_uses[*c] {
                            if let Some(uop) = func.blocks[ub].op(uo) {
                                if matches!(
                                    uop.kind,
                                    OpKind::BorrowView { mutable: true, .. }
                                        | OpKind::RawView { mutable: true, .. }
                                ) {
                                    if let Some(ref_val) = uop.result {
                                        for &(rub, ruo) in &du.uses[ref_val] {
                                            if let Some(ruop) = func.blocks[rub].op(ruo) {
                                                ruop.kind.for_each_use(|u| work.push(u));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                op.kind.for_each_use(|u| work.push(u));
            }
        } else if let Some(&(pbi, ppos)) = mut_info.param_block.get(&v) {
            if pbi != RBlockId(0) {
                if let Some(in_args) = mut_info.incoming.get(&(pbi, ppos)) {
                    for &a in in_args {
                        if a != v {
                            work.push(a);
                        }
                    }
                }
                // Include branch scrutinees controlling a multi-predecessor join block param
                // (e.g. `if pinned { "pinned" } else if selected { "selected" } else { "normal" }`).
                if let Some(idom) = doms.idom[pbi] {
                    for (cand_bi, cand_blk) in func.blocks.iter_enumerated() {
                        if doms.is_reachable(cand_bi)
                            && doms.dominates(idom, cand_bi)
                            && cand_bi != pbi
                            && !doms.dominates(pbi, cand_bi)
                        {
                            if let RTerm::Switch { scrut, .. } = cand_blk.term {
                                work.push(scrut);
                            }
                        }
                    }
                }
            }
        }
    }
    used
}

fn collect_ret_roots(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    doms: &Dominators,
) -> BTreeSet<ValueId> {
    func.blocks
        .iter_enumerated()
        .filter_map(|(bi, b)| {
            if !doms.is_reachable(bi) {
                return None;
            }
            match b.term {
                RTerm::Return(Some(v)) => {
                    let mut root = peel_copy_move_wrappers(func, interns, &du.defs, v);
                    if let Some((db, do_)) = du.defs[root] {
                        if let Some(Op {
                            kind: OpKind::CellLoad(c),
                            ..
                        }) = func.blocks[db].op(do_)
                        {
                            if !mut_info.cell_mutated_in_place[*c]
                                && mut_info.cell_stores[*c].len() == 1
                            {
                                root = peel_copy_move_wrappers(
                                    func,
                                    interns,
                                    &du.defs,
                                    mut_info.cell_stores[*c][0].2,
                                );
                            }
                        }
                    }
                    Some(root)
                }
                _ => None,
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
struct CalleeScopeCtx<'a> {
    env: KeyedProgramEnv<'a>,
    fn_name: &'a JsName,
    slice_ctx: SliceFuncCtx<'a>,
    in_loop: &'a [bool],
    can_reach_ret: &'a [bool],
    total_non_zst_params: usize,
}

/// Discovers non-overlapping prop-subset derived sub-scopes inside an outer keyed site callee
/// (`Form 1` call-anchored straight-line scopes + `Form 2` pure SESE multi-block / loop regions).
pub(super) fn discover_callee_sub_scopes(
    env: &KeyedProgramEnv<'_>,
    fn_name: &JsName,
    nested_plan: Option<&NestedListPlan>,
) -> Vec<KeyedSubScope> {
    let (Some(Ok(func)), Some(interns)) = (
        env.funcs.get(fn_name),
        env.table.get(fn_name).and_then(|it| it.jir.interns()),
    ) else {
        return Vec::new();
    };
    let types = &interns.types;
    let total_non_zst_params = func.blocks[RBlockId(0)]
        .params
        .iter()
        .filter(|&&p| !types.is_zst(func.values[p].ty))
        .count();
    if total_non_zst_params < 2 {
        return Vec::new();
    }

    let cfg = Cfg::of(func);
    let doms = &cfg.doms;
    let in_loop = cfg.looping_blocks();
    let du = build_defs_and_uses(func);
    let mut_info = build_func_mut_info(env, func, interns, doms);
    let can_reach_ret = can_reach_return(func);
    let ipdom = normal_post_dominators(func, doms, &can_reach_ret);

    let scope_ctx = CalleeScopeCtx {
        env: *env,
        fn_name,
        slice_ctx: SliceFuncCtx {
            func,
            interns,
            items: env.items,
            du: &du,
            mut_info: &mut_info,
            doms,
            heap: env.heap,
            facts: env.facts,
        },
        in_loop: &in_loop,
        can_reach_ret: &can_reach_ret,
        total_non_zst_params,
    };

    let ret_blocks: Vec<RBlockId> = func
        .blocks
        .iter_enumerated()
        .filter_map(|(bi, b)| {
            (doms.is_reachable(bi) && matches!(b.term, RTerm::Return(_))).then_some(bi)
        })
        .collect();
    let ret_roots = collect_ret_roots(func, interns, &du, &mut_info, doms);

    let mut scopes: Vec<KeyedSubScope> = Vec::new();
    let mut claimed_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut claimed_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    if let Some(np) = nested_plan {
        match &np.kind {
            NestedListKind::CalleeCall { block, op_idx, .. } => {
                claimed_ops.insert((*block, *op_idx));
            }
            NestedListKind::InlineLoop { loop_blocks, .. } => {
                claimed_blocks.extend(loop_blocks.iter().copied());
            }
        }
    }

    let rpo_blocks: Vec<RBlockId> = doms.rpo.clone();
    discover_form1_scopes(
        scope_ctx,
        nested_plan,
        &rpo_blocks,
        &ret_blocks,
        &ret_roots,
        &mut claimed_ops,
        &mut scopes,
    );
    discover_form2_scopes(
        scope_ctx,
        nested_plan,
        &rpo_blocks,
        &ipdom,
        &mut claimed_ops,
        &mut claimed_blocks,
        &mut scopes,
    );

    scopes
}

fn discover_form1_scopes(
    scope_ctx: CalleeScopeCtx<'_>,
    nested_plan: Option<&NestedListPlan>,
    rpo_blocks: &[RBlockId],
    ret_blocks: &[RBlockId],
    ret_roots: &BTreeSet<ValueId>,
    claimed_ops: &mut BTreeSet<(RBlockId, usize)>,
    scopes: &mut Vec<KeyedSubScope>,
) {
    let sctx = scope_ctx.slice_ctx;
    let func = sctx.func;
    let interns = sctx.interns;
    let types = &interns.types;
    let doms = sctx.doms;
    let env = scope_ctx.env;
    let dominates_all_rets =
        |b: RBlockId| !ret_blocks.is_empty() && ret_blocks.iter().all(|&rb| doms.dominates(b, rb));
    let precedes_nested_loc = |b: RBlockId, oi: usize| -> bool {
        match nested_plan {
            None => true,
            Some(np) => match &np.kind {
                NestedListKind::CalleeCall { block, op_idx, .. } => {
                    doms.dominates(b, *block) && (b != *block || oi < *op_idx)
                }
                NestedListKind::InlineLoop {
                    header,
                    loop_blocks,
                    ..
                } => b != *header && !loop_blocks.contains(&b) && doms.dominates(b, *header),
            },
        }
    };

    // Pass 1 (Form 1): Call-anchored straight-line derived scopes in non-loop blocks dominating
    // all returns (in RPO order, anchored at `RBlockId(0)` first).
    for &bi in rpo_blocks {
        if scope_ctx.in_loop[bi.0 as usize] || !dominates_all_rets(bi) {
            continue;
        }
        let blk = &func.blocks[bi];
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..max_oi {
            if claimed_ops.contains(&(bi, oi)) || !precedes_nested_loc(bi, oi) {
                continue;
            }
            let is_invoke = oi == blk.plain_ops.len();
            if is_invoke
                && !matches!(
                    &blk.term,
                    RTerm::Invoke { normal, unwind, .. }
                        if normal.args.is_empty() && unwind.args.is_empty()
                )
            {
                continue;
            }
            let Some(op) = blk.op(oi) else {
                continue;
            };
            let Some(out_val) = op.result else {
                continue;
            };
            if ret_roots.contains(&out_val) || sctx.mut_info.mutable_box.vals[out_val] {
                continue;
            }
            let check_ctx = BoxReadCheckCtx {
                func,
                interns,
                items: env.items,
                mb_facts: &env.facts.mutable_box,
                du: sctx.du,
                stable_values: None,
            };
            if sctx
                .mut_info
                .mutable_box
                .op_reads_mutable_host_box(op, &check_ctx)
            {
                continue;
            }
            let eligible_anchor = match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } => interns.str(*link_name).is_some_and(|c| {
                    env.facts.render_pure.contains(c) && env.facts.nontrivial_fn.contains(c)
                }),
                OpKind::Call { args, .. }
                    if call_host_intrinsic(op, interns) == Some(HostIntrinsic::BoxRef) =>
                {
                    args.get(1)
                        .and_then(|&c| {
                            resolve_closure_fn_name(func.values[c].ty, interns, env.items)
                        })
                        .is_some_and(|cfn| env.facts.render_pure.contains(&cfn))
                }
                _ => op_produces_jsx(op, func, interns, &sctx.du.defs, env.items, env.facts),
            };
            if !eligible_anchor {
                continue;
            }

            let out_ty = func.values[out_val].ty;
            let use_raw_js = if is_cacheable_result_ty(types, out_ty) {
                !is_direct_strict_eq_slot_ty(types, out_ty)
            } else if is_raw_js_slot_storable_with_rcfree(
                interns,
                env.heap,
                &env.facts.committed_rcfree,
                out_ty,
            ) && is_read_only_gc_result(
                ReadOnlyAuditEnv {
                    table: env.table,
                    funcs: env.funcs,
                    live: env.live,
                    items: env.items,
                    render_pure: &env.facts.render_pure,
                    heap: Some(env.heap),
                    committed_rcfree: &env.facts.committed_rcfree,
                },
                scope_ctx.fn_name,
                out_val,
            ) {
                true
            } else {
                continue;
            };

            let anchor = Form1Anchor {
                bi,
                anchor_oi: oi,
                anchor_is_invoke: is_invoke,
                out_val,
                out_ty,
                use_raw_js,
            };
            if let Some(scope) =
                Form1ScopePlanner::new(scope_ctx, claimed_ops, scopes, anchor).plan()
            {
                if let KeyedSubScopeKind::StraightLine {
                    ref slice_ops,
                    ref noop_drops_to_erase,
                    ..
                } = scope.kind
                {
                    for &loc in slice_ops {
                        claimed_ops.insert(loc);
                    }
                    for &loc in noop_drops_to_erase {
                        claimed_ops.insert(loc);
                    }
                }
                scopes.push(scope);
            }
        }
    }
}

fn discover_form2_scopes(
    scope_ctx: CalleeScopeCtx<'_>,
    nested_plan: Option<&NestedListPlan>,
    rpo_blocks: &[RBlockId],
    ipdom: &mires_object::index_vec::IndexVec<RBlockId, Option<RBlockId>>,
    claimed_ops: &mut BTreeSet<(RBlockId, usize)>,
    claimed_blocks: &mut BTreeSet<RBlockId>,
    scopes: &mut Vec<KeyedSubScope>,
) {
    let func = scope_ctx.slice_ctx.func;
    let doms = scope_ctx.slice_ctx.doms;
    // Pass 2 (Form 2): Pure SESE multi-block / loop regions with single live-out.
    for &entry_bb in rpo_blocks {
        if scope_ctx.in_loop[entry_bb.0 as usize]
            || claimed_blocks.contains(&entry_bb)
            || !scope_ctx.can_reach_ret[entry_bb.0 as usize]
        {
            continue;
        }
        let mut cur_exit = ipdom[entry_bb];
        for _ in 0..64 {
            let Some(exit_bb) = cur_exit else {
                break;
            };
            cur_exit = ipdom[exit_bb];
            if scope_ctx.in_loop[exit_bb.0 as usize]
                || !doms.dominates(entry_bb, exit_bb)
                || func.blocks[exit_bb].params.len() > 1
            {
                continue;
            }
            if let Some(np) = nested_plan {
                let precedes = match &np.kind {
                    NestedListKind::CalleeCall { block, .. } => doms.dominates(exit_bb, *block),
                    NestedListKind::InlineLoop {
                        header,
                        loop_blocks,
                        ..
                    } => {
                        exit_bb != *header
                            && !loop_blocks.contains(&exit_bb)
                            && doms.dominates(exit_bb, *header)
                    }
                };
                if !precedes {
                    continue;
                }
            }

            let planner = Form2SesePlanner {
                ctx: scope_ctx,
                claimed_ops,
                claimed_blocks,
                prior_scopes: scopes,
                nested_plan,
                entry_bb,
                exit_bb,
            };
            if let Some(scope) = planner.plan() {
                if let KeyedSubScopeKind::SeseRegion {
                    ref region_blocks,
                    ref entry_keep_ops,
                    ..
                } = scope.kind
                {
                    for &rb in region_blocks {
                        if rb != entry_bb {
                            claimed_blocks.insert(rb);
                        }
                        let blk = &func.blocks[rb];
                        let m_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
                        for oi in 0..m_oi {
                            if rb == entry_bb && entry_keep_ops.contains(&oi) {
                                continue;
                            }
                            claimed_ops.insert((rb, oi));
                        }
                    }
                }
                scopes.push(scope);
                break;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Form1Anchor {
    bi: RBlockId,
    anchor_oi: usize,
    anchor_is_invoke: bool,
    out_val: ValueId,
    out_ty: TypeId,
    use_raw_js: bool,
}

struct Form1ScopePlanner<'a> {
    ctx: CalleeScopeCtx<'a>,
    claimed: &'a BTreeSet<(RBlockId, usize)>,
    prior_scopes: &'a [KeyedSubScope],
    anchor: Form1Anchor,
    slice_set: BTreeSet<(RBlockId, usize)>,
    local_cells: BTreeSet<CellId>,
    dep_set: BTreeSet<KeyedDep>,
    worklist: Vec<ValueId>,
    visited: BTreeSet<ValueId>,
    deferred_multi: BTreeSet<ValueId>,
    finalized_ext: BTreeSet<ValueId>,
}

impl<'a> Form1ScopePlanner<'a> {
    fn new(
        ctx: CalleeScopeCtx<'a>,
        claimed: &'a BTreeSet<(RBlockId, usize)>,
        prior_scopes: &'a [KeyedSubScope],
        anchor: Form1Anchor,
    ) -> Self {
        Self {
            ctx,
            claimed,
            prior_scopes,
            anchor,
            slice_set: BTreeSet::from([(anchor.bi, anchor.anchor_oi)]),
            local_cells: BTreeSet::new(),
            dep_set: BTreeSet::new(),
            worklist: Vec::new(),
            visited: BTreeSet::new(),
            deferred_multi: BTreeSet::new(),
            finalized_ext: BTreeSet::new(),
        }
    }

    fn is_in_window(&self, b: RBlockId, o: usize) -> bool {
        b == self.anchor.bi
            && o < self.anchor.anchor_oi
            && !self.ctx.in_loop[b.0 as usize]
            && self.ctx.slice_ctx.doms.is_reachable(b)
    }

    fn is_noop_drop_loc(&self, ub: RBlockId, uo: usize) -> bool {
        let func = self.ctx.slice_ctx.func;
        let blk = &func.blocks[ub];
        let Some(op) = blk.op(uo) else {
            return false;
        };
        if uo == blk.plain_ops.len()
            && !matches!(&blk.term, RTerm::Invoke { normal, .. } if normal.args.is_empty())
        {
            return false;
        }
        matches!(
            &op.kind,
            OpKind::Drop { root, path, glue }
                if is_effectively_noop_drop_with_rcfree(
                    func,
                    self.ctx.slice_ctx.interns,
                    self.ctx.env.funcs,
                    Some(self.ctx.slice_ctx.heap),
                    &self.ctx.slice_ctx.facts.committed_rcfree,
                    *root,
                    path,
                    glue,
                )
        )
    }

    fn plan(mut self) -> Option<KeyedSubScope> {
        let anchor_op = self.ctx.slice_ctx.func.blocks[self.anchor.bi].op(self.anchor.anchor_oi)?;
        anchor_op.kind.for_each_use(|u| self.worklist.push(u));

        loop {
            while let Some(v) = self.worklist.pop() {
                self.process_value(v)?;
            }
            if !self.drain_deferred_multi() {
                break;
            }
        }

        if self.dep_set.len() > MAX_KEYED_DEPS {
            return None;
        }

        let noop_drops = self.verify_safety()?;
        let deps: Vec<KeyedDep> = self.dep_set.into_iter().collect();
        let used_params = used_entry_params_of_deps(&self.ctx.slice_ctx, &deps, self.prior_scopes);
        if used_params.len() >= self.ctx.total_non_zst_params {
            return None;
        }

        let mut slice_ops: Vec<(RBlockId, usize)> = self.slice_set.into_iter().collect();
        slice_ops.sort_by_key(|&(_, o)| o);

        Some(KeyedSubScope {
            kind: KeyedSubScopeKind::StraightLine {
                anchor_block: self.anchor.bi,
                anchor_oi: self.anchor.anchor_oi,
                anchor_is_invoke: self.anchor.anchor_is_invoke,
                slice_ops,
                noop_drops_to_erase: noop_drops.into_iter().collect(),
            },
            out_val: self.anchor.out_val,
            out_ty: self.anchor.out_ty,
            use_raw_js: self.anchor.use_raw_js,
            deps,
            base_slot: 0,
        })
    }

    fn process_value(&mut self, v: ValueId) -> Option<()> {
        if !self.visited.insert(v) {
            return Some(());
        }
        let sctx = self.ctx.slice_ctx;
        let v_ty = sctx.func.values[v].ty;
        if sctx.interns.types.is_zst(v_ty)
            || is_zero_cost_leaf_val(sctx.func, sctx.interns, sctx.du, v)
        {
            return Some(());
        }
        if !sctx.mut_info.val_mut_locs[v].is_empty() {
            let empty_kp = BTreeSet::new();
            let is_in_win = |b: RBlockId, o: usize| {
                b == self.anchor.bi
                    && o < self.anchor.anchor_oi
                    && !self.ctx.in_loop[b.0 as usize]
                    && sctx.doms.is_reachable(b)
            };
            let is_noop = |ub: RBlockId, uo: usize| {
                let blk = &sctx.func.blocks[ub];
                let Some(op) = blk.op(uo) else {
                    return false;
                };
                if uo == blk.plain_ops.len()
                    && !matches!(&blk.term, RTerm::Invoke { normal, .. } if normal.args.is_empty())
                {
                    return false;
                }
                matches!(
                    &op.kind,
                    OpKind::Drop { root, path, glue }
                        if is_effectively_noop_drop_with_rcfree(
                            sctx.func,
                            sctx.interns,
                            self.ctx.env.funcs,
                            Some(sctx.heap),
                            &sctx.facts.committed_rcfree,
                            *root,
                            path,
                            glue,
                        )
                )
            };
            let checks = SliceWindowChecks {
                is_in_window: &is_in_win,
                is_noop_drop_loc: &is_noop,
                claimed: self.claimed,
                key_protected: &empty_kp,
            };
            if try_absorb_fresh_objlit_with_propsets(
                &sctx,
                &checks,
                v,
                &mut self.slice_set,
                &mut self.worklist,
            ) {
                return Some(());
            }
        }
        if self.try_absorb_def(v, v_ty)? {
            return Some(());
        }

        add_value_or_ref_dep(
            &sctx,
            v,
            (self.anchor.bi, self.anchor.anchor_oi),
            &mut self.dep_set,
            &mut self.worklist,
        )
        .ok()
    }

    fn try_absorb_def(&mut self, v: ValueId, v_ty: TypeId) -> Option<bool> {
        let sctx = self.ctx.slice_ctx;
        if !sctx.mut_info.val_mut_locs[v]
            .iter()
            .all(|loc| self.slice_set.contains(loc))
        {
            return Some(false);
        }
        let Some((def_bi, def_oi)) = sctx.du.defs[v] else {
            return Some(false);
        };
        if !self.is_in_window(def_bi, def_oi) || self.claimed.contains(&(def_bi, def_oi)) {
            return Some(false);
        }
        let Some(def_op) = sctx.func.blocks[def_bi].op(def_oi) else {
            return Some(false);
        };
        let single_use = !sctx.du.term_uses[v]
            && sctx.du.uses[v]
                .iter()
                .filter(|&&(ub, _)| sctx.doms.is_reachable(ub))
                .all(|&(ub, uo)| {
                    self.slice_set.contains(&(ub, uo)) || self.is_noop_drop_loc(ub, uo)
                });
        let stop_here = is_static_str_erase(&sctx, def_op)
            || is_dep_leaf_projection(&sctx, &|b, o| self.is_in_window(b, o), v_ty, def_op);
        let absorbable = !stop_here && op_is_keyed_absorbable(def_op, &sctx);
        if absorbable && !single_use && !self.finalized_ext.contains(&v) {
            self.deferred_multi.insert(v);
            return Some(true);
        }
        if !(single_use && absorbable) {
            return Some(false);
        }
        match &def_op.kind {
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path,
                mutable,
            }
            | OpKind::RawView {
                root: Root::Cell(cell),
                path,
                mutable,
            } => {
                self.absorb_cell_view((def_bi, def_oi), *cell, path.is_empty(), *mutable)?;
                Some(true)
            }
            OpKind::BorrowView {
                root: Root::Value(base),
                path,
                mutable: true,
            }
            | OpKind::RawView {
                root: Root::Value(base),
                path,
                mutable: true,
            } => {
                if !path.is_empty()
                    || sctx.du.term_uses[*base]
                    || !sctx.du.uses[*base]
                        .iter()
                        .all(|loc| *loc == (def_bi, def_oi) || self.slice_set.contains(loc))
                {
                    return None;
                }
                self.slice_set.insert((def_bi, def_oi));
                self.worklist.push(*base);
                Some(true)
            }
            OpKind::CellLoad(cell) => {
                self.absorb_cell_load((def_bi, def_oi), *cell)?;
                Some(true)
            }
            _ => {
                self.slice_set.insert((def_bi, def_oi));
                def_op.kind.for_each_use(|u| self.worklist.push(u));
                Some(true)
            }
        }
    }

    fn absorb_cell_view(
        &mut self,
        def_loc: (RBlockId, usize),
        cell: CellId,
        empty_path: bool,
        mutable: bool,
    ) -> Option<()> {
        let sctx = self.ctx.slice_ctx;
        if !empty_path || sctx.mut_info.cell_stores[cell].len() != 1 {
            return None;
        }
        let (sbi, soi, sv) = sctx.mut_info.cell_stores[cell][0];
        if mutable {
            if !self.is_in_window(sbi, soi)
                || self.claimed.contains(&(sbi, soi))
                || sctx.mut_info.cell_has_real_drop[cell]
                || !sctx.mut_info.cell_uses[cell].iter().all(|loc| {
                    *loc == def_loc || *loc == (sbi, soi) || self.slice_set.contains(loc)
                })
            {
                return None;
            }
            self.slice_set.insert(def_loc);
            self.slice_set.insert((sbi, soi));
            self.local_cells.insert(cell);
            self.worklist.push(sv);
            return Some(());
        }
        if !sctx.mut_info.cell_mutated_in_place[cell]
            && sctx.doms.dominates(sbi, self.anchor.bi)
            && (sbi != self.anchor.bi || soi < self.anchor.anchor_oi)
        {
            let cell_ty = sctx.func.cells[cell].ty;
            if eq_class_of_with_rcfree(
                sctx.interns,
                sctx.heap,
                &sctx.facts.committed_rcfree,
                cell_ty,
            )
            .is_comparable()
            {
                self.dep_set.insert(KeyedDep::CellLoad(cell, cell_ty));
            } else {
                self.worklist.push(sv);
            }
            self.slice_set.insert(def_loc);
            return Some(());
        }
        None
    }

    fn absorb_cell_load(&mut self, def_loc: (RBlockId, usize), cell: CellId) -> Option<()> {
        let sctx = self.ctx.slice_ctx;
        if sctx.mut_info.cell_mutated_in_place[cell] || sctx.mut_info.cell_stores[cell].len() != 1 {
            return None;
        }
        let (sbi, soi, sv) = sctx.mut_info.cell_stores[cell][0];
        if !sctx.doms.dominates(sbi, self.anchor.bi)
            || (sbi == self.anchor.bi && soi >= self.anchor.anchor_oi)
        {
            return None;
        }
        let cell_ty = sctx.func.cells[cell].ty;
        if eq_class_of_with_rcfree(
            sctx.interns,
            sctx.heap,
            &sctx.facts.committed_rcfree,
            cell_ty,
        )
        .is_comparable()
        {
            self.dep_set.insert(KeyedDep::CellLoad(cell, cell_ty));
        } else {
            self.worklist.push(sv);
        }
        self.slice_set.insert(def_loc);
        Some(())
    }

    fn drain_deferred_multi(&mut self) -> bool {
        let sctx = self.ctx.slice_ctx;
        let ready: Vec<ValueId> = self
            .deferred_multi
            .iter()
            .copied()
            .filter(|&dv| {
                !sctx.du.term_uses[dv]
                    && sctx.du.uses[dv]
                        .iter()
                        .filter(|&&(ub, _)| sctx.doms.is_reachable(ub))
                        .all(|&(ub, uo)| {
                            self.slice_set.contains(&(ub, uo)) || self.is_noop_drop_loc(ub, uo)
                        })
            })
            .collect();
        if !ready.is_empty() {
            for dv in ready {
                self.deferred_multi.remove(&dv);
                self.visited.remove(&dv);
                self.worklist.push(dv);
            }
            return true;
        }
        if self.deferred_multi.is_empty() {
            return false;
        }
        let rem: Vec<ValueId> = std::mem::take(&mut self.deferred_multi)
            .into_iter()
            .collect();
        for dv in rem {
            self.finalized_ext.insert(dv);
            self.visited.remove(&dv);
            self.worklist.push(dv);
        }
        true
    }

    fn verify_safety(&self) -> Option<BTreeSet<(RBlockId, usize)>> {
        let sctx = self.ctx.slice_ctx;
        let func = sctx.func;
        let doms = sctx.doms;
        let bi = self.anchor.bi;
        let anchor_oi = self.anchor.anchor_oi;

        let mut noop_drops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
        for &(sb, so) in &self.slice_set {
            if (sb, so) == (bi, anchor_oi) {
                continue;
            }
            if let Some(res) = func.blocks[sb].op(so).and_then(|o| o.result) {
                if sctx.du.term_uses[res] {
                    return None;
                }
                for &(ub, uo) in &sctx.du.uses[res] {
                    if !doms.is_reachable(ub) || self.slice_set.contains(&(ub, uo)) {
                        continue;
                    }
                    if self.is_noop_drop_loc(ub, uo) {
                        noop_drops.insert((ub, uo));
                    } else {
                        return None;
                    }
                }
            }
            if super::super::common::op_sinks_past_move_or_mut(
                func,
                sctx.du,
                &self.slice_set,
                &self.local_cells,
                (sb, so),
                (bi, anchor_oi),
                &sctx.mut_info.move_locs,
                &sctx.mut_info.val_mut_locs,
                &sctx.mut_info.cell_stores,
                &sctx.mut_info.cell_mut_locs,
            ) {
                return None;
            }
        }
        for cell in &self.local_cells {
            if sctx.mut_info.cell_stores[*cell]
                .iter()
                .any(|&(sb, so, _)| !self.slice_set.contains(&(sb, so)))
            {
                return None;
            }
        }
        for dep in &self.dep_set {
            let v_opt = match *dep {
                KeyedDep::Val(v, _)
                | KeyedDep::RefDeref(v, _)
                | KeyedDep::ClosureUpvar { base: v, .. } => Some(v),
                KeyedDep::CellLoad(_, _) => None,
                KeyedDep::DiamondArmTag(_) | KeyedDep::GuardedCond(_) => return None,
            };
            if let Some(v) = v_opt {
                if let Some((db, do_)) = sctx.du.defs[v] {
                    if self.slice_set.contains(&(db, do_))
                        || !doms.dominates(db, bi)
                        || (db == bi && do_ >= anchor_oi)
                    {
                        return None;
                    }
                    let peeled = peel_copy_move_wrappers(func, sctx.interns, &sctx.du.defs, v);
                    if let Some((pb, po)) = sctx.du.defs[peeled] {
                        if func.blocks[pb].op(po).is_some_and(|op| {
                            is_fresh_uncached_dep_op(op, sctx.interns, &sctx.facts.element_ctors)
                        }) {
                            return None;
                        }
                    }
                } else if let Some(&(pb, _)) = sctx.mut_info.param_block.get(&v) {
                    if !doms.dominates(pb, bi) {
                        return None;
                    }
                } else {
                    return None;
                }
            }
        }
        Some(noop_drops)
    }
}

fn op_used_cell_in_keyed(kind: &OpKind) -> Option<CellId> {
    match kind {
        OpKind::CellLoad(c)
        | OpKind::CellStore { cell: c, .. }
        | OpKind::BorrowView {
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
        } => Some(*c),
        _ => None,
    }
}

fn is_freely_hoistable_in_entry(op: &Op, func: &Func, interns: &Interns) -> bool {
    let mut uses_ref_or_ptr = false;
    op.kind.for_each_use(|u| {
        if super::super::common::is_any_ref_or_ptr(&interns.types, func.values[u].ty) {
            uses_ref_or_ptr = true;
        }
    });
    if uses_ref_or_ptr {
        return false;
    }
    match &op.kind {
        OpKind::Const(_)
        | OpKind::CellAlloc(_)
        | OpKind::Copy(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::VtableEq { .. } => true,
        OpKind::Unary { op, .. } => matches!(op, UnaryOp::Not),
        OpKind::Binary { op, .. } => {
            !matches!(op, BinaryOp::Div | BinaryOp::Rem | BinaryOp::Offset)
        }
        OpKind::Cast { to, .. } => !is_mut_ref_or_mut_ptr(&interns.types, *to),
        OpKind::Call { .. } => matches!(
            call_host_intrinsic(op, interns),
            Some(
                HostIntrinsic::Undefined
                    | HostIntrinsic::Null
                    | HostIntrinsic::Init
                    | HostIntrinsic::Once
            )
        ),
        _ => false,
    }
}

struct Form2PartitionInput<'a> {
    region_blocks: &'a BTreeSet<RBlockId>,
    cold_owned: &'a BTreeSet<RBlockId>,
    claimed_ops: &'a BTreeSet<(RBlockId, usize)>,
    entry_bb: RBlockId,
    excluded_out: Option<ValueId>,
}

/// Partitions `entry_bb.plain_ops` into ops that MUST stay before the Form 2 cache check
/// (`entry_keep_ops`) vs ops that move into `region_entry_bb` (skipped on cache hit).
fn partition_form2_entry_ops(
    sctx: &SliceFuncCtx<'_>,
    inp: &Form2PartitionInput<'_>,
    has_external_use: &impl Fn(ValueId) -> bool,
) -> BTreeSet<usize> {
    let func = sctx.func;
    let du = sctx.du;
    let mut_info = sctx.mut_info;
    let doms = sctx.doms;
    let ops = &func.blocks[inp.entry_bb].plain_ops;
    let n = ops.len();
    let in_r_or_cold_block =
        |b: RBlockId| inp.region_blocks.contains(&b) || inp.cold_owned.contains(&b);

    let cell_used_or_any_dropped_outside = |c: CellId| -> bool {
        mut_info.cell_uses[c]
            .iter()
            .any(|&(ub, _)| doms.is_reachable(ub) && !in_r_or_cold_block(ub))
            || mut_info.cell_drop_locs[c]
                .iter()
                .any(|&(ub, _, _)| doms.is_reachable(ub) && !in_r_or_cold_block(ub))
    };
    let cell_used_or_real_dropped_outside = |c: CellId| -> bool {
        mut_info.cell_uses[c]
            .iter()
            .any(|&(ub, _)| doms.is_reachable(ub) && !in_r_or_cold_block(ub))
            || mut_info.cell_drop_locs[c].iter().any(|&(ub, _, is_real)| {
                is_real && doms.is_reachable(ub) && !in_r_or_cold_block(ub)
            })
    };

    let mut keep: BTreeSet<usize> = BTreeSet::new();
    for (oi, op) in ops.iter().enumerate() {
        if inp.claimed_ops.contains(&(inp.entry_bb, oi)) {
            keep.insert(oi);
            continue;
        }
        if op
            .result
            .is_some_and(|r| Some(r) != inp.excluded_out && has_external_use(r))
        {
            keep.insert(oi);
            continue;
        }
        match &op.kind {
            OpKind::CellAlloc(c) if cell_used_or_any_dropped_outside(*c) => {
                keep.insert(oi);
            }
            OpKind::CellStore { cell: c, .. }
            | OpKind::BorrowView {
                root: Root::Cell(c),
                mutable: true,
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                mutable: true,
                ..
            }
            | OpKind::Drop {
                root: Root::Cell(c),
                ..
            } if cell_used_or_real_dropped_outside(*c) => {
                keep.insert(oi);
            }
            OpKind::SetField { base: v, .. }
            | OpKind::SetDiscriminant { base: v, .. }
            | OpKind::BorrowView {
                root: Root::Value(v),
                mutable: true,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                mutable: true,
                ..
            } if Some(*v) != inp.excluded_out
                && (du.defs[*v].is_none_or(|(db, _)| db != inp.entry_bb)
                    || has_external_use(*v)) =>
            {
                keep.insert(oi);
            }
            _ => {}
        }
    }

    // Close backward over SSA defs, cell alloc/writes, value mutations, and non-hoistable barriers.
    loop {
        let prev_len = keep.len();
        let snapshot: Vec<usize> = keep.iter().copied().collect();
        for oi in snapshot {
            let op = &ops[oi];
            op.kind.for_each_use(|u| {
                if let Some((db, do_)) = du.defs[u] {
                    if db == inp.entry_bb && do_ < n {
                        keep.insert(do_);
                    }
                }
                for &(mb, mo) in &mut_info.val_mut_locs[u] {
                    if mb == inp.entry_bb && mo < oi {
                        keep.insert(mo);
                    }
                }
            });
            if let Some(c) = op_used_cell_in_keyed(&op.kind) {
                for (prev_oi, prev_op) in ops.iter().enumerate().take(oi) {
                    let touches_c = matches!(
                        &prev_op.kind,
                        OpKind::CellAlloc(pc)
                            | OpKind::CellStore { cell: pc, .. }
                            | OpKind::BorrowView {
                                root: Root::Cell(pc),
                                mutable: true,
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Cell(pc),
                                mutable: true,
                                ..
                            }
                            | OpKind::Drop {
                                root: Root::Cell(pc),
                                ..
                            } if *pc == c
                    );
                    if touches_c {
                        keep.insert(prev_oi);
                    }
                }
            }
            if !is_freely_hoistable_in_entry(op, func, sctx.interns) {
                for prev_oi in 0..oi {
                    keep.insert(prev_oi);
                }
            }
        }
        if keep.len() == prev_len {
            break;
        }
    }

    keep
}

struct Form2SesePlanner<'a> {
    ctx: CalleeScopeCtx<'a>,
    claimed_ops: &'a BTreeSet<(RBlockId, usize)>,
    claimed_blocks: &'a BTreeSet<RBlockId>,
    prior_scopes: &'a [KeyedSubScope],
    nested_plan: Option<&'a NestedListPlan>,
    entry_bb: RBlockId,
    exit_bb: RBlockId,
}

impl<'a> Form2SesePlanner<'a> {
    fn plan(self) -> Option<KeyedSubScope> {
        let region_blocks = self.collect_region_blocks()?;
        if region_blocks.len() < 2 || !self.verify_sese_structure(&region_blocks) {
            return None;
        }
        let cold_owned = self.collect_cold_owned(&region_blocks);
        let (out_val, out_is_exit_param, entry_keep_ops) =
            self.find_single_live_out(&region_blocks, &cold_owned)?;
        if !self.verify_no_claimed_overlap(&region_blocks, &entry_keep_ops) {
            return None;
        }
        if !self.is_region_worthy(&region_blocks, &entry_keep_ops) {
            return None;
        }

        let (ext_vals, ext_cells) = check_region_pure_and_collect_inputs(RegionPurityInput {
            env: self.ctx.env,
            ctx: self.ctx.slice_ctx,
            region_blocks: &region_blocks,
            cold_owned: &cold_owned,
            entry_bb: self.entry_bb,
            entry_keep_ops: &entry_keep_ops,
            extra_mutable_val: None,
            include_entry_params_as_external: true,
        })?;

        let deps = self.collect_and_validate_deps(ext_vals, ext_cells, &entry_keep_ops)?;
        let out_ty = self.ctx.slice_ctx.func.values[out_val].ty;
        let use_raw_js = self.check_output_cacheable(
            out_val,
            out_ty,
            &region_blocks,
            &cold_owned,
            &entry_keep_ops,
        )?;

        let used_params = used_entry_params_of_deps(&self.ctx.slice_ctx, &deps, self.prior_scopes);
        if used_params.len() >= self.ctx.total_non_zst_params {
            return None;
        }

        Some(KeyedSubScope {
            kind: KeyedSubScopeKind::SeseRegion {
                entry_bb: self.entry_bb,
                entry_keep_ops,
                exit_bb: self.exit_bb,
                region_blocks,
                out_is_exit_param,
            },
            out_val,
            out_ty,
            use_raw_js,
            deps,
            base_slot: 0,
        })
    }

    fn collect_region_blocks(&self) -> Option<BTreeSet<RBlockId>> {
        let func = self.ctx.slice_ctx.func;
        let can_reach_ret = self.ctx.can_reach_ret;
        let mut region_blocks: BTreeSet<RBlockId> = BTreeSet::from([self.entry_bb]);
        let mut work: Vec<RBlockId> = vec![self.entry_bb];
        while let Some(b) = work.pop() {
            if region_blocks.len() > 256 {
                return None;
            }
            match &func.blocks[b].term {
                RTerm::Goto(t) => {
                    if !can_reach_ret[t.block.0 as usize] {
                        return None;
                    }
                    if t.block != self.exit_bb && region_blocks.insert(t.block) {
                        work.push(t.block);
                    }
                }
                RTerm::Switch { cases, default, .. } => {
                    for c in cases {
                        if can_reach_ret[c.target.block.0 as usize]
                            && c.target.block != self.exit_bb
                            && region_blocks.insert(c.target.block)
                        {
                            work.push(c.target.block);
                        }
                    }
                    if can_reach_ret[default.block.0 as usize]
                        && default.block != self.exit_bb
                        && region_blocks.insert(default.block)
                    {
                        work.push(default.block);
                    }
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    if can_reach_ret[unwind.block.0 as usize]
                        || !can_reach_ret[normal.block.0 as usize]
                    {
                        return None;
                    }
                    if normal.block != self.exit_bb && region_blocks.insert(normal.block) {
                        work.push(normal.block);
                    }
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => return None,
            }
        }
        Some(region_blocks)
    }

    fn verify_sese_structure(&self, region_blocks: &BTreeSet<RBlockId>) -> bool {
        let doms = self.ctx.slice_ctx.doms;
        for &b in region_blocks {
            if !doms.dominates(self.entry_bb, b) {
                return false;
            }
            if b != self.entry_bb && self.claimed_blocks.contains(&b) {
                return false;
            }
            if let Some(np) = self.nested_plan {
                let overlaps_nested = match &np.kind {
                    NestedListKind::CalleeCall { block, .. } => b == *block,
                    NestedListKind::InlineLoop {
                        header,
                        loop_blocks,
                        ..
                    } => b == *header || loop_blocks.contains(&b),
                };
                if overlaps_nested {
                    return false;
                }
            }
            if b != self.entry_bb
                && doms.preds[b]
                    .iter()
                    .any(|&pred| doms.is_reachable(pred) && !region_blocks.contains(&pred))
            {
                return false;
            }
        }
        doms.preds[self.exit_bb]
            .iter()
            .all(|&pred| !doms.is_reachable(pred) || region_blocks.contains(&pred))
    }

    fn collect_cold_owned(&self, region_blocks: &BTreeSet<RBlockId>) -> BTreeSet<RBlockId> {
        let func = self.ctx.slice_ctx.func;
        let doms = self.ctx.slice_ctx.doms;
        let can_reach_ret = self.ctx.can_reach_ret;
        let mut cold_owned: BTreeSet<RBlockId> = BTreeSet::new();
        let mut cold_work: Vec<RBlockId> = Vec::new();
        for &b in region_blocks {
            func.blocks[b].term.for_each_target(|t| {
                let tb = t.block;
                if doms.is_reachable(tb)
                    && !can_reach_ret[tb.0 as usize]
                    && tb != self.exit_bb
                    && !region_blocks.contains(&tb)
                    && cold_owned.insert(tb)
                {
                    cold_work.push(tb);
                }
            });
        }
        while let Some(cb) = cold_work.pop() {
            func.blocks[cb].term.for_each_target(|t| {
                let tb = t.block;
                if doms.is_reachable(tb)
                    && !can_reach_ret[tb.0 as usize]
                    && tb != self.exit_bb
                    && !region_blocks.contains(&tb)
                    && cold_owned.insert(tb)
                {
                    cold_work.push(tb);
                }
            });
        }
        loop {
            let prev = cold_owned.clone();
            cold_owned.retain(|&cb| {
                doms.preds[cb].iter().all(|&pred| {
                    !doms.is_reachable(pred)
                        || region_blocks.contains(&pred)
                        || prev.contains(&pred)
                })
            });
            if cold_owned.len() == prev.len() {
                break;
            }
        }
        cold_owned
    }

    fn is_region_worthy(
        &self,
        region_blocks: &BTreeSet<RBlockId>,
        entry_keep_ops: &BTreeSet<usize>,
    ) -> bool {
        let sctx = self.ctx.slice_ctx;
        for &b in region_blocks {
            if self.ctx.in_loop[b.0 as usize] {
                return true;
            }
            for (oi, op) in sctx.func.blocks[b].all_ops().enumerate() {
                if b == self.entry_bb && entry_keep_ops.contains(&oi) {
                    continue;
                }
                if op_produces_jsx(
                    op,
                    sctx.func,
                    sctx.interns,
                    &sctx.du.defs,
                    self.ctx.env.items,
                    sctx.facts,
                ) {
                    return true;
                }
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } = &op.kind
                {
                    if sctx
                        .interns
                        .str(*link_name)
                        .is_some_and(|c| sctx.facts.nontrivial_fn.contains(c))
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn find_single_live_out(
        &self,
        region_blocks: &BTreeSet<RBlockId>,
        cold_owned: &BTreeSet<RBlockId>,
    ) -> Option<(ValueId, bool, BTreeSet<usize>)> {
        let sctx = self.ctx.slice_ctx;
        let func = sctx.func;
        let doms = sctx.doms;
        let du = sctx.du;
        let is_noop_drop_loc = |ub: RBlockId, uo: usize| -> bool {
            let Some(op) = func.blocks[ub].op(uo) else {
                return false;
            };
            matches!(
                &op.kind,
                OpKind::Drop { root, path, glue }
                    if is_effectively_noop_drop_with_rcfree(
                        func,
                        sctx.interns,
                        self.ctx.env.funcs,
                        Some(sctx.heap),
                        &sctx.facts.committed_rcfree,
                        *root,
                        path,
                        glue,
                    )
            )
        };
        let in_r_or_cold = |b: RBlockId| region_blocks.contains(&b) || cold_owned.contains(&b);
        let has_external_use = |v: ValueId| -> bool {
            let term_outside = du.term_uses[v]
                && func.blocks.iter_enumerated().any(|(tb, tblk)| {
                    doms.is_reachable(tb) && !in_r_or_cold(tb) && {
                        let mut used = false;
                        tblk.term.for_each_use(|u| {
                            if u == v {
                                used = true;
                            }
                        });
                        used
                    }
                });
            if term_outside {
                return true;
            }
            du.uses[v].iter().any(|&(ub, uo)| {
                doms.is_reachable(ub) && !in_r_or_cold(ub) && !is_noop_drop_loc(ub, uo)
            })
        };

        if func.blocks[self.exit_bb].params.len() == 1 {
            let ov = func.blocks[self.exit_bb].params[0];
            for &b in region_blocks {
                if b == self.entry_bb {
                    continue;
                }
                for &p in &func.blocks[b].params {
                    if has_external_use(p) {
                        return None;
                    }
                }
                for op in func.blocks[b].all_ops() {
                    if op.result.is_some_and(has_external_use) {
                        return None;
                    }
                }
            }
            if func.blocks[self.entry_bb]
                .invoke_op()
                .and_then(|o| o.result)
                .is_some_and(has_external_use)
            {
                return None;
            }
            let keep = partition_form2_entry_ops(
                &sctx,
                &Form2PartitionInput {
                    region_blocks,
                    cold_owned,
                    claimed_ops: self.claimed_ops,
                    entry_bb: self.entry_bb,
                    excluded_out: None,
                },
                &has_external_use,
            );
            return Some((ov, true, keep));
        }

        let mut strict_outs: BTreeSet<ValueId> = BTreeSet::new();
        for &b in region_blocks {
            if b == self.entry_bb {
                continue;
            }
            for &p in &func.blocks[b].params {
                if has_external_use(p) {
                    strict_outs.insert(p);
                }
            }
            for op in func.blocks[b].all_ops() {
                if let Some(res) = op.result {
                    if has_external_use(res) {
                        strict_outs.insert(res);
                    }
                }
            }
        }
        for (oi, op) in func.blocks[self.entry_bb].plain_ops.iter().enumerate() {
            let Some(res) = op.result else {
                continue;
            };
            if self.claimed_ops.contains(&(self.entry_bb, oi)) {
                continue;
            }
            let mutated_in_r = sctx.mut_info.val_mut_locs[res]
                .iter()
                .any(|&(mb, _)| region_blocks.contains(&mb));
            if mutated_in_r && has_external_use(res) {
                strict_outs.insert(res);
            }
        }
        if let Some(inv_res) = func.blocks[self.entry_bb]
            .invoke_op()
            .and_then(|o| o.result)
        {
            if has_external_use(inv_res) {
                strict_outs.insert(inv_res);
            }
        }
        if strict_outs.len() != 1 {
            return None;
        }
        let ov = *strict_outs.iter().next()?;
        let ov_def_bb = du.defs[ov]
            .map(|(db, _)| db)
            .or_else(|| sctx.mut_info.param_block.get(&ov).map(|&(pb, _)| pb))?;
        if !doms.dominates(ov_def_bb, self.exit_bb) {
            return None;
        }
        let keep = partition_form2_entry_ops(
            &sctx,
            &Form2PartitionInput {
                region_blocks,
                cold_owned,
                claimed_ops: self.claimed_ops,
                entry_bb: self.entry_bb,
                excluded_out: Some(ov),
            },
            &has_external_use,
        );
        if let Some((db, do_)) = du.defs[ov] {
            if db == self.entry_bb && keep.contains(&do_) {
                return None;
            }
        }
        Some((ov, false, keep))
    }

    fn verify_no_claimed_overlap(
        &self,
        region_blocks: &BTreeSet<RBlockId>,
        entry_keep_ops: &BTreeSet<usize>,
    ) -> bool {
        let func = self.ctx.slice_ctx.func;
        for &b in region_blocks {
            let blk = &func.blocks[b];
            let m_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
            for oi in 0..m_oi {
                if b == self.entry_bb && entry_keep_ops.contains(&oi) {
                    continue;
                }
                if self.claimed_ops.contains(&(b, oi)) {
                    return false;
                }
            }
        }
        true
    }

    fn collect_and_validate_deps(
        &self,
        ext_vals: Vec<ValueId>,
        ext_cells: Vec<CellId>,
        entry_keep_ops: &BTreeSet<usize>,
    ) -> Option<Vec<KeyedDep>> {
        let sctx = self.ctx.slice_ctx;
        let func = sctx.func;
        let doms = sctx.doms;
        let anchor_oi = entry_keep_ops
            .iter()
            .next_back()
            .map_or(0, |&last| last + 1);
        let mut dep_set: BTreeSet<KeyedDep> = BTreeSet::new();
        let mut work: Vec<ValueId> = ext_vals;
        let mut seen: BTreeSet<ValueId> = BTreeSet::new();
        for c in ext_cells {
            let cty = func.cells[c].ty;
            if eq_class_of_with_rcfree(sctx.interns, sctx.heap, &sctx.facts.committed_rcfree, cty)
                .is_comparable()
            {
                dep_set.insert(KeyedDep::CellLoad(c, cty));
            } else {
                let (_, _, sv) = sctx.mut_info.cell_stores[c].first().copied()?;
                work.push(sv);
            }
        }
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if sctx.interns.types.is_zst(func.values[v].ty)
                || is_zero_cost_leaf_val(func, sctx.interns, sctx.du, v)
            {
                continue;
            }
            add_value_or_ref_dep(
                &sctx,
                v,
                (self.entry_bb, anchor_oi),
                &mut dep_set,
                &mut work,
            )
            .ok()?;
        }
        if dep_set.len() > MAX_KEYED_DEPS {
            return None;
        }
        for dep in &dep_set {
            let v_opt = match *dep {
                KeyedDep::Val(v, _)
                | KeyedDep::RefDeref(v, _)
                | KeyedDep::ClosureUpvar { base: v, .. } => Some(v),
                KeyedDep::CellLoad(_, _) => None,
                KeyedDep::DiamondArmTag(_) | KeyedDep::GuardedCond(_) => return None,
            };
            if let Some(v) = v_opt {
                if let Some((db, do_)) = sctx.du.defs[v] {
                    if !doms.dominates(db, self.entry_bb)
                        || (db == self.entry_bb && !entry_keep_ops.contains(&do_))
                    {
                        return None;
                    }
                    let peeled = peel_copy_move_wrappers(func, sctx.interns, &sctx.du.defs, v);
                    if let Some((pb, po)) = sctx.du.defs[peeled] {
                        if func.blocks[pb].op(po).is_some_and(|op| {
                            is_fresh_uncached_dep_op(op, sctx.interns, &sctx.facts.element_ctors)
                        }) {
                            return None;
                        }
                    }
                } else if let Some(&(pb, _)) = sctx.mut_info.param_block.get(&v) {
                    if !doms.dominates(pb, self.entry_bb) {
                        return None;
                    }
                } else {
                    return None;
                }
            }
        }
        Some(dep_set.into_iter().collect())
    }

    fn check_output_cacheable(
        &self,
        out_val: ValueId,
        out_ty: TypeId,
        region_blocks: &BTreeSet<RBlockId>,
        cold_owned: &BTreeSet<RBlockId>,
        entry_keep_ops: &BTreeSet<usize>,
    ) -> Option<bool> {
        let sctx = self.ctx.slice_ctx;
        let func = sctx.func;
        let types = &sctx.interns.types;
        let in_r_or_cold = |b: RBlockId| region_blocks.contains(&b) || cold_owned.contains(&b);

        if is_cacheable_result_ty(types, out_ty) {
            if is_host_handle_like(types, out_ty) {
                if sctx.mut_info.val_mut_locs[out_val]
                    .iter()
                    .any(|&(mb, _)| sctx.doms.is_reachable(mb) && !in_r_or_cold(mb))
                {
                    return None;
                }
                let peeled_out =
                    peel_copy_move_wrappers(func, sctx.interns, &sctx.du.defs, out_val);
                if let Some((pb, po)) = sctx.du.defs[peeled_out] {
                    if func.blocks[pb].op(po).is_some_and(|op| {
                        matches!(
                            call_host_intrinsic(op, sctx.interns),
                            Some(HostIntrinsic::VecArr | HostIntrinsic::ArrLit)
                        )
                    }) {
                        let mut du_cache = BTreeMap::new();
                        if !super::super::read_only::is_read_only_vec_arr_js(
                            VecArrAuditEnv {
                                table: self.ctx.env.table,
                                funcs: self.ctx.env.funcs,
                                live: self.ctx.env.live,
                                items: self.ctx.env.items,
                                heap: Some(sctx.heap),
                                committed_rcfree: &sctx.facts.committed_rcfree,
                            },
                            &mut du_cache,
                            self.ctx.fn_name,
                            out_val,
                        ) {
                            return None;
                        }
                    }
                }
            }
            return Some(!is_direct_strict_eq_slot_ty(types, out_ty));
        }

        if is_raw_js_slot_storable_with_rcfree(
            sctx.interns,
            sctx.heap,
            &sctx.facts.committed_rcfree,
            out_ty,
        ) {
            let mut ignored_ops: BTreeSet<(JsName, RBlockId, usize)> = BTreeSet::new();
            for &b in region_blocks {
                let blk = &func.blocks[b];
                let m_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
                for oi in 0..m_oi {
                    if b == self.entry_bb && entry_keep_ops.contains(&oi) {
                        continue;
                    }
                    ignored_ops.insert((self.ctx.fn_name.clone(), b, oi));
                }
            }
            for &cb in cold_owned {
                let blk = &func.blocks[cb];
                let m_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
                for oi in 0..m_oi {
                    ignored_ops.insert((self.ctx.fn_name.clone(), cb, oi));
                }
            }
            if !are_read_only_gc_values(
                ReadOnlyAuditEnv {
                    table: self.ctx.env.table,
                    funcs: self.ctx.env.funcs,
                    live: self.ctx.env.live,
                    items: self.ctx.env.items,
                    render_pure: &sctx.facts.render_pure,
                    heap: Some(sctx.heap),
                    committed_rcfree: &sctx.facts.committed_rcfree,
                },
                &[(self.ctx.fn_name.clone(), out_val, false)],
                &ignored_ops,
            ) {
                return None;
            }
            return Some(true);
        }

        None
    }
}
