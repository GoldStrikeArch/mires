//! Context-sensitive interprocedural event-only `Callback` escape audit.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{CallSemantic, CastKind, TypeId};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::call_host_intrinsic;

use super::super::analysis::ElementCtorHelper;
use super::super::common::*;
use super::super::island::is_object_is_call;
use super::super::MAX_INTERPROC_CALLBACK_STATES;
use super::helpers::{
    is_dom_event_prop_key, is_intrinsic_react_element_objlit, is_js_callback_wrapper,
    js_arg_method_name, objlit_stores_val_only_in_dom_event_props, static_tag_str_of,
};
use super::inner_cache::{InnerCacheMemo, InnerSlotArrayAuditEnv};
use super::private_cache::PrivateCacheIndex;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum CallbackTrack {
    /// Tracking the callback handle itself (`path.is_empty()`), or packed inside a Rust `Aggregate`
    /// (struct, props, tuple, `Option::Some`, `Closure` env) at `path`.
    Direct(SmallFieldPath),
    /// Tracking a JS array literal (`entry_arr`) storing the callback handle ONLY at constant
    /// element index `idx`.
    ArrSlot(usize),
    /// Tracking a JS event-handler `JsFn` (created by `Callback0..4 | CallbackMut | CallbackOnce |
    /// CallbackDisposable`). Must be placed under a DOM `on*` event prop key before entering a
    /// JSX element props object (`EventProps`).
    EventJsVal,
    /// Tracking a JS props object whose callback property keys are strictly React DOM `on*` event
    /// handlers: safe once passed as the props argument to an intrinsic DOM tag element creation
    /// (`jsx`/`jsxs`/`createElement`, `ElementCtorHelper`, or React 19 direct element `ObjLit`).
    EventProps,
}

impl CallbackTrack {
    const fn is_direct_empty(self) -> bool {
        matches!(self, Self::Direct(p) if p.is_empty())
    }

    const fn is_direct_nonempty(self) -> bool {
        matches!(self, Self::Direct(p) if !p.is_empty())
    }

    const fn is_event_fn(self) -> bool {
        self.is_direct_empty() || matches!(self, Self::EventJsVal)
    }

    const fn is_flat_js(self) -> bool {
        self.is_direct_empty()
            || matches!(self, Self::ArrSlot(_) | Self::EventJsVal | Self::EventProps)
    }
}

/// Immutable program and owner-component context for event-only callback escape auditing.
pub(super) struct CallbackAuditCtx<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    pub(super) items: &'a ItemIndex,
    pub(super) owner_fn: &'a JsName,
    pub(super) owner_cache_aliases: &'a BTreeSet<ValueId>,
    pub(super) owner_slot_gets: &'a BTreeMap<usize, Vec<ValueId>>,
    pub(super) private_caches: &'a PrivateCacheIndex,
    pub(super) element_ctors: &'a BTreeMap<JsName, ElementCtorHelper>,
}

/// Fail-closed interprocedural escape audit proving that a `Callback` `HostBox` stored in
/// `(owner_fn, cache_aliases, owner_slot)` is strictly event-only (never passed to any React hook,
/// never invoked synchronously during render, never stored into statics or unknown externals).
pub(super) fn is_strictly_event_only_callback(
    ctx: &CallbackAuditCtx<'_>,
    owner_slot: usize,
    seeds: &[ValueId],
) -> bool {
    EventOnlyCallbackAuditor::new(ctx, owner_slot, seeds).run()
}

struct ActiveUse<'a> {
    fname: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    val: ValueId,
    track: CallbackTrack,
    stack: u32,
}

struct EventOnlyCallbackAuditor<'a> {
    ctx: &'a CallbackAuditCtx<'a>,
    owner_slot: usize,
    func_cache: BTreeMap<JsName, DefsAndUses>,
    inner_cache_memo: InnerCacheMemo,
    stacks: CallStackPool,
    visited: BTreeSet<(JsName, ValueId, CallbackTrack, u32)>,
    visited_cells: BTreeSet<(JsName, CellId, CallbackTrack, u32)>,
    work: Vec<(JsName, ValueId, CallbackTrack, u32)>,
}

impl<'a> EventOnlyCallbackAuditor<'a> {
    fn new(ctx: &'a CallbackAuditCtx<'a>, owner_slot: usize, seeds: &[ValueId]) -> Self {
        let mut this = Self {
            ctx,
            owner_slot,
            func_cache: BTreeMap::new(),
            inner_cache_memo: BTreeMap::new(),
            stacks: CallStackPool::new(),
            visited: BTreeSet::new(),
            visited_cells: BTreeSet::new(),
            work: Vec::new(),
        };
        for &seed in seeds {
            this.push_st(
                ctx.owner_fn.clone(),
                seed,
                CallbackTrack::Direct(SmallFieldPath::empty()),
                CallStackPool::EMPTY,
            );
        }
        this
    }

    fn push_st(&mut self, fname: JsName, v: ValueId, track: CallbackTrack, stack: u32) {
        let st = (fname, v, track, stack);
        if self.visited.insert(st.clone()) {
            self.work.push(st);
        }
    }

    fn run(mut self) -> bool {
        while let Some((fname, val, track, stack)) = self.work.pop() {
            if self.visited.len() > MAX_INTERPROC_CALLBACK_STATES {
                return false;
            }
            let (Some(Ok(func)), Some(interns)) = (
                self.ctx.funcs.get(&fname),
                self.ctx.table.get(&fname).and_then(|it| it.jir.interns()),
            ) else {
                return false;
            };
            if !self.func_cache.contains_key(&fname) {
                self.func_cache
                    .insert(fname.clone(), build_defs_and_uses(func));
            }
            let uses_copy: Vec<(RBlockId, usize)> = self.func_cache[&fname].uses[val].clone();
            let has_term_use = self.func_cache[&fname].term_uses[val];

            let cur = ActiveUse {
                fname: &fname,
                func,
                interns,
                val,
                track,
                stack,
            };
            if has_term_use && !self.step_term_uses(&cur) {
                return false;
            }
            for (bi, oi) in uses_copy {
                let Some(op) = func.blocks[bi].op(oi) else {
                    return false;
                };
                if !self.step_op(&cur, bi, oi, op) {
                    return false;
                }
            }
        }
        true
    }

    fn step_term_uses(&mut self, cur: &ActiveUse<'_>) -> bool {
        for block in &cur.func.blocks {
            match &block.term {
                RTerm::Return(Some(rv)) if *rv == cur.val => {
                    let Some((frame, parent_stack)) = self.stacks.pop(cur.stack) else {
                        return false;
                    };
                    let caller_fn = frame.caller_fn.clone();
                    if let Some(call_res) = frame.call_res {
                        self.push_st(caller_fn, call_res, cur.track, parent_stack);
                    }
                }
                RTerm::Throw(Some(rv)) if *rv == cur.val => return false,
                RTerm::Switch { scrut, .. } if *scrut == cur.val => return false,
                _ => {}
            }
            let mut edge_ok = true;
            let mut next_params = Vec::new();
            block.term.for_each_target(|target| {
                for (pos, &arg) in target.args.iter().enumerate() {
                    if arg == cur.val {
                        if let Some(&param) = cur.func.blocks[target.block].params.get(pos) {
                            next_params.push(param);
                        } else {
                            edge_ok = false;
                        }
                    }
                }
            });
            if !edge_ok {
                return false;
            }
            for param in next_params {
                self.push_st(cur.fname.clone(), param, cur.track, cur.stack);
            }
        }
        true
    }

    fn step_proj_view(
        &mut self,
        cur: &ActiveUse<'_>,
        res: ValueId,
        root_ty: TypeId,
        proj: &[Proj],
    ) -> bool {
        let types = &cur.interns.types;
        if proj.is_empty() {
            self.push_st(cur.fname.clone(), res, cur.track, cur.stack);
            return true;
        }
        if let CallbackTrack::Direct(path) = cur.track {
            match step_field_path_proj(types, root_ty, proj, path) {
                ProjStepResult::Matched(next_p) => {
                    self.push_st(
                        cur.fname.clone(),
                        res,
                        CallbackTrack::Direct(next_p),
                        cur.stack,
                    );
                    true
                }
                ProjStepResult::SiblingField => true,
                ProjStepResult::SubFieldOfTarget | ProjStepResult::Unsupported => false,
            }
        } else if is_single_field_proj_path(types, root_ty, proj) {
            self.push_st(cur.fname.clone(), res, cur.track, cur.stack);
            true
        } else {
            false
        }
    }

    fn step_cell_store(&mut self, cur: &ActiveUse<'_>, cell: CellId) -> bool {
        if !self
            .visited_cells
            .insert((cur.fname.clone(), cell, cur.track, cur.stack))
        {
            return true;
        }
        for cblk in &cur.func.blocks {
            for cop in cblk.all_ops() {
                match &cop.kind {
                    OpKind::CellAlloc(c) | OpKind::CellStore { cell: c, .. } if *c == cell => {}
                    OpKind::CellLoad(c) if *c == cell => {
                        let Some(res) = cop.result else { return false };
                        self.push_st(cur.fname.clone(), res, cur.track, cur.stack);
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: proj,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path: proj,
                        ..
                    } if *c == cell => {
                        let Some(res) = cop.result else { return false };
                        if !self.step_proj_view(cur, res, cur.func.cells[*c].ty, proj) {
                            return false;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue,
                        ..
                    } if *c == cell && !is_noop_drop_glue(glue, self.ctx.funcs, cur.interns) => {
                        return false;
                    }
                    _ => {}
                }
            }
        }
        true
    }

    fn step_op(&mut self, cur: &ActiveUse<'_>, bi: RBlockId, oi: usize, op: &Op) -> bool {
        let types = &cur.interns.types;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) if *s == cur.val => {
                let Some(res) = op.result else { return false };
                self.push_st(cur.fname.clone(), res, cur.track, cur.stack);
                true
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                ..
            } if *s == cur.val => {
                let Some(res) = op.result else { return false };
                self.push_st(cur.fname.clone(), res, cur.track, cur.stack);
                true
            }
            OpKind::Discriminant(_) if cur.track.is_direct_nonempty() => true,
            OpKind::SetDiscriminant { base, .. }
                if *base == cur.val && cur.track.is_direct_nonempty() =>
            {
                true
            }
            OpKind::StoreThrough { ptr, v }
                if *ptr == cur.val && *v != cur.val && cur.track.is_direct_nonempty() =>
            {
                true
            }
            OpKind::SetField { base, v, .. }
                if *base == cur.val && *v != cur.val && cur.track.is_direct_nonempty() =>
            {
                true
            }
            OpKind::Drop { glue, .. } => is_noop_drop_glue(glue, self.ctx.funcs, cur.interns),
            OpKind::CellStore { cell, v: value } if *value == cur.val => {
                self.step_cell_store(cur, *cell)
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path: proj,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path: proj,
                ..
            } if *v == cur.val => {
                let Some(res) = op.result else { return false };
                self.step_proj_view(cur, res, cur.func.values[*v].ty, proj)
            }
            OpKind::Field { base, field, .. } if *base == cur.val => {
                let Some(res) = op.result else { return false };
                if let Some((sf, _)) = single_non_zst_field(types, cur.func.values[*base].ty) {
                    if sf == *field {
                        self.push_st(cur.fname.clone(), res, cur.track, cur.stack);
                    }
                    true
                } else if let CallbackTrack::Direct(path) = cur.track {
                    let Some((popped, exp)) = path.pop() else {
                        return false;
                    };
                    if exp == *field {
                        self.push_st(
                            cur.fname.clone(),
                            res,
                            CallbackTrack::Direct(popped),
                            cur.stack,
                        );
                    }
                    true
                } else {
                    false
                }
            }
            OpKind::Aggregate { fields, .. } => {
                let Some(res) = op.result else { return false };
                let res_ty = cur.func.values[res].ty;
                if let Some((f, _)) = single_non_zst_field(types, res_ty) {
                    if fields.get(f as usize) == Some(&cur.val) {
                        self.push_st(cur.fname.clone(), res, cur.track, cur.stack);
                    }
                    return true;
                }
                match cur.track {
                    CallbackTrack::Direct(path) => {
                        for (fi, &fv) in fields.iter().enumerate() {
                            if fv == cur.val {
                                let Some(next_path) = path.push(fi as u32) else {
                                    return false;
                                };
                                self.push_st(
                                    cur.fname.clone(),
                                    res,
                                    CallbackTrack::Direct(next_path),
                                    cur.stack,
                                );
                            }
                        }
                        true
                    }
                    CallbackTrack::ArrSlot(_)
                    | CallbackTrack::EventJsVal
                    | CallbackTrack::EventProps => false,
                }
            }
            OpKind::Call { .. } => self.step_call(cur, bi, oi, op),
            _ => false,
        }
    }

    fn step_call(&mut self, cur: &ActiveUse<'_>, bi: RBlockId, oi: usize, op: &Op) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if let Some(intrinsic) = call_host_intrinsic(op, cur.interns) {
            return self.step_intrinsic(cur, bi, oi, op, intrinsic, args);
        }
        if is_object_is_call(op, cur.interns) && cur.track.is_flat_js() {
            return true;
        }
        if cur.track == CallbackTrack::EventProps {
            let defs = &self.func_cache[cur.fname].defs;
            if is_jsx_element_creation_call(op, cur.interns)
                && args.len() >= 2
                && args[0] != cur.val
                && args[1] == cur.val
                && !args[2..].contains(&cur.val)
                && static_tag_str_of(cur.func, cur.interns, defs, args[0]).is_some()
            {
                return true;
            }
            if let RCallee::Direct { link_name, .. } = callee {
                if matches!(semantic, CallSemantic::Ordinary) {
                    if let Some(ctor) = cur
                        .interns
                        .str(*link_name)
                        .and_then(|s| self.ctx.element_ctors.get(s))
                    {
                        if ctor
                            .props_param
                            .is_some_and(|pi| args.get(pi) == Some(&cur.val))
                            && args
                                .iter()
                                .enumerate()
                                .all(|(i, &a)| Some(i) == ctor.props_param || a != cur.val)
                            && args.get(ctor.type_param).is_some_and(|&tv| {
                                static_tag_str_of(cur.func, cur.interns, defs, tv).is_some()
                            })
                        {
                            return true;
                        }
                    }
                }
            }
        }
        // Any React hook or other `HostPayload::Extern` / `Block` -> REJECT!
        if semantic.is_host() {
            return false;
        }
        // Direct Rust callee (e.g., `ActionRow::__mires_render_keyed_cached`,
        // `ActionRow__cached`, `ActiveKeyedList::put_next`, `IntoEventHandler`,
        // `Iterator::map`, `from_iter`): follow context-sensitively!
        let RCallee::Direct { link_name, .. } = callee else {
            return false;
        };
        let Some(callee_s) = cur.interns.str(*link_name) else {
            return false;
        };
        let callee_name = JsName::new(callee_s.to_owned());
        let Some(Ok(callee_func)) = self.ctx.funcs.get(&callee_name) else {
            return false;
        };
        if is_empty_noop_fn(callee_func) {
            return true;
        }
        let Some(next_stack) = self.stacks.push(
            cur.stack,
            CallFrame {
                caller_fn: cur.fname.clone(),
                call_bi: bi,
                call_oi: oi,
                call_res: op.result,
            },
        ) else {
            return false;
        };
        for (pos, &arg) in args.iter().enumerate() {
            if arg == cur.val {
                let Some(&callee_param) = callee_func.params().get(pos) else {
                    return false;
                };
                self.push_st(callee_name.clone(), callee_param, cur.track, next_stack);
            }
        }
        true
    }

    fn step_intrinsic(
        &mut self,
        cur: &ActiveUse<'_>,
        bi: RBlockId,
        oi: usize,
        op: &Op,
        intrinsic: HostIntrinsic,
        args: &[ValueId],
    ) -> bool {
        let is_flat_js = cur.track.is_flat_js();
        match intrinsic {
            HostIntrinsic::Erase
            | HostIntrinsic::Read
            | HostIntrinsic::RawToJs
            | HostIntrinsic::RawFromJs
            | HostIntrinsic::OpaqueToJs
            | HostIntrinsic::OpaqueFromJs
                if args == [cur.val] && is_flat_js =>
            {
                let Some(res) = op.result else { return false };
                self.push_st(cur.fname.clone(), res, cur.track, cur.stack);
                true
            }
            HostIntrinsic::StrictEq | HostIntrinsic::IsUndefined | HostIntrinsic::IsNull
                if is_flat_js =>
            {
                true
            }
            HostIntrinsic::SlotSet if args.len() == 3 && args[2] == cur.val => {
                self.step_slot_set(cur, args)
            }
            HostIntrinsic::SlotGet if args.len() == 2 && args[0] == cur.val => {
                let CallbackTrack::ArrSlot(k) = cur.track else {
                    return false;
                };
                let defs_ref = &self.func_cache[cur.fname].defs;
                let Some(read_idx) = const_u32_val(cur.func, &cur.interns.types, defs_ref, args[1])
                else {
                    return false;
                };
                if read_idx == k {
                    if let Some(res) = op.result {
                        self.push_st(
                            cur.fname.clone(),
                            res,
                            CallbackTrack::Direct(SmallFieldPath::empty()),
                            cur.stack,
                        );
                    }
                }
                true
            }
            HostIntrinsic::ArrLit => self.step_arr_lit(cur, op.result, args),
            HostIntrinsic::ObjLit if cur.track == CallbackTrack::EventProps => {
                is_intrinsic_react_element_objlit(
                    op,
                    cur.func,
                    cur.interns,
                    &self.func_cache[cur.fname].defs,
                    cur.val,
                )
            }
            HostIntrinsic::ObjLit if cur.track.is_event_fn() => {
                let defs = &self.func_cache[cur.fname].defs;
                if !objlit_stores_val_only_in_dom_event_props(
                    cur.func,
                    cur.interns,
                    defs,
                    args,
                    cur.val,
                ) {
                    return false;
                }
                let Some(res) = op.result else { return false };
                self.push_st(cur.fname.clone(), res, CallbackTrack::EventProps, cur.stack);
                true
            }
            HostIntrinsic::PropSet
                if args.len() == 3
                    && args[0] == cur.val
                    && args[2] != cur.val
                    && cur.track == CallbackTrack::EventProps =>
            {
                true
            }
            HostIntrinsic::PropSet
                if args.len() == 3 && args[2] == cur.val && cur.track.is_event_fn() =>
            {
                let defs = &self.func_cache[cur.fname].defs;
                if !static_tag_str_of(cur.func, cur.interns, defs, args[1])
                    .is_some_and(|k| is_dom_event_prop_key(&k))
                {
                    return false;
                }
                self.push_st(
                    cur.fname.clone(),
                    args[0],
                    CallbackTrack::EventProps,
                    cur.stack,
                );
                true
            }
            intr if is_js_callback_wrapper(intr) && cur.track.is_direct_nonempty() => {
                if let Some(jsfn_res) = op.result {
                    self.push_st(
                        cur.fname.clone(),
                        jsfn_res,
                        CallbackTrack::EventJsVal,
                        cur.stack,
                    );
                }
                true
            }
            // Synchronous `BoxRef` on a DIFFERENT `HostBox` (e.g., `items.with`) whose closure
            // captures `on_bump` at non-empty `path`: trace into the closure body! Calling `BoxRef`
            // on `on_bump`'s own handle (`args[0]`) is ALWAYS rejected below.
            HostIntrinsic::BoxRef
                if args.len() == 2
                    && args[1] == cur.val
                    && args[0] != cur.val
                    && cur.track.is_direct_nonempty() =>
            {
                let Some(clos_fn) = resolve_closure_fn_name(
                    cur.func.values[cur.val].ty,
                    cur.interns,
                    self.ctx.items,
                ) else {
                    return false;
                };
                let Some(Ok(cf)) = self.ctx.funcs.get(&clos_fn) else {
                    return false;
                };
                let Some(&p0) = cf.params().first() else {
                    return false;
                };
                let Some(next_stack) = self.stacks.push(
                    cur.stack,
                    CallFrame {
                        caller_fn: cur.fname.clone(),
                        call_bi: bi,
                        call_oi: oi,
                        call_res: op.result,
                    },
                ) else {
                    return false;
                };
                self.push_st(clos_fn, p0, cur.track, next_stack);
                true
            }
            // Synchronous `BoxRef`/`BoxMut`/`BoxVal`/`BoxTake`/`BoxDrop` on the callback itself or
            // any other host intrinsic -> REJECT!
            _ => false,
        }
    }

    fn step_slot_set_owner_or_inner(
        &mut self,
        cur: &ActiveUse<'_>,
        args: &[ValueId],
        next_track: CallbackTrack,
        skip_owner_slot: bool,
    ) -> bool {
        let defs_ref = &self.func_cache[cur.fname].defs;
        let Some(slot_idx) = const_u32_val(cur.func, &cur.interns.types, defs_ref, args[1]) else {
            return false;
        };
        let local_cache_aliases =
            (cur.fname == self.ctx.owner_fn).then_some(self.ctx.owner_cache_aliases);
        if local_cache_aliases.is_some_and(|ca| ca.contains(&args[0])) {
            if !skip_owner_slot || slot_idx != self.owner_slot {
                if let Some(other_reads) = self.ctx.owner_slot_gets.get(&slot_idx) {
                    for &rv in other_reads {
                        self.push_st(
                            self.ctx.owner_fn.clone(),
                            rv,
                            next_track,
                            CallStackPool::EMPTY,
                        );
                    }
                }
            }
            return true;
        }
        let env = InnerSlotArrayAuditEnv {
            table: self.ctx.table,
            funcs: self.ctx.funcs,
            private_caches: self.ctx.private_caches,
            stacks: &self.stacks,
        };
        let Some(inner_gets) = env.audit(
            &mut self.func_cache,
            &mut self.inner_cache_memo,
            cur.fname,
            args[0],
            cur.stack,
        ) else {
            return false;
        };
        if let Some(reads) = inner_gets.get(&slot_idx) {
            for (rfn, rv) in reads {
                self.push_st(rfn.clone(), *rv, next_track, cur.stack);
            }
        }
        true
    }

    fn push_private_cache_retrieved(
        &mut self,
        keys: &BTreeSet<(usize, u32)>,
        arr_slot: usize,
        stack: u32,
    ) -> bool {
        let site_filter = self.stacks.top(stack).and_then(|f| {
            self.ctx.private_caches.call_site_kc_slots.get(&(
                f.caller_fn.clone(),
                f.call_bi,
                f.call_oi,
            ))
        });
        let mut matched_any = false;
        for &(kc_slot, pid) in keys {
            if site_filter.is_some_and(|allowed| !allowed.contains(&kc_slot)) {
                continue;
            }
            matched_any = true;
            if let Some(entries) = self
                .ctx
                .private_caches
                .retrieved_entries
                .get(&(kc_slot, pid))
            {
                for (r_fn, r_val) in entries {
                    self.push_st(
                        r_fn.clone(),
                        *r_val,
                        CallbackTrack::ArrSlot(arr_slot),
                        CallStackPool::EMPTY,
                    );
                }
            }
        }
        matched_any
    }

    fn step_slot_set(&mut self, cur: &ActiveUse<'_>, args: &[ValueId]) -> bool {
        match cur.track {
            CallbackTrack::Direct(p) if p.is_empty() => self.step_slot_set_owner_or_inner(
                cur,
                args,
                CallbackTrack::Direct(SmallFieldPath::empty()),
                true,
            ),
            CallbackTrack::EventJsVal => {
                self.step_slot_set_owner_or_inner(cur, args, CallbackTrack::EventJsVal, false)
            }
            CallbackTrack::ArrSlot(k) => {
                let defs_ref = &self.func_cache[cur.fname].defs;
                let keys = if let Some(set) = self
                    .ctx
                    .private_caches
                    .array_stores
                    .get(&(cur.fname.clone(), args[0]))
                {
                    Some(set)
                } else if let Some(set) = self
                    .ctx
                    .private_caches
                    .boxed_entry_stores
                    .get(&(cur.fname.clone(), args[0]))
                {
                    (const_u32_val(cur.func, &cur.interns.types, defs_ref, args[1]) == Some(1))
                        .then_some(set)
                } else {
                    None
                };
                let Some(keys) = keys else {
                    return false;
                };
                self.push_private_cache_retrieved(keys, k, cur.stack)
            }
            _ => false,
        }
    }

    fn step_arr_lit(
        &mut self,
        cur: &ActiveUse<'_>,
        res: Option<ValueId>,
        args: &[ValueId],
    ) -> bool {
        match cur.track {
            CallbackTrack::Direct(p) if p.is_empty() => {
                let Some(res) = res else { return false };
                let matches_indices: Vec<usize> = args
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &a)| (a == cur.val).then_some(i))
                    .collect();
                let next_track = if let [k] = matches_indices.as_slice() {
                    CallbackTrack::ArrSlot(*k)
                } else {
                    CallbackTrack::EventJsVal
                };
                self.push_st(cur.fname.clone(), res, next_track, cur.stack);
                true
            }
            CallbackTrack::ArrSlot(k) => {
                let Some(res) = res else { return false };
                let du_now = &self.func_cache[cur.fname];
                let stored_only_in_private_map = args.len() == 2
                    && args[1] == cur.val
                    && args[0] != cur.val
                    && !du_now.term_uses[res]
                    && !du_now.uses[res].is_empty()
                    && du_now.uses[res].iter().all(|&(mbi, moi)| {
                        cur.func.blocks[mbi].op(moi).is_some_and(|mop| {
                            let OpKind::Call { args: margs, .. } = &mop.kind else {
                                return false;
                            };
                            margs.len() == 3
                                && margs[2] == res
                                && js_arg_method_name(mop, cur.interns).as_deref() == Some("set")
                                && self
                                    .ctx
                                    .private_caches
                                    .map_stores
                                    .contains_key(&(cur.fname.clone(), margs[0]))
                        })
                    });
                if stored_only_in_private_map {
                    let map_uses: Vec<(RBlockId, usize)> = du_now.uses[res].clone();
                    let mut matched_any = false;
                    for (mbi, moi) in map_uses {
                        if let Some(mop) = cur.func.blocks[mbi].op(moi) {
                            if let OpKind::Call { args: margs, .. } = &mop.kind {
                                if let Some(keys) = self
                                    .ctx
                                    .private_caches
                                    .map_stores
                                    .get(&(cur.fname.clone(), margs[0]))
                                {
                                    if self.push_private_cache_retrieved(keys, k, cur.stack) {
                                        matched_any = true;
                                    }
                                }
                            }
                        }
                    }
                    matched_any
                } else {
                    self.push_st(cur.fname.clone(), res, CallbackTrack::EventJsVal, cur.stack);
                    true
                }
            }
            CallbackTrack::EventJsVal => {
                let Some(res) = res else { return false };
                self.push_st(cur.fname.clone(), res, CallbackTrack::EventJsVal, cur.stack);
                true
            }
            _ => false,
        }
    }
}
