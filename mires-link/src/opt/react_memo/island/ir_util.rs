//! Shared IR predicates, peeling helpers, dead-op sweeping, and generic `UseAudit<P>` walker.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::block::Block;
use mires_marker_abi::descriptor::{BindingRoot, JsOp, MemberRoot};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{
    CallSemantic, ConstTree, GlobalReference, HostPayload, ItemId, StandardOperation, TypeId,
};
use mires_object::jir::types::{RepresentationCandidate, TypeKind, TypeTable};

use crate::item::{JsName, LinkItem};
use crate::jir::interns::{BytesId, Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{Carrier, Func, Op, OpKind, RBlockId, RCallee, RTerm, ValueId};
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};

use super::super::callbacks::{js_arg_method_name, unique_block_param_arg};
use super::super::common::{
    build_defs_and_uses, const_u32_val, decode_extern_desc, is_jsx_element_creation_call,
    is_react_hook_name, single_non_zst_field, DefsAndUses,
};
use super::super::eq_synth::SynthIds;
use super::{FuncTable, MAX_PEEL_DEPTH};

// =================================================================================================
// Generic Local Value-Use Audit (`UseAudit<P>`)
// =================================================================================================

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum TermUseMode {
    RejectAll,
    ForwardBlockParams,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct UseForwardFlags(u8);

impl UseForwardFlags {
    pub(super) const ALLOW_CAST: u8 = 1 << 0;
    pub(super) const ALLOW_SINGLE_FIELD: u8 = 1 << 1;
    pub(super) const STRICT_SINGLE_AGGREGATE_OCCURRENCE: u8 = 1 << 2;
    pub(super) const ALLOW_ERASE_READ: u8 = 1 << 3;
    pub(super) const REQUIRE_ERASE_READ_EXACT_VAL: u8 = 1 << 4;
    pub(super) const REQUIRE_FORWARD_RESULT: u8 = 1 << 5;

    pub(super) const COPY_MOVE_ONLY: Self = Self(0);

    pub(super) const STANDARD_JS_WRAPPER: Self =
        Self(Self::ALLOW_CAST | Self::ALLOW_SINGLE_FIELD | Self::ALLOW_ERASE_READ);

    #[inline]
    pub(super) const fn has(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    pub(super) const fn with(self, flag: u8) -> Self {
        Self(self.0 | flag)
    }
}

pub(super) enum UseStep {
    Accept,
    Reject,
    Follow(Option<ValueId>),
    TryForward,
}

pub(super) trait UseAuditPolicy {
    fn term_mode(&self) -> TermUseMode;
    fn forward_flags(&self) -> UseForwardFlags;
    fn on_return(&mut self, _v: ValueId) -> bool {
        false
    }
    fn on_op(&mut self, v: ValueId, bi: RBlockId, oi: usize, op: &Op) -> UseStep;
    fn on_forwarded_op(&mut self, _bi: RBlockId, _oi: usize) {}
    fn id_wrapper_tables(&self) -> Option<(&BTreeMap<JsName, LinkItem>, &FuncTable)> {
        None
    }
}

pub(super) struct UseAudit<'a, P: UseAuditPolicy> {
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
    pub(super) policy: P,
}

struct AuditWalk {
    seen: BTreeSet<ValueId>,
    stack: Vec<ValueId>,
}

impl AuditWalk {
    fn new(root: ValueId) -> Self {
        Self {
            seen: BTreeSet::from([root]),
            stack: vec![root],
        }
    }

    fn push(&mut self, v: ValueId) {
        if self.seen.insert(v) {
            self.stack.push(v);
        }
    }
}

impl<'a, P: UseAuditPolicy> UseAudit<'a, P> {
    pub(super) fn new(
        func: &'a Func,
        interns: &'a Interns,
        du: &'a DefsAndUses,
        policy: P,
    ) -> Self {
        Self {
            func,
            interns,
            du,
            policy,
        }
    }

    pub(super) fn run(&mut self, root: ValueId) -> bool {
        let mut walk = AuditWalk::new(root);
        let term_mode = self.policy.term_mode();

        while let Some(v) = walk.stack.pop() {
            if self.du.term_uses[v] && !self.step_term_uses(v, term_mode, &mut walk) {
                return false;
            }
            for &(bi, oi) in &self.du.uses[v] {
                let Some(op) = self.func.blocks[bi].op(oi) else {
                    return false;
                };
                match self.policy.on_op(v, bi, oi, op) {
                    UseStep::Accept => {}
                    UseStep::Reject => return false,
                    UseStep::Follow(res) => {
                        if let Some(r) = res {
                            walk.push(r);
                        }
                    }
                    UseStep::TryForward => {
                        if !self.step_standard_forward(v, (bi, oi), op, &mut walk) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    fn step_term_uses(&mut self, v: ValueId, mode: TermUseMode, walk: &mut AuditWalk) -> bool {
        if mode == TermUseMode::RejectAll {
            return false;
        }
        let mut ok = true;
        for blk in &self.func.blocks {
            match &blk.term {
                RTerm::Return(Some(rv)) if *rv == v => {
                    if !self.policy.on_return(v) {
                        ok = false;
                    }
                }
                RTerm::Throw(Some(rv)) if *rv == v => {
                    ok = false;
                }
                RTerm::Switch { scrut, .. } if *scrut == v => {
                    ok = false;
                }
                term => {
                    term.for_each_target(|t| {
                        for (pos, &arg) in t.args.iter().enumerate() {
                            if arg == v {
                                if let Some(&p) = self.func.blocks[t.block].params.get(pos) {
                                    walk.push(p);
                                } else {
                                    ok = false;
                                }
                            }
                        }
                    });
                }
            }
        }
        ok
    }

    fn step_standard_forward(
        &mut self,
        v: ValueId,
        site: (RBlockId, usize),
        op: &Op,
        walk: &mut AuditWalk,
    ) -> bool {
        let flags = self.policy.forward_flags();
        let (bi, oi) = site;
        let mut push_res = |res: Option<ValueId>, policy: &mut P| -> bool {
            let Some(r) = res else {
                return !flags.has(UseForwardFlags::REQUIRE_FORWARD_RESULT);
            };
            policy.on_forwarded_op(bi, oi);
            walk.push(r);
            true
        };

        match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => push_res(op.result, &mut self.policy),
            OpKind::Cast { .. } if flags.has(UseForwardFlags::ALLOW_CAST) => {
                push_res(op.result, &mut self.policy)
            }
            OpKind::Aggregate { fields, .. } if flags.has(UseForwardFlags::ALLOW_SINGLE_FIELD) => {
                let Some(r) = op.result else {
                    return false;
                };
                let Some((f, _)) =
                    single_non_zst_field(&self.interns.types, self.func.values[r].ty)
                else {
                    return false;
                };
                if fields.get(f as usize) != Some(&v) {
                    return false;
                }
                if flags.has(UseForwardFlags::STRICT_SINGLE_AGGREGATE_OCCURRENCE)
                    && fields
                        .iter()
                        .enumerate()
                        .any(|(i, &fv)| i != f as usize && fv == v)
                {
                    return false;
                }
                self.policy.on_forwarded_op(bi, oi);
                walk.push(r);
                true
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if flags.has(UseForwardFlags::ALLOW_SINGLE_FIELD)
                && *base == v
                && single_non_zst_field(&self.interns.types, self.func.values[*base].ty)
                    .is_some_and(|(f, _)| f == *field) =>
            {
                push_res(op.result, &mut self.policy)
            }
            OpKind::Drop { .. } => true,
            OpKind::Call { args, .. } => {
                if flags.has(UseForwardFlags::ALLOW_ERASE_READ)
                    && matches!(
                        call_host_intrinsic(op, self.interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    )
                    && args.len() == 1
                    && (!flags.has(UseForwardFlags::REQUIRE_ERASE_READ_EXACT_VAL) || args[0] == v)
                {
                    return push_res(op.result, &mut self.policy);
                }
                if let Some((table, funcs)) = self.policy.id_wrapper_tables() {
                    if identity_wrapper_arg(op, self.interns, table, funcs) == Some(v) {
                        return push_res(op.result, &mut self.policy);
                    }
                }
                false
            }
            _ => false,
        }
    }
}

// =================================================================================================
// Shared Small Audits Built on `UseAudit`
// =================================================================================================

pub(super) fn is_used_only_in_memo_cache_stores(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    root: ValueId,
) -> bool {
    struct Policy<'a> {
        func: &'a Func,
        interns: &'a Interns,
        du: &'a DefsAndUses,
    }
    impl UseAuditPolicy for Policy<'_> {
        fn term_mode(&self) -> TermUseMode {
            TermUseMode::RejectAll
        }
        fn forward_flags(&self) -> UseForwardFlags {
            UseForwardFlags::COPY_MOVE_ONLY
        }
        fn on_op(&mut self, v: ValueId, _bi: RBlockId, _oi: usize, op: &Op) -> UseStep {
            if let OpKind::Call { args, .. } = &op.kind {
                match call_host_intrinsic(op, self.interns) {
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3
                            && args[2] == v
                            && is_memo_cache_arr_val(
                                self.func,
                                self.interns,
                                &self.du.defs,
                                args[0],
                            ) =>
                    {
                        return UseStep::Accept;
                    }
                    Some(HostIntrinsic::ArrLit)
                        if op.result.is_some_and(|r| {
                            is_used_only_in_map_set_value(self.func, self.interns, self.du, r)
                        }) =>
                    {
                        return UseStep::Accept;
                    }
                    _ => return UseStep::Reject,
                }
            }
            UseStep::TryForward
        }
    }
    UseAudit::new(func, interns, du, Policy { func, interns, du }).run(root)
}

pub(super) fn is_used_only_in_map_set_value(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    root: ValueId,
) -> bool {
    struct Policy<'a> {
        interns: &'a Interns,
        saw_map_set: bool,
    }
    impl UseAuditPolicy for Policy<'_> {
        fn term_mode(&self) -> TermUseMode {
            TermUseMode::RejectAll
        }
        fn forward_flags(&self) -> UseForwardFlags {
            UseForwardFlags::COPY_MOVE_ONLY
        }
        fn on_op(&mut self, v: ValueId, _bi: RBlockId, _oi: usize, op: &Op) -> UseStep {
            if let OpKind::Call { args, .. } = &op.kind {
                if js_arg_method_name(op, self.interns).as_deref() == Some("set")
                    && args.len() == 3
                    && args[2] == v
                {
                    self.saw_map_set = true;
                    return UseStep::Accept;
                }
                return UseStep::Reject;
            }
            UseStep::TryForward
        }
    }
    let mut audit = UseAudit::new(
        func,
        interns,
        du,
        Policy {
            interns,
            saw_map_set: false,
        },
    );
    audit.run(root) && audit.policy.saw_map_set
}

pub(super) fn is_objlit_sole_children_val(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    args: &[ValueId],
    v: ValueId,
) -> bool {
    if !args.len().is_multiple_of(2) {
        return false;
    }
    let mut found_in_children = false;
    for pair in args.as_chunks::<2>().0 {
        if pair[0] == v {
            return false;
        }
        if pair[1] == v {
            let Some(k) = static_str_peeled(func, interns, defs, pair[0]) else {
                return false;
            };
            if k != "children" {
                return false;
            }
            found_in_children = true;
        }
    }
    found_in_children
}

// =================================================================================================
// Shared IR Rewriting Utilities
// =================================================================================================

pub(super) fn add_item_ref(item: &mut LinkItem, target: &JsName) {
    item.refs.insert(target.clone());
    if let Some(summary) = item.jir.summary_mut() {
        if !summary.deps.contains(target) {
            summary.deps.push(target.clone());
        }
    }
}

/// Ensures `dom_island_rt()` is available at index 0 of `RBlockId(0)`.
/// When `reuse_existing` is `Some((interns, rt_name))` and index 0 already calls `rt_name()`,
/// returns `(existing_rt_val, 0)`. Otherwise prepends the call and returns `(new_rt_val, 1)`.
pub(super) fn ensure_entry_rt_val(
    candidate: &mut Func,
    ids: &SynthIds,
    rt_item: ItemId,
    s_rt_name: StrId,
    reuse_existing: Option<(&Interns, &str)>,
) -> (ValueId, usize) {
    if let Some((interns, rt_name)) = reuse_existing {
        let existing_rt = candidate.blocks[RBlockId(0)]
            .plain_ops
            .first()
            .and_then(|op| match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    semantic: CallSemantic::Ordinary,
                    ..
                } if args.is_empty() && interns.str(*link_name) == Some(rt_name) => op.result,
                _ => None,
            });
        if let Some(rv) = existing_rt {
            return (rv, 0);
        }
    }

    let entry_origin = candidate.blocks[RBlockId(0)]
        .plain_ops
        .first()
        .map(|op| op.origin)
        .or_else(|| {
            candidate.blocks[RBlockId(0)]
                .invoke_op()
                .map(|op| op.origin)
        })
        .unwrap_or(OriginId(0));
    let rt_val = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, entry_origin);
    candidate.blocks[RBlockId(0)].plain_ops.insert(
        0,
        Op {
            result: Some(rt_val),
            origin: entry_origin,
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: rt_item,
                    link_name: s_rt_name,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        },
    );
    (rt_val, 1)
}

/// Iteratively deletes unused ops starting from `work` whenever `should_remove(v, def_op)` returns
/// `true`, converting removed `RTerm::Invoke` ops into `RTerm::Goto(normal)`.
pub(super) fn sweep_dead_value_ops(
    candidate: &mut Func,
    mut work: Vec<ValueId>,
    mut should_remove: impl FnMut(ValueId, &Op) -> bool,
) {
    let mut du_cur = build_defs_and_uses(candidate);
    while let Some(v) = work.pop() {
        if !du_cur.uses[v].is_empty() || du_cur.term_uses[v] {
            continue;
        }
        let Some((bi, oi)) = du_cur.defs[v] else {
            continue;
        };
        let Some(def_op) = candidate.blocks[bi].op(oi) else {
            continue;
        };
        if !should_remove(v, def_op) {
            continue;
        }
        let mut operands = Vec::new();
        def_op.kind.for_each_use(|u| operands.push(u));
        if oi < candidate.blocks[bi].plain_ops.len() {
            candidate.blocks[bi].plain_ops.remove(oi);
        } else {
            let old_term = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
            if let RTerm::Invoke { normal, .. } = old_term {
                candidate.blocks[bi].term = RTerm::Goto(normal);
            } else {
                candidate.blocks[bi].term = old_term;
                continue;
            }
        }
        work.extend(operands);
        du_cur = build_defs_and_uses(candidate);
    }
}

// =================================================================================================
// Shared Predicates, Peeling, and Const-Tree Walkers
// =================================================================================================

pub(super) struct JsxCallInfo {
    pub(super) is_create_element: bool,
}

pub(super) fn match_jsx_call(op: &Op, interns: &Interns) -> Option<JsxCallInfo> {
    if !is_jsx_element_creation_call(op, interns) {
        return None;
    }
    let desc = decode_extern_desc(op, interns)?;
    Some(JsxCallInfo {
        is_create_element: desc.name == "createElement",
    })
}

pub(super) fn react_element_objlit_ref(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
) -> Option<ValueId> {
    let OpKind::Call { args, .. } = &op.kind else {
        return None;
    };
    if args.len() != 10 {
        return None;
    }
    for pair in args.as_chunks::<2>().0 {
        if static_str_peeled(func, interns, defs, pair[0]).as_deref() == Some("ref") {
            return Some(pair[1]);
        }
    }
    None
}

pub(super) fn unique_return_value(func: &Func) -> Option<ValueId> {
    let mut ret: Option<ValueId> = None;
    for blk in &func.blocks {
        if let RTerm::Return(Some(v)) = blk.term {
            if ret.is_some_and(|r| r != v) {
                return None;
            }
            ret = Some(v);
        }
    }
    ret
}

pub(super) fn block_param_incoming_args(func: &Func, v: ValueId) -> Option<Vec<ValueId>> {
    for (bi, blk) in func.blocks.iter_enumerated() {
        if bi == RBlockId(0) {
            continue;
        }
        let Some(pos) = blk.params.iter().position(|&p| p == v) else {
            continue;
        };
        let mut incoming = Vec::new();
        for pblk in &func.blocks {
            pblk.term.for_each_target(|t| {
                if t.block == bi {
                    if let Some(&arg) = t.args.get(pos) {
                        incoming.push(arg);
                    }
                }
            });
        }
        return Some(incoming);
    }
    None
}

pub(super) fn is_memo_cache_arr_val(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> bool {
    let peeled = peel_value(func, interns, defs, val);
    let Some((bi, oi)) = defs[peeled] else {
        return false;
    };
    func.blocks[bi]
        .op(oi)
        .is_some_and(|op| is_memo_cache_alloc(op, interns).is_some())
}

pub(super) fn is_map_get_entry_val(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> bool {
    let peeled = peel_value(func, interns, defs, val);
    let Some((bi, oi)) = defs[peeled] else {
        return false;
    };
    func.blocks[bi]
        .op(oi)
        .is_some_and(|op| js_arg_method_name(op, interns).as_deref() == Some("get"))
}

/// Collects every `sa[2]` value written by `SlotSet(cache_arr, slot_idx, val)` in `func` matching
/// the peeled `cache_arr` and constant `slot_idx_val`. Returns `None` if `slot_idx_val` is not a
/// constant `u32` or no matching `SlotSet` is found.
pub(super) fn collect_slot_set_values(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    cache_arr: ValueId,
    slot_idx_val: ValueId,
) -> Option<Vec<ValueId>> {
    let slot_idx = const_u32_val(func, &interns.types, defs, slot_idx_val)?;
    let cache_base = peel_value(func, interns, defs, cache_arr);
    let mut stored = Vec::new();
    for blk in &func.blocks {
        for sop in blk.all_ops() {
            if call_host_intrinsic(sop, interns) == Some(HostIntrinsic::SlotSet) {
                if let OpKind::Call { args: sa, .. } = &sop.kind {
                    if sa.len() == 3
                        && peel_value(func, interns, defs, sa[0]) == cache_base
                        && const_u32_val(func, &interns.types, defs, sa[1]) == Some(slot_idx)
                    {
                        stored.push(sa[2]);
                    }
                }
            }
        }
    }
    (!stored.is_empty()).then_some(stored)
}

pub(super) fn is_mut_ref_to_vec(types: &TypeTable, ty: TypeId) -> bool {
    let Some(pt) = types.pointee(types.peeled(ty)) else {
        return false;
    };
    types
        .get(types.peeled(pt))
        .is_some_and(|d| d.candidate() == RepresentationCandidate::Vec)
}

pub(super) fn is_vec_push_call(
    func: &Func,
    types: &TypeTable,
    semantic: &CallSemantic,
    args: &[ValueId],
) -> bool {
    args.len() == 2
        && (matches!(
            semantic,
            CallSemantic::Standard(
                StandardOperation::VecPush
                    | StandardOperation::VecPushMut
                    | StandardOperation::NativeVecPush
                    | StandardOperation::NativeVecPushMut
            )
        ) || (matches!(semantic, CallSemantic::Ordinary)
            && is_mut_ref_to_vec(types, func.values[args[0]].ty)))
}

pub(in super::super) fn is_object_is_call(op: &Op, interns: &Interns) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
        return false;
    };
    matches!(
        desc.op,
        JsOp::Call {
            root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
            ..
        } if desc.name == "Object.is"
    )
}

/// Returns `true` iff `link_name` is a pure single-parameter identity wrapper (`fn(x) { return x }`)
/// such as an uninlined `JsObject::into_value` / newtype conversion helper.
pub(super) fn is_identity_wrapper_fn(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
    link_name: &str,
) -> bool {
    let Some(Ok(callee)) = funcs.get(link_name) else {
        return false;
    };
    let Some(c_interns) = table.get(link_name).and_then(|it| it.jir.interns()) else {
        return false;
    };
    let params = &callee.blocks[RBlockId(0)].params;
    if params.len() != 1 {
        return false;
    }
    let p0 = params[0];
    let c_du = build_defs_and_uses(callee);

    let mut stack = vec![RBlockId(0)];
    let mut seen = BTreeSet::from([RBlockId(0)]);
    let mut saw_return = false;

    while let Some(bi) = stack.pop() {
        if seen.len() > 16 {
            return false;
        }
        let blk = &callee.blocks[bi];
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Cast { .. }
                | OpKind::Const(_)
                | OpKind::Aggregate { .. }
                | OpKind::Field { variant: None, .. }
                | OpKind::Drop { .. } => {}
                OpKind::Call { args, .. }
                    if args.len() == 1
                        && matches!(
                            call_host_intrinsic(op, c_interns),
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                        ) => {}
                _ => return false,
            }
        }
        match &blk.term {
            RTerm::Goto(t) => {
                if seen.insert(t.block) {
                    stack.push(t.block);
                }
            }
            RTerm::Return(Some(rv)) => {
                if peel_value(callee, c_interns, &c_du.defs, *rv) != p0 {
                    return false;
                }
                saw_return = true;
            }
            RTerm::Unreachable => {}
            _ => return false,
        }
    }
    saw_return
}

/// If `op` is a 1-arg ordinary direct call to a pure identity wrapper, returns its single argument.
pub(super) fn identity_wrapper_arg(
    op: &Op,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
) -> Option<ValueId> {
    let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    else {
        return None;
    };
    if args.len() == 1
        && interns
            .str(*link_name)
            .is_some_and(|cname| is_identity_wrapper_fn(table, funcs, cname))
    {
        Some(args[0])
    } else {
        None
    }
}

pub(super) fn peel_value_with_id_wrap(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..MAX_PEEL_DEPTH {
        let p = peel_value(func, interns, defs, v);
        let Some((bi, oi)) = defs[p] else {
            return p;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            return p;
        };
        if let Some(arg0) = identity_wrapper_arg(op, interns, table, funcs) {
            v = arg0;
            continue;
        }
        return p;
    }
    v
}

pub(super) fn for_each_const_fn_ref<'a>(
    root: &'a ConstTree,
    interns: &'a Interns,
    mut f: impl FnMut(&'a str),
) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Global {
                target: GlobalReference::Function(target),
                ..
            } => {
                if let Some(name) = interns.str(target.link_name) {
                    f(name);
                }
            }
            ConstTree::Aggregate(items)
            | ConstTree::Slice(items)
            | ConstTree::ConstSlot {
                elements: items, ..
            } => {
                stack.extend(items.iter());
            }
            ConstTree::Variant { fields, .. } => {
                stack.extend(fields.iter());
            }
            ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
                stack.push(inner.as_ref());
            }
            _ => {}
        }
    }
}

pub(super) fn for_each_const_global_ref<'a>(
    root: &'a ConstTree,
    interns: &'a Interns,
    mut f: impl FnMut(&'a str),
) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Global { target, .. } => {
                if let Some(name) = target.link_name().and_then(|s| interns.str(s)) {
                    f(name);
                }
            }
            ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
                if let Some(name) = interns.str(target.link_name) {
                    f(name);
                }
            }
            ConstTree::Dyn { data, vtable, .. } => {
                if let Some(name) = interns.str(*vtable) {
                    f(name);
                }
                stack.push(data.as_ref());
            }
            ConstTree::Aggregate(items)
            | ConstTree::Slice(items)
            | ConstTree::ConstSlot {
                elements: items, ..
            } => {
                stack.extend(items.iter());
            }
            ConstTree::Variant { fields, .. } => {
                stack.extend(fields.iter());
            }
            ConstTree::Reference(inner) => {
                stack.push(inner.as_ref());
            }
            _ => {}
        }
    }
}

pub(super) fn supported_hook_method(op: &Op, interns: &Interns) -> Option<&'static str> {
    let desc = decode_extern_desc(op, interns)?;
    let JsOp::Call {
        root: BindingRoot::Module(spec),
        ..
    } = desc.op
    else {
        return None;
    };
    match (spec.as_str(), desc.name.as_str()) {
        ("react", "useState") => Some("us"),
        ("react", "useReducer") => Some("ur"),
        ("react", "useRef") => Some("uf"),
        ("react", "useMemo") => Some("um"),
        ("react", "useEffect") => Some("ue"),
        ("react", "useLayoutEffect") => Some("ul"),
        ("react", "useContext") => Some("ux"),
        ("react", "useId") => Some("ui"),
        ("react/compiler-runtime", "c") => Some("c"),
        _ => None,
    }
}

pub(super) fn is_unsupported_hook_call(op: &Op, interns: &Interns) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
        return false;
    };
    let JsOp::Call {
        root: BindingRoot::Module(spec),
        ..
    } = desc.op
    else {
        return false;
    };
    match (spec.as_str(), desc.name.as_str()) {
        ("react", "useSyncExternalStore" | "useTransition" | "useDeferredValue" | "use")
        | ("react-dom", "createPortal") => true,
        ("react", name) if is_react_hook_name(name) => supported_hook_method(op, interns).is_none(),
        _ => false,
    }
}

pub(super) fn is_create_context_call(op: &Op, interns: &Interns) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
        return false;
    };
    matches!(
        desc.op,
        JsOp::Call {
            root: BindingRoot::Module(ref spec),
            ..
        } if spec.as_str() == "react" && desc.name == "createContext"
    )
}

pub(super) fn is_error_or_suspense_op(op: &Op, interns: &Interns) -> bool {
    if let Some(desc) = decode_extern_desc(op, interns) {
        if matches!(
            desc.op,
            JsOp::Get {
                root: MemberRoot::Module(ref spec),
                ..
            } if spec.as_str() == "react" && matches!(desc.name.as_str(), "Suspense" | "Component")
        ) {
            return true;
        }
    }
    if let OpKind::Call { semantic, .. } = &op.kind {
        if let Some(HostPayload::Block(bytes_id)) = semantic.host_payload() {
            if let Some(text) = raw_block_text(interns, *bytes_id) {
                if text.contains("getDerivedStateFromError") || text.contains("componentDidCatch") {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn raw_block_text(interns: &Interns, bytes_id: BytesId) -> Option<String> {
    let text = std::str::from_utf8(interns.bytes(bytes_id)?).ok()?;
    Block::decode(text).ok().map(|b| b.text)
}

pub(super) fn const_bool_val(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<bool> {
    for _ in 0..MAX_PEEL_DEPTH {
        let Some((bi, oi)) = defs[v] else {
            v = unique_block_param_arg(func, v)?;
            continue;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                if matches!(
                    table.get(table.peeled(func.values[v].ty)).map(|d| &d.kind),
                    Some(TypeKind::Bool)
                ) {
                    return Some(*bits != 0);
                }
                return None;
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Aggregate { fields, .. } => {
                let (f, _) = single_non_zst_field(table, func.values[v].ty)?;
                v = *fields.get(f as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(table, func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                v = *base;
            }
            _ => return None,
        }
    }
    None
}

pub(super) fn peel_value(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..MAX_PEEL_DEPTH {
        let Some((bi, oi)) = defs[v] else {
            let Some(arg) = unique_block_param_arg(func, v) else {
                break;
            };
            v = arg;
            continue;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            break;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => v = *s,
            OpKind::Aggregate { fields, .. } => {
                let Some((f, _)) = single_non_zst_field(&interns.types, func.values[v].ty) else {
                    break;
                };
                let Some(&inner) = fields.get(f as usize) else {
                    break;
                };
                v = inner;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(&interns.types, func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                v = *base;
            }
            OpKind::Call { args, .. }
                if matches!(
                    call_host_intrinsic(op, interns),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) && args.len() == 1 =>
            {
                v = args[0];
            }
            _ => break,
        }
    }
    v
}

pub(super) fn static_str_peeled(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    v: ValueId,
) -> Option<String> {
    let peeled = peel_value(func, interns, defs, v);
    let (bi, oi) = defs[peeled]?;
    let op = func.blocks[bi].op(oi)?;
    match &op.kind {
        OpKind::Const(ConstTree::Str(id)) => interns.str(*id).map(str::to_owned),
        OpKind::Const(ConstTree::Reference(inner)) => match inner.as_ref() {
            ConstTree::Str(id) => interns.str(*id).map(str::to_owned),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn is_null_or_undef_val(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    v: ValueId,
) -> bool {
    let peeled = peel_value(func, interns, defs, v);
    let Some((bi, oi)) = defs[peeled] else {
        return false;
    };
    let Some(op) = func.blocks[bi].op(oi) else {
        return false;
    };
    matches!(
        call_host_intrinsic(op, interns),
        Some(HostIntrinsic::Null | HostIntrinsic::Undefined)
    )
}

/// Returns `true` when `ty` is guaranteed to hold a string value (`&str`, `str`, `String`),
/// which as a React element `type` can only ever be a host HTML/SVG tag string.
pub(super) fn is_string_tag_ty(types: &TypeTable, ty: TypeId) -> bool {
    let peeled = types.peeled(ty);
    let Some(desc) = types.get(peeled) else {
        return false;
    };
    if desc.candidate() == RepresentationCandidate::String {
        return true;
    }
    match &desc.kind {
        TypeKind::Str => true,
        TypeKind::Reference { pointee, .. } => {
            types.get(types.peeled(*pointee)).is_some_and(|pd| {
                matches!(pd.kind, TypeKind::Str)
                    || pd.candidate() == RepresentationCandidate::String
            })
        }
        _ => false,
    }
}

/// Recognizes `clone_element_with_key(el, key)` (`ObjLit` whose `type` is `PropGet(raw, "type")`
/// and `props` is `PropGet(raw, "props")` on the same `raw` element).
pub(super) fn is_element_clone_objlit(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    rel: super::super::analysis::ReactElementObjLit,
) -> bool {
    let prop_get_base = |v: ValueId, expected_key: &str| -> Option<ValueId> {
        let p = peel_value(func, interns, defs, v);
        let (bi, oi) = defs[p]?;
        let op = func.blocks[bi].op(oi)?;
        if call_host_intrinsic(op, interns) != Some(HostIntrinsic::PropGet) {
            return None;
        }
        let OpKind::Call { args, .. } = &op.kind else {
            return None;
        };
        if args.len() == 2
            && static_str_peeled(func, interns, defs, args[1]).as_deref() == Some(expected_key)
        {
            Some(peel_value(func, interns, defs, args[0]))
        } else {
            None
        }
    };
    match (
        prop_get_base(rel.tag_or_comp, "type"),
        prop_get_base(rel.props, "props"),
    ) {
        (Some(b1), Some(b2)) => b1 == b2,
        _ => false,
    }
}
