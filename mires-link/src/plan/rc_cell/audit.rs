//! Reachability, closed-world vtable indexing, interprocedural borrow-effect propagation,
//! per-function structural/guard-escape auditing, and forward CFG borrow-overlap verification.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use mires_jir_ssa::repr::{
    BlockTarget, CellId, Func, NativeMapAction, NativeMapKey, Op, OpKind, PreAbi, Proj, RBlockId,
    RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use mires_jsast::jsast;
use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, MemberRoot, ReturnKind};
use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    GlobalReference, HostPayload, ItemId, StandardOperation, StaticBody, StaticRef, StaticStep,
    UnaryOp, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumBoundaryKind, FieldIdx, FieldKey,
    RepresentationCandidate, TypeId, TypeKind, TypeTable, VariantIdx,
};
use mires_object::object::ItemKind;
use mires_runtime::rt_helper::ShimHelper;

use crate::analysis::graph::{Lattice, Worklist, WorklistSolver};
use crate::analysis::intrinsic::{IntrinsicId, MemEffect};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::plan::native_types::{NativeBody, ReprCx};
use crate::ptr_key::TypeTableKey;

use super::discover::{
    collect_dyn_unsize_edges, deref_peeled, deref_unpeeled, direct_dyn_ty_and_principal,
    dyn_ty_is_noop_drop, host_payload_cannot_forge_dyn_local, payload_is_drop_free_with_dyn,
    scan_const_tree_dyn_facts, Discovery, DynUnsizeAcc, LocalCountObservedRc, LocalNoopDropDyn,
};
use super::{CellKind, CellOpKind, RcMakeMutClone, RcOpKind, RcPayloadKind, RcPlanState, RcTier};

fn collect_const_tree_links<'a>(
    tree: &ConstTree,
    interns: &'a Interns,
    out: &mut BTreeSet<&'a str>,
) {
    let mut stack: Vec<&ConstTree> = vec![tree];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. } => {}
            ConstTree::Aggregate(fields)
            | ConstTree::Variant { fields, .. }
            | ConstTree::Slice(fields)
            | ConstTree::ConstSlot {
                elements: fields, ..
            } => {
                for f in fields {
                    stack.push(f);
                }
            }
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Dyn { data, vtable, .. } => {
                stack.push(data);
                if let Some(s) = interns.str(*vtable) {
                    out.insert(s);
                }
            }
            ConstTree::Global { target, .. } => match target {
                mires_object::jir::semantic::GlobalReference::Function(r) => {
                    if let Some(s) = interns.str(r.link_name) {
                        out.insert(s);
                    }
                }
                mires_object::jir::semantic::GlobalReference::Static(r) => {
                    if let Some(s) = interns.str(r.link_name) {
                        out.insert(s);
                    }
                }
                mires_object::jir::semantic::GlobalReference::Type(_) => {}
            },
            ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
                if let Some(s) = interns.str(target.link_name) {
                    out.insert(s);
                }
            }
        }
    }
}

/// Borrowed view of the active `rcfree` / `rc_counted` / `cell_form` candidate sets for one
/// fixpoint iteration.
#[derive(Clone, Copy)]
pub(super) struct ActivePlanView<'a> {
    pub(super) discovery: &'a Discovery,
    pub(super) active_rc: &'a BTreeSet<TypeId>,
    pub(super) active_rc_counted: &'a BTreeSet<TypeId>,
    pub(super) active_cell: &'a BTreeSet<TypeId>,
}

/// Accumulated `Rc`/`Arc` and cell disqualifications collected during one audit iteration.
#[derive(Default)]
pub(super) struct AuditDisqualifications {
    pub(super) rc: BTreeSet<TypeId>,
    pub(super) cell: BTreeSet<TypeId>,
    /// Reachable `Rc<str>::ptr_eq` / `Arc<str>::ptr_eq` items observed at >= 1 verified
    /// `PartialEq` identity shortcut call site in this iteration.
    pub(super) verified_rc_str_ptr_eq_items: BTreeSet<JsName>,
    /// Reachable `Rc<T>::as_ptr` / `Arc<T>::as_ptr` items observed at >= 1 verified
    /// identity-only call site in this iteration.
    pub(super) verified_rc_as_ptr_items: BTreeSet<JsName>,
}

/// Shared read-only tables and active candidate state for reachability, vtable/fn-ptr indexing,
/// and interprocedural borrow-effect computation.
pub(super) struct ReachabilityCx<'a, F> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) cx: &'a ReprCx<'a>,
    pub(super) default_allocator: bool,
    pub(super) active_rcfree: &'a BTreeSet<TypeId>,
    pub(super) committed_native_types: &'a BTreeSet<TypeId>,
    pub(super) existing_bodies: &'a BTreeMap<JsName, NativeBody>,
    pub(super) existing_ssa_bodies: &'a BTreeMap<JsName, VerifiedFunc<PreAbi>>,
    pub(super) item_id_to_name: &'a BTreeMap<ItemId, Option<JsName>>,
    pub(super) view: ActivePlanView<'a>,
    pub(super) rc_counted_drop_is_noop: &'a BTreeSet<TypeId>,
    pub(super) cell_drop_is_noop: &'a BTreeSet<TypeId>,
}

/// Compact read-only context for proving closure/payload drop-freeness during call-effect and
/// borrow-overlap analysis.
#[derive(Clone, Copy)]
struct DropFreeProofCx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    active_rcfree: &'a BTreeSet<TypeId>,
    committed_native_types: &'a BTreeSet<TypeId>,
    default_allocator: bool,
    heap: &'a crate::analysis::heap::HeapPlan,
    local_noop_dyn: &'a LocalNoopDropDyn,
    local_count_observed_rc: &'a LocalCountObservedRc,
}

impl<F> ReachabilityCx<'_, F> {
    fn drop_free_cx(&self) -> DropFreeProofCx<'_> {
        DropFreeProofCx {
            table: self.table,
            active_rcfree: self.active_rcfree,
            committed_native_types: self.committed_native_types,
            default_allocator: self.default_allocator,
            heap: self.cx.heap,
            local_noop_dyn: &self.view.discovery.local_noop_drop_dyn,
            local_count_observed_rc: &self.view.discovery.local_count_observed_rc,
        }
    }
}

impl<F: Borrow<Func>> ReachabilityCx<'_, F> {
    fn enqueue_skipped_native_rc_drop_glues(
        &self,
        item: &LinkItem,
        seen: &mut BTreeSet<JsName>,
        queue: &mut VecDeque<JsName>,
    ) {
        let Some((pointee, slice_elem)) =
            crate::analysis::heap::native_rc::native_rc_drop_item_elem_tys(item)
        else {
            return;
        };
        let Some(interns) = item.jir.interns() else {
            return;
        };
        let types = &interns.types;
        for ty in std::iter::once(pointee).chain(slice_elem) {
            if let Some(glue) = self
                .cx
                .drop_glue
                .get(&ty)
                .or_else(|| self.cx.drop_glue.get(&types.peeled(ty)))
                .and_then(|g| self.live.get(g.as_str()))
            {
                if seen.insert(glue.clone()) {
                    queue.push_back(glue.clone());
                }
            }
        }
    }

    fn enqueue_live_non_dead_hook(
        &self,
        target_str: &str,
        seen: &mut BTreeSet<JsName>,
        queue: &mut VecDeque<JsName>,
    ) {
        // An active `rc_cell` item (including a `NativeRc*` hook pruned from `live` by
        // `filter_live_for_repr`) must still enter `reachable` so `commit_rc_candidates` emits
        // its Tier-0/Tier-1 inline op and native body without expanding its fallback body.
        if let Some((rc_name, info)) = self
            .view
            .discovery
            .supported_rc_items
            .get_key_value(target_str)
        {
            if self.view.active_rc.contains(&info.rc_ty) {
                if seen.insert(rc_name.clone()) {
                    queue.push_back(rc_name.clone());
                }
                return;
            }
        }
        if let Some(callee) = self.table.get(target_str) {
            if crate::analysis::heap::is_dead_native_hook_item(self.cx.heap, callee) {
                self.enqueue_skipped_native_rc_drop_glues(callee, seen, queue);
                return;
            }
        }
        if let Some(target) = self.live.get(target_str) {
            if seen.insert(target.clone()) {
                queue.push_back(target.clone());
            }
        }
    }

    fn enqueue_ssa_direct_targets(
        &self,
        func: &Func,
        interns: &Interns,
        seen: &mut BTreeSet<JsName>,
        queue: &mut VecDeque<JsName>,
    ) {
        for block in &func.blocks {
            for op in block.all_ops() {
                let direct_name = match &op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } => interns.str(*link_name),
                    OpKind::Call {
                        callee: RCallee::Foreign { symbol, .. },
                        ..
                    } => interns.str(*symbol).filter(|s| {
                        self.table
                            .get(*s)
                            .is_some_and(|item| item.kind == ItemKind::Fn)
                    }),
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => interns.str(target.link_name),
                    OpKind::Intrinsic { name, args, .. }
                        if interns.str(*name) == Some("const_eval_select") =>
                    {
                        resolve_const_eval_select_runtime_callee(func, args, interns)
                    }
                    OpKind::Call { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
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
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => None,
                };
                if let Some(target_str) = direct_name {
                    self.enqueue_live_non_dead_hook(target_str, seen, queue);
                }
                if let OpKind::Call {
                    semantic: CallSemantic::Host(payload),
                    args,
                    ..
                }
                | OpKind::Host { payload, args } = &op.kind
                {
                    if let Some((callee_name, drop_glue)) = resolve_box_borrow_targets(
                        func,
                        interns,
                        payload,
                        args,
                        self.item_id_to_name,
                        self.cx.drop_glue,
                        self.drop_free_cx(),
                    ) {
                        self.enqueue_live_non_dead_hook(callee_name, seen, queue);
                        if let Some(dg) = drop_glue {
                            self.enqueue_live_non_dead_hook(dg, seen, queue);
                        }
                    }
                }
                if let OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    args,
                    ..
                } = &op.kind
                {
                    if let Some(InterceptedStdCallEffect::ElemDrop { drop_glue, .. }) =
                        classify_intercepted_std_call_effect(
                            func,
                            interns,
                            self.drop_free_cx(),
                            self.cx.drop_glue,
                            op.result,
                            *std_op,
                            args,
                            false,
                        )
                    {
                        self.enqueue_live_non_dead_hook(drop_glue, seen, queue);
                    }
                }
                if let OpKind::NativeRc(rc) = &op.kind {
                    if !rc.meta.drop_is_noop
                        && matches!(
                            rc.action,
                            mires_jir_ssa::repr::NativeRcAction::Drop { .. }
                                | mires_jir_ssa::repr::NativeRcAction::DecStrong { .. }
                        )
                    {
                        for ty in
                            std::iter::once(rc.meta.pointee_ty).chain(rc.meta.pointee.elem_ty())
                        {
                            let peeled = interns.types.peeled(ty);
                            if let Some(dg) = self
                                .cx
                                .drop_glue
                                .get(&ty)
                                .or_else(|| self.cx.drop_glue.get(&peeled))
                            {
                                self.enqueue_live_non_dead_hook(dg.as_str(), seen, queue);
                            }
                        }
                    }
                }
                if let OpKind::NativeVec(nv) = &op.kind {
                    if !nv.meta.drop_is_noop
                        && matches!(
                            nv.action,
                            mires_jir_ssa::repr::NativeVecAction::Clear { .. }
                                | mires_jir_ssa::repr::NativeVecAction::Truncate { .. }
                                | mires_jir_ssa::repr::NativeVecAction::Insert { .. }
                                | mires_jir_ssa::repr::NativeVecAction::Resize { .. }
                        )
                    {
                        let ty = nv.meta.elem_ty;
                        let peeled = interns.types.peeled(ty);
                        if let Some(dg) = self
                            .cx
                            .drop_glue
                            .get(&ty)
                            .or_else(|| self.cx.drop_glue.get(&peeled))
                        {
                            self.enqueue_live_non_dead_hook(dg.as_str(), seen, queue);
                        }
                    }
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "scans live and dead-pruned SSA blocks for reachability edges and dead fallback symbols"
    )]
    fn collect_func_reach_edges<'b>(
        &self,
        func: &Func,
        interns: &'b Interns,
    ) -> (Vec<&'b str>, Vec<&'b str>) {
        let fold_const = func_returns_never(func, &interns.types);
        let live_blocks = if fold_const {
            Some(live_blocks_with_const_switches(
                func, self.table, interns, true, false,
            ))
        } else {
            let cfg_live = cfg_reachable_blocks(func);
            cfg_live.iter().any(|&b| !b).then_some(cfg_live)
        };
        let mut dead_fallbacks: Vec<&'b str> = Vec::new();
        let mut direct_targets: Vec<&'b str> = Vec::new();
        for (bi, block) in func.blocks.iter().enumerate() {
            if live_blocks.as_ref().is_some_and(|lb| !lb[bi]) {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            ..
                        } => {
                            if let Some(s) = interns.str(*link_name) {
                                dead_fallbacks.push(s);
                            }
                        }
                        OpKind::Drop {
                            glue: DropGlue::Direct(target),
                            ..
                        } => {
                            if let Some(s) = interns.str(target.link_name) {
                                dead_fallbacks.push(s);
                            }
                        }
                        OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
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
                        | OpKind::VtableEq { .. } => {}
                    }
                }
                continue;
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Intrinsic {
                        name: iname,
                        args,
                        fallback,
                        ..
                    } => {
                        let iname_str = interns.str(*iname);
                        if iname_str == Some("const_eval_select") {
                            if let Some(s) =
                                resolve_const_eval_select_runtime_callee(func, args, interns)
                            {
                                direct_targets.push(s);
                            }
                        } else if let Some(d) = fallback {
                            if iname_str.is_some_and(
                                mires_object::jir::semantic::intrinsic_never_uses_fallback,
                            ) {
                                if let Some(s) = interns.str(d.link_name) {
                                    dead_fallbacks.push(s);
                                }
                            }
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } => {
                        if let Some(s) = interns.str(*link_name) {
                            direct_targets.push(s);
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Foreign { symbol, .. },
                        ..
                    } => {
                        if let Some(s) = interns.str(*symbol) {
                            if self
                                .table
                                .get(s)
                                .is_some_and(|item| item.kind == ItemKind::Fn)
                            {
                                direct_targets.push(s);
                            }
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => {
                        if let Some(s) = interns.str(target.link_name) {
                            direct_targets.push(s);
                        }
                    }
                    OpKind::Const(tree) => {
                        let mut links = BTreeSet::new();
                        collect_const_tree_links(tree, interns, &mut links);
                        direct_targets.extend(links);
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        from,
                        ..
                    } => {
                        if let Some(desc) = interns.types.get(interns.types.peeled(*from)) {
                            match &desc.kind {
                                TypeKind::FnDef {
                                    instance: Some(r), ..
                                }
                                | TypeKind::Closure {
                                    fn_pointer_shim: Some(r),
                                    ..
                                } => {
                                    if let Some(s) = interns.str(r.link_name) {
                                        direct_targets.push(s);
                                    }
                                }
                                TypeKind::Bool
                                | TypeKind::Char
                                | TypeKind::Integer { .. }
                                | TypeKind::Float(_)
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
                                | TypeKind::FnDef { instance: None, .. }
                                | TypeKind::FnPtr { .. }
                                | TypeKind::Dynamic { .. }
                                | TypeKind::Closure {
                                    fn_pointer_shim: None,
                                    ..
                                }
                                | TypeKind::Coroutine(_)
                                | TypeKind::CoroutineClosure { .. }
                                | TypeKind::Foreign(_) => {}
                            }
                        }
                    }
                    OpKind::VtableEq { vtable, .. } => {
                        if let Some(s) = interns.str(*vtable) {
                            direct_targets.push(s);
                        }
                    }
                    OpKind::Call { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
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
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_) => {}
                }
                if let Some(res) = op.result {
                    if let Some(ty) = func.values.get(res).map(|v| interns.types.peeled(v.ty)) {
                        if let Some(TypeKind::FnDef {
                            instance: Some(r), ..
                        }) = interns.types.get(ty).map(|d| &d.kind)
                        {
                            if let Some(s) = interns.str(r.link_name) {
                                direct_targets.push(s);
                            }
                        }
                    }
                }
            }
        }
        if !dead_fallbacks.is_empty() {
            let mut live_in_func: BTreeSet<&'b str> = direct_targets.iter().copied().collect();
            for (bi, block) in func.blocks.iter().enumerate() {
                if live_blocks.as_ref().is_some_and(|lb| !lb[bi]) {
                    continue;
                }
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Intrinsic {
                            name: iname,
                            fallback: Some(d),
                            ..
                        } if !interns.str(*iname).is_some_and(
                            mires_object::jir::semantic::intrinsic_never_uses_fallback,
                        ) =>
                        {
                            if let Some(s) = interns.str(d.link_name) {
                                live_in_func.insert(s);
                            }
                        }
                        OpKind::Const(tree) => {
                            collect_const_tree_links(tree, interns, &mut live_in_func);
                        }
                        OpKind::VtableEq { vtable, .. } => {
                            if let Some(s) = interns.str(*vtable) {
                                live_in_func.insert(s);
                            }
                        }
                        OpKind::Intrinsic { .. }
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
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
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_) => {}
                    }
                    if let Some(res) = op.result {
                        if let Some(ty) = func.values.get(res).map(|v| interns.types.peeled(v.ty)) {
                            if let Some(TypeKind::FnDef {
                                instance: Some(r), ..
                            }) = interns.types.get(ty).map(|d| &d.kind)
                            {
                                if let Some(s) = interns.str(r.link_name) {
                                    live_in_func.insert(s);
                                }
                            }
                        }
                    }
                }
            }
            dead_fallbacks.retain(|s| !live_in_func.contains(s));
        }
        (dead_fallbacks, direct_targets)
    }

    /// Computes the reachable item set from program roots without descending into active `rcfree`
    /// or `cell_form` candidate bodies (while still enqueuing any required `RefCell<T>` element
    /// drop glues and walking identifiers of already-committed `outcome.bodies`).
    pub(super) fn reachable_excluding_active(&self) -> BTreeSet<JsName> {
        let table = self.table;
        let funcs = self.funcs;
        let live = self.live;
        let cx = self.cx;
        let discovery = self.view.discovery;
        let active_rc = self.view.active_rc;
        let active_cell = self.view.active_cell;
        let mut seen: BTreeSet<JsName> = BTreeSet::new();
        let mut queue: VecDeque<JsName> = VecDeque::new();
        for seed in crate::analysis::reach::root_seeds(table, cx.opts.roots(), false) {
            if live.contains(&seed) && seen.insert(seed.clone()) {
                queue.push_back(seed);
            }
        }
        let heap = cx.heap;
        while let Some(name) = queue.pop_front() {
            if let Some(info) = discovery.supported_rc_items.get(&name) {
                if active_rc.contains(&info.rc_ty) {
                    if self.view.active_rc_counted.contains(&info.rc_ty) {
                        if matches!(
                            info.op,
                            RcOpKind::Drop | RcOpKind::DropGlue | RcOpKind::MakeMut
                        ) && !self.rc_counted_drop_is_noop.contains(&info.rc_ty)
                        {
                            if let Some(glue) = discovery
                                .rc_candidates
                                .get(&info.rc_ty)
                                .and_then(|c| c.elem_drop_glue.as_ref())
                            {
                                if live.contains(glue) && seen.insert(glue.clone()) {
                                    queue.push_back(glue.clone());
                                }
                            }
                        }
                        if info.op == RcOpKind::MakeMut {
                            if let Some(RcMakeMutClone::Call(clone_fn)) = &info.make_mut_clone {
                                if live.contains(clone_fn) && seen.insert(clone_fn.clone()) {
                                    queue.push_back(clone_fn.clone());
                                }
                            }
                        }
                    }
                    continue;
                }
            }
            if let Some(info) = discovery.supported_cell_items.get(&name) {
                if active_cell.contains(&info.cell_ty) {
                    if info.op == CellOpKind::DropGlue
                        && !self.cell_drop_is_noop.contains(&info.cell_ty)
                    {
                        if let Some(glue) = discovery
                            .cell_candidates
                            .get(&info.cell_ty)
                            .and_then(|c| c.elem_drop_glue.as_ref())
                        {
                            if live.contains(glue) && seen.insert(glue.clone()) {
                                queue.push_back(glue.clone());
                            }
                        }
                    }
                    continue;
                }
            }
            if let Some(native) = self.existing_bodies.get(&name) {
                for ident in crate::analysis::reach::native_body_idents(native) {
                    if let Some(target) = live.get(ident.as_str()) {
                        if seen.insert(target.clone()) {
                            queue.push_back(target.clone());
                        }
                    }
                }
                continue;
            }
            if let Some(ssa_func) = self.existing_ssa_bodies.get(&name) {
                if let Some(interns) = table.get(&name).and_then(|item| item.jir.interns()) {
                    self.enqueue_ssa_direct_targets(
                        ssa_func.as_func(),
                        interns,
                        &mut seen,
                        &mut queue,
                    );
                }
                continue;
            }
            let Some(item) = table.get(&name) else {
                continue;
            };
            if crate::analysis::heap::is_dead_native_hook_item(heap, item) {
                self.enqueue_skipped_native_rc_drop_glues(item, &mut seen, &mut queue);
                continue;
            }
            if let Some(elem_ty) = crate::analysis::heap::native_vec_drop_glue_elem(heap, item) {
                if let Some(interns) = item.jir.interns() {
                    if let Some(glue) = cx
                        .drop_glue
                        .get(&elem_ty)
                        .or_else(|| cx.drop_glue.get(&interns.types.peeled(elem_ty)))
                        .and_then(|g| live.get(g.as_str()))
                    {
                        if seen.insert(glue.clone()) {
                            queue.push_back(glue.clone());
                        }
                    }
                }
                continue;
            }
            if let (Some(vtable), Some(interns)) = (
                item.jir.body().and_then(Body::as_vtable),
                item.jir.interns(),
            ) {
                let mut enqueue_link = |link: Option<&str>| {
                    if let Some(s) = link {
                        if let Some(target) = live.get(s) {
                            if seen.insert(target.clone()) {
                                queue.push_back(target.clone());
                            }
                        }
                    }
                };
                if let Some(dg) = &vtable.drop_in_place {
                    enqueue_link(interns.str(dg.link_name));
                }
                for m in &vtable.methods {
                    let link = match m {
                        VtableMethod::Method(r) => interns.str(r.link_name),
                        VtableMethod::TraitVPtr(s) => interns.str(*s),
                        VtableMethod::Vacant => None,
                    };
                    enqueue_link(link);
                }
            }
            if let (Some(st), Some(interns)) = (
                item.jir.body().and_then(Body::as_static),
                item.jir.interns(),
            ) {
                let mut static_links = BTreeSet::new();
                collect_const_tree_links(&st.init, interns, &mut static_links);
                for target_str in static_links {
                    self.enqueue_live_non_dead_hook(target_str, &mut seen, &mut queue);
                }
            }

            let (dead_fallbacks, direct_targets) =
                if let (Some(Ok(func)), Some(interns)) = (funcs.get(&name), item.jir.interns()) {
                    self.collect_func_reach_edges(func.borrow(), interns)
                } else {
                    (Vec::new(), Vec::new())
                };

            for referenced in &item.refs {
                if !dead_fallbacks.is_empty() && dead_fallbacks.contains(&referenced.as_str()) {
                    continue;
                }
                self.enqueue_live_non_dead_hook(referenced.as_str(), &mut seen, &mut queue);
            }
            for target_str in direct_targets {
                self.enqueue_live_non_dead_hook(target_str, &mut seen, &mut queue);
            }
        }
        seen
    }

    /// Returns `true` when any reachable item can install a custom Rust panic hook
    /// (`StandardOperation::PanicHookInstall`).
    pub(super) fn program_has_custom_panic_hook(&self, reachable: &BTreeSet<JsName>) -> bool {
        reachable.iter().any(|name| {
            self.table.get(name).is_some_and(|item| {
                item.jir.semantic()
                    == Some(BodySemantic::Standard(StandardOperation::PanicHookInstall))
            })
        })
    }

    /// Returns `true` when any `BodySemantic::PanicImpl` item in `table` can unwind via catchable
    /// `__rt.js_panic_error` (rather than aborting via `__rt.js_abort`). Prunes unconditionally
    /// dead constant-`Switch` blocks and, when `!has_custom_panic_hook`, dead custom-hook blocks
    /// via [`live_blocks_with_const_switches`].
    pub(super) fn program_has_unwinding_panic(&self, has_custom_panic_hook: bool) -> bool {
        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut work: Vec<&str> = self
            .table
            .iter()
            .filter_map(|(name, item)| {
                (item.kind == ItemKind::Fn && item.jir.semantic() == Some(BodySemantic::PanicImpl))
                    .then_some(name.as_str())
            })
            .collect();
        while let Some(cur) = work.pop() {
            if !visited.insert(cur) {
                continue;
            }
            if cur == ShimHelper::JsPanicError.js_name() {
                return true;
            }
            let Some(item) = self.table.get(cur) else {
                continue;
            };
            if let (Some(Ok(func)), Some(interns)) = (self.funcs.get(cur), item.jir.interns()) {
                let func: &Func = func.borrow();
                let live_blocks = live_blocks_with_const_switches(
                    func,
                    self.table,
                    interns,
                    func_returns_never(func, &interns.types),
                    !has_custom_panic_hook,
                );
                for (bi, block) in func.blocks.iter().enumerate() {
                    if !live_blocks[bi] {
                        continue;
                    }
                    for op in block.all_ops() {
                        let OpKind::Call { callee, .. } = &op.kind else {
                            continue;
                        };
                        match callee {
                            RCallee::Runtime { member, .. } => {
                                if interns.str(*member) == Some(ShimHelper::JsPanicError.js_name())
                                {
                                    return true;
                                }
                            }
                            RCallee::Foreign { symbol, .. } => {
                                if let Some(sym) = interns.str(*symbol) {
                                    if sym == ShimHelper::JsPanicError.js_name() {
                                        return true;
                                    }
                                    if self.table.contains_key(sym) {
                                        work.push(sym);
                                    }
                                }
                            }
                            RCallee::Direct { link_name, .. } => {
                                if let Some(sym) = interns.str(*link_name) {
                                    work.push(sym);
                                }
                            }
                            RCallee::Virtual { .. } | RCallee::Indirect { .. } | RCallee::Nop => {}
                        }
                    }
                }
            } else {
                for r in &item.refs {
                    work.push(r.as_str());
                }
            }
        }
        false
    }
}

/// Per-iteration monotone memo over `(TypeTableKey, TypeId)` preventing repeated full ADT/enum
/// graph walks across ops and functions in large recursive AST crates.
#[derive(Default)]
pub(super) struct RcCellTypeMemo<'a> {
    mentioned: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    /// Keyed by `(TypeTableKey, allow_shared_guard_ref)` so an internal-signature visit that
    /// allows immutable `&Guard` never masks a strict boundary check (`collect_exported_sig_targets`
    /// or `audit_host`).
    sig_guards: HashMap<(TypeTableKey<'a>, bool), HashSet<TypeId>>,
}

impl<'a> RcCellTypeMemo<'a> {
    /// Walks every type reachable from `root_ty` (including references, pointers, ADTs, and ADT
    /// type args) and records any active `Rc`/`Arc`, cell, or guard `TypeId` encountered.
    /// Like [`Self::collect_mentioned_targets`], for exported/root JS ABI function signatures:
    /// stops at representation-opaque Rust-owned handles (`HostBox<T>` / `Opaque<T>`, whose inner
    /// `T` is never marshaled across JS and is audited at every Rust `HostBox::with_ref`/
    /// `with_mut`/`into_inner` call), while still failing closed on any cell guard inside them.
    pub(super) fn collect_exported_sig_targets(
        &mut self,
        types: &'a TypeTable,
        root_ty: TypeId,
        view: ActivePlanView<'_>,
        disq: &mut AuditDisqualifications,
    ) {
        self.collect_sig_guards(types, root_ty, view, false, &mut disq.cell);
        let mut seen: BTreeSet<TypeId> = BTreeSet::new();
        let mut stack: Vec<TypeId> = vec![root_ty];
        while let Some(ty) = stack.pop() {
            if !seen.insert(ty) {
                continue;
            }
            let Some(desc) = types.get(ty) else {
                self.collect_mentioned_targets(types, ty, view, disq);
                continue;
            };
            if matches!(
                desc.boundary_kind(),
                BoundaryKind::HostBox | BoundaryKind::Opaque
            ) {
                continue;
            }
            let peeled = types.peeled(ty);
            if view.active_rc.contains(&ty)
                || view.active_rc.contains(&peeled)
                || view.active_cell.contains(&peeled)
            {
                self.collect_mentioned_targets(types, ty, view, disq);
                continue;
            }
            if let Some(inner) = desc.js.transparent {
                stack.push(inner.ty);
            }
            match &desc.kind {
                TypeKind::Reference { pointee, .. }
                | TypeKind::RawPointer { pointee, .. }
                | TypeKind::Array {
                    element: pointee, ..
                }
                | TypeKind::Slice(pointee)
                | TypeKind::Pattern(pointee) => stack.push(*pointee),
                TypeKind::Tuple(fields) => stack.extend(fields.iter().copied()),
                TypeKind::Adt { args, kind, .. } => {
                    stack.extend(args.iter().copied());
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            stack.extend(fields.iter().map(|f| f.ty));
                        }
                        AdtKind::Enum { variants, .. } => {
                            for v in variants {
                                stack.extend(v.fields.iter().map(|f| f.ty));
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                }
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    stack.extend(upvars.iter().copied());
                }
                TypeKind::Coroutine(coro) => {
                    stack.extend(coro.upvars.iter().copied());
                    stack.extend(coro.saved_locals.iter().map(|l| l.ty));
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Opaque
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Foreign(_) => {}
            }
        }
    }

    pub(super) fn collect_mentioned_targets(
        &mut self,
        types: &'a TypeTable,
        root_ty: TypeId,
        view: ActivePlanView<'_>,
        disq: &mut AuditDisqualifications,
    ) {
        let discovery = view.discovery;
        let active_rc = view.active_rc;
        let active_cell = view.active_cell;
        let disq_rc = &mut disq.rc;
        let disq_cell = &mut disq.cell;
        let visited = self.mentioned.entry(TypeTableKey::of(types)).or_default();
        if !visited.insert(root_ty) {
            return;
        }
        let mut stack: Vec<TypeId> = vec![root_ty];
        while let Some(ty) = stack.pop() {
            let peeled = types.peeled(ty);
            if active_rc.contains(&ty) {
                disq_rc.insert(ty);
            }
            if active_rc.contains(&peeled) {
                disq_rc.insert(peeled);
            }
            if active_cell.contains(&peeled) {
                disq_cell.insert(peeled);
            }
            // Check UNPEELED `ty` for guards/results/options/errors so `&RwLock<T>` (the peeled
            // type of `RwLockReadGuard`) is never confused with a guard.
            for map in [
                &discovery.guard_to_cell,
                &discovery.guard_result_to_cell,
                &discovery.guard_err_to_cell,
            ] {
                if let Some(&owner) = map.get(&ty) {
                    if active_cell.contains(&owner) {
                        disq_cell.insert(owner);
                    }
                }
            }
            if let Some(&(owner, _)) = discovery.guard_option_to_cell.get(&ty) {
                if active_cell.contains(&owner) {
                    disq_cell.insert(owner);
                }
            }
            if let Some(&(owner, _)) = discovery.guard_ref_option_to_cell.get(&ty) {
                if active_cell.contains(&owner) {
                    disq_cell.insert(owner);
                }
            }
            if let Some(&owner) = discovery.guard_both_result_to_cell.get(&ty) {
                if active_cell.contains(&owner) {
                    disq_cell.insert(owner);
                }
            }
            if let Some(&owners) = discovery.guard_mixed_result_to_cell.get(&ty) {
                for owner in owners.into_iter().flatten() {
                    if active_cell.contains(&owner) {
                        disq_cell.insert(owner);
                    }
                }
            }
            let Some(desc) = types.get(ty) else {
                continue;
            };
            if let Some(inner) = desc.js.transparent {
                if visited.insert(inner.ty) {
                    stack.push(inner.ty);
                }
            }
            match &desc.kind {
                TypeKind::Reference { pointee, .. }
                | TypeKind::RawPointer { pointee, .. }
                | TypeKind::Array {
                    element: pointee, ..
                }
                | TypeKind::Slice(pointee)
                | TypeKind::Pattern(pointee) => {
                    if visited.insert(*pointee) {
                        stack.push(*pointee);
                    }
                }
                TypeKind::Tuple(fields) => {
                    for &f in fields {
                        if visited.insert(f) {
                            stack.push(f);
                        }
                    }
                }
                TypeKind::Adt { args, kind, .. } => {
                    for &a in args {
                        if visited.insert(a) {
                            stack.push(a);
                        }
                    }
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            for f in fields {
                                if visited.insert(f.ty) {
                                    stack.push(f.ty);
                                }
                            }
                        }
                        AdtKind::Enum { variants, .. } => {
                            for v in variants {
                                for f in &v.fields {
                                    if visited.insert(f.ty) {
                                        stack.push(f.ty);
                                    }
                                }
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                }
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    for &u in upvars {
                        if visited.insert(u) {
                            stack.push(u);
                        }
                    }
                }
                TypeKind::Coroutine(desc) => {
                    for &u in &desc.upvars {
                        if visited.insert(u) {
                            stack.push(u);
                        }
                    }
                    for saved in &desc.saved_locals {
                        if visited.insert(saved.ty) {
                            stack.push(saved.ty);
                        }
                    }
                }
                // Leaf types carry no nested child `TypeId`s.
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Opaque
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Foreign(_) => {}
            }
        }
    }

    /// Container-cast-aware target disqualification for `Cast(Transmute | PtrToPtr | ...)`.
    ///
    /// Stops walking transitively through heap indirections (`Rc`/`Arc`/`Box`/`Vec`) when the
    /// cast itself does NOT directly transmute the heap handle and either:
    /// - the identical heap indirection `TypeId` appears on both `from` and `to` (e.g.
    ///   `*mut LeafNode<K, Rc<T>> -> *mut InternalNode<K, Rc<T>>`), or
    /// - `from` is an erased raw byte/ZST pointer (`*mut u8` / `*const ()`) casting into a
    ///   container holding a heap indirection (e.g. `hashbrown::RawTable`).
    ///
    /// Directly touched `Rc`/`RefCell`/guard types and non-pointer-indirected inline fields are
    /// always checked and disqualified. Uses a local `seen` set so `self.mentioned` continues to
    /// cache full transitive walks for all other callers.
    pub(super) fn collect_cast_mentioned_targets(
        &mut self,
        types: &'a TypeTable,
        from: TypeId,
        to: TypeId,
        view: ActivePlanView<'_>,
        disq: &mut AuditDisqualifications,
    ) {
        let from_is_direct_heap = is_heap_indirection_ty(types, from)
            || is_heap_indirection_ty(types, types.peeled(from));
        let to_is_direct_heap =
            is_heap_indirection_ty(types, to) || is_heap_indirection_ty(types, types.peeled(to));
        if from_is_direct_heap || to_is_direct_heap {
            self.collect_mentioned_targets(types, from, view, disq);
            self.collect_mentioned_targets(types, to, view, disq);
            return;
        }
        let from_heaps = collect_shallow_heap_indirections(types, from);
        let to_heaps = collect_shallow_heap_indirections(types, to);
        let from_is_raw_byte_or_zst_ptr = ptr_or_niche_option_elem(types, from)
            .is_some_and(|(e, raw)| raw && (types.byte_element(e) || types.is_zst(e)));

        // Fail closed on `from` if a heap indirection is erased to `*mut u8`/`*mut Other`
        // (catches both 1-step `A { b: Box<RefCell<u32>> } -> B { b: Box<u32> }` and 2-step
        // `*mut A -> *mut u8 -> *mut B` punning).
        self.walk_cast_side(types, from, &to_heaps, false, view, disq);
        self.walk_cast_side(
            types,
            to,
            &from_heaps,
            from_is_raw_byte_or_zst_ptr,
            view,
            disq,
        );
    }

    fn walk_cast_side(
        &mut self,
        types: &'a TypeTable,
        root_ty: TypeId,
        peer_heaps: &BTreeSet<TypeId>,
        peer_is_erased_byte_or_zst: bool,
        view: ActivePlanView<'_>,
        disq: &mut AuditDisqualifications,
    ) {
        let discovery = view.discovery;
        let active_rc = view.active_rc;
        let active_cell = view.active_cell;
        let mut seen: BTreeSet<TypeId> = BTreeSet::new();
        if !seen.insert(root_ty) {
            return;
        }
        let mut stack: Vec<TypeId> = vec![root_ty];
        while let Some(ty) = stack.pop() {
            let peeled = types.peeled(ty);
            if active_rc.contains(&ty) {
                disq.rc.insert(ty);
            }
            if active_rc.contains(&peeled) {
                disq.rc.insert(peeled);
            }
            if active_cell.contains(&peeled) {
                disq.cell.insert(peeled);
            }
            for map in [
                &discovery.guard_to_cell,
                &discovery.guard_result_to_cell,
                &discovery.guard_err_to_cell,
            ] {
                if let Some(&owner) = map.get(&ty) {
                    if active_cell.contains(&owner) {
                        disq.cell.insert(owner);
                    }
                }
            }
            if let Some(&(owner, _)) = discovery.guard_option_to_cell.get(&ty) {
                if active_cell.contains(&owner) {
                    disq.cell.insert(owner);
                }
            }
            if let Some(&(owner, _)) = discovery.guard_ref_option_to_cell.get(&ty) {
                if active_cell.contains(&owner) {
                    disq.cell.insert(owner);
                }
            }
            if let Some(&owner) = discovery.guard_both_result_to_cell.get(&ty) {
                if active_cell.contains(&owner) {
                    disq.cell.insert(owner);
                }
            }
            if let Some(&owners) = discovery.guard_mixed_result_to_cell.get(&ty) {
                for owner in owners.into_iter().flatten() {
                    if active_cell.contains(&owner) {
                        disq.cell.insert(owner);
                    }
                }
            }
            let Some(desc) = types.get(ty) else {
                continue;
            };
            if is_heap_indirection_ty(types, ty) {
                if peer_heaps.contains(&ty) || peer_is_erased_byte_or_zst {
                    // Heap payload `args[0]` lives behind the heap indirection and is untouched;
                    // still inspect any non-global allocator type parameter `args[1..]`.
                    if desc.allocator() != AllocatorIdentity::Global {
                        if let TypeKind::Adt { args, .. } = &desc.kind {
                            for &a in args.iter().skip(1) {
                                if seen.insert(a) {
                                    stack.push(a);
                                }
                            }
                        }
                    }
                    continue;
                }
                self.collect_mentioned_targets(types, ty, view, disq);
                continue;
            }
            if let Some(inner) = desc.js.transparent {
                if seen.insert(inner.ty) {
                    stack.push(inner.ty);
                }
            }
            match &desc.kind {
                TypeKind::Reference { pointee, .. }
                | TypeKind::RawPointer { pointee, .. }
                | TypeKind::Array {
                    element: pointee, ..
                }
                | TypeKind::Slice(pointee)
                | TypeKind::Pattern(pointee) => {
                    if seen.insert(*pointee) {
                        stack.push(*pointee);
                    }
                }
                TypeKind::Tuple(fields) => {
                    for &f in fields {
                        if seen.insert(f) {
                            stack.push(f);
                        }
                    }
                }
                TypeKind::Adt { args, kind, .. } => {
                    for &a in args {
                        if seen.insert(a) {
                            stack.push(a);
                        }
                    }
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            for f in fields {
                                if seen.insert(f.ty) {
                                    stack.push(f.ty);
                                }
                            }
                        }
                        AdtKind::Enum { variants, .. } => {
                            for v in variants {
                                for f in &v.fields {
                                    if seen.insert(f.ty) {
                                        stack.push(f.ty);
                                    }
                                }
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                }
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    for &u in upvars {
                        if seen.insert(u) {
                            stack.push(u);
                        }
                    }
                }
                TypeKind::Coroutine(cd) => {
                    for &u in &cd.upvars {
                        if seen.insert(u) {
                            stack.push(u);
                        }
                    }
                    for saved in &cd.saved_locals {
                        if seen.insert(saved.ty) {
                            stack.push(saved.ty);
                        }
                    }
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Opaque
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Foreign(_) => {}
            }
        }
    }

    pub(super) fn collect_sig_guards(
        &mut self,
        types: &'a TypeTable,
        root_ty: TypeId,
        view: ActivePlanView<'_>,
        allow_top_guard_err_ref: bool,
        disq_cell: &mut BTreeSet<TypeId>,
    ) {
        self.collect_sig_guards_inner(
            types,
            root_ty,
            view,
            allow_top_guard_err_ref,
            false,
            disq_cell,
        );
    }

    /// Signature guard check for internal Rust SSA functions: allows shared references
    /// `&Ref<'_, T>` / `&RefMut<'_, T>` / `&MutexGuard<'_, T>` / `&RwLock*Guard<'_, T>`
    /// (`mutable: false`, including inside closures/iterators such as `Map<Iter, Closure>`),
    /// because an immutable reference to a guard cannot move, replace, or drop the guard.
    /// Still fails closed on owned guards, `&mut Guard`, raw pointers `*const/*mut Guard`,
    /// `Option<&Guard>`, `LockResult`/`PoisonError`, and coroutines.
    pub(super) fn collect_internal_sig_guards(
        &mut self,
        types: &'a TypeTable,
        root_ty: TypeId,
        view: ActivePlanView<'_>,
        allow_top_guard_err_ref: bool,
        disq_cell: &mut BTreeSet<TypeId>,
    ) {
        self.collect_sig_guards_inner(
            types,
            root_ty,
            view,
            allow_top_guard_err_ref,
            true,
            disq_cell,
        );
    }

    fn collect_sig_guards_inner(
        &mut self,
        types: &'a TypeTable,
        root_ty: TypeId,
        view: ActivePlanView<'_>,
        allow_top_guard_err_ref: bool,
        allow_shared_guard_ref: bool,
        disq_cell: &mut BTreeSet<TypeId>,
    ) {
        let discovery = view.discovery;
        let active_cell = view.active_cell;
        if active_cell.is_empty() || discovery.guard_to_cell.is_empty() {
            return;
        }
        // Allow `PoisonError<G>` / `TryLockError<G>` (and `&` references to them) as top-level
        // function parameters (e.g. `core::result::unwrap_failed` and `<PoisonError<G> as
        // Debug>::fmt` in the dead `Err` arm of `Result::unwrap`); under `cell_form` no `Err`
        // value is ever constructed at runtime, and the callee body is still audited to ensure it
        // never extracts or returns a live guard.
        if allow_top_guard_err_ref {
            if discovery.guard_err_to_cell.contains_key(&root_ty) {
                return;
            }
            if let Some(TypeKind::Reference { pointee, .. }) = types.get(root_ty).map(|d| &d.kind) {
                if discovery.guard_err_to_cell.contains_key(pointee) {
                    return;
                }
            }
        }
        let mut strict_roots: Vec<TypeId> = Vec::new();
        {
            let visited = self
                .sig_guards
                .entry((TypeTableKey::of(types), allow_shared_guard_ref))
                .or_default();
            if !visited.insert(root_ty) {
                return;
            }
            let mut stack = vec![root_ty];
            while let Some(ty) = stack.pop() {
                for map in [
                    &discovery.guard_to_cell,
                    &discovery.guard_result_to_cell,
                    &discovery.guard_err_to_cell,
                ] {
                    if let Some(&owner) = map.get(&ty) {
                        if active_cell.contains(&owner) {
                            disq_cell.insert(owner);
                        }
                    }
                }
                if let Some(&(owner, _)) = discovery.guard_option_to_cell.get(&ty) {
                    if active_cell.contains(&owner) {
                        disq_cell.insert(owner);
                    }
                }
                if let Some(&(owner, _)) = discovery.guard_ref_option_to_cell.get(&ty) {
                    if active_cell.contains(&owner) {
                        disq_cell.insert(owner);
                    }
                }
                if let Some(&owner) = discovery.guard_both_result_to_cell.get(&ty) {
                    if active_cell.contains(&owner) {
                        disq_cell.insert(owner);
                    }
                }
                if let Some(&owners) = discovery.guard_mixed_result_to_cell.get(&ty) {
                    for owner in owners.into_iter().flatten() {
                        if active_cell.contains(&owner) {
                            disq_cell.insert(owner);
                        }
                    }
                }
                let Some(desc) = types.get(ty) else {
                    continue;
                };
                if let Some(inner) = desc.js.transparent {
                    if visited.insert(inner.ty) {
                        stack.push(inner.ty);
                    }
                }
                match &desc.kind {
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    } if allow_shared_guard_ref
                        && discovery.guard_to_cell.contains_key(pointee) =>
                    {
                        // Immutable `&Ref<'_, T>` / `&RefMut<'_, T>` cannot move, replace, or drop
                        // the guard. Still inspect the guard's generic arguments (e.g. `T`) in case
                        // it wraps another guard type.
                        if let Some(TypeKind::Adt { args, .. }) =
                            types.get(*pointee).map(|d| &d.kind)
                        {
                            for &a in args {
                                if visited.insert(a) {
                                    stack.push(a);
                                }
                            }
                        }
                    }
                    TypeKind::Reference { pointee, .. }
                    | TypeKind::RawPointer { pointee, .. }
                    | TypeKind::Array {
                        element: pointee, ..
                    }
                    | TypeKind::Slice(pointee)
                    | TypeKind::Pattern(pointee) => {
                        if visited.insert(*pointee) {
                            stack.push(*pointee);
                        }
                    }
                    TypeKind::Tuple(elems) => {
                        for &e in elems {
                            if visited.insert(e) {
                                stack.push(e);
                            }
                        }
                    }
                    TypeKind::Adt { args, kind, .. } => {
                        for &a in args {
                            if visited.insert(a) {
                                stack.push(a);
                            }
                        }
                        match kind {
                            AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                                for f in fields {
                                    if visited.insert(f.ty) {
                                        stack.push(f.ty);
                                    }
                                }
                            }
                            AdtKind::Enum { variants, .. } => {
                                for v in variants {
                                    for f in &v.fields {
                                        if visited.insert(f.ty) {
                                            stack.push(f.ty);
                                        }
                                    }
                                }
                            }
                            AdtKind::Opaque => {}
                        }
                    }
                    TypeKind::Closure { upvars, .. } => {
                        for &u in upvars {
                            if visited.insert(u) {
                                stack.push(u);
                            }
                        }
                    }
                    // Coroutines can suspend across executor ticks; fail closed on any guard or
                    // guard reference captured or saved inside a coroutine.
                    TypeKind::CoroutineClosure { upvars, .. } => {
                        if allow_shared_guard_ref {
                            strict_roots.extend(upvars.iter().copied());
                        } else {
                            for &u in upvars {
                                if visited.insert(u) {
                                    stack.push(u);
                                }
                            }
                        }
                    }
                    TypeKind::Coroutine(desc) => {
                        if allow_shared_guard_ref {
                            strict_roots.extend(desc.upvars.iter().copied());
                            strict_roots.extend(desc.saved_locals.iter().map(|s| s.ty));
                        } else {
                            for &u in &desc.upvars {
                                if visited.insert(u) {
                                    stack.push(u);
                                }
                            }
                            for saved in &desc.saved_locals {
                                if visited.insert(saved.ty) {
                                    stack.push(saved.ty);
                                }
                            }
                        }
                    }
                    // Leaf types carry no nested guard `TypeId`s.
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Str
                    | TypeKind::Never
                    | TypeKind::Opaque
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Foreign(_) => {}
                }
            }
        }
        for st in strict_roots {
            self.collect_sig_guards_inner(types, st, view, false, false, disq_cell);
        }
    }
}

fn disq_guard_maps_for_ty(
    discovery: &Discovery,
    active_cell: &BTreeSet<TypeId>,
    ty: TypeId,
    disq_cell: &mut BTreeSet<TypeId>,
) -> bool {
    let mut hit = false;
    for map in [
        &discovery.guard_to_cell,
        &discovery.guard_result_to_cell,
        &discovery.guard_err_to_cell,
        &discovery.guard_both_result_to_cell,
    ] {
        if let Some(&owner) = map.get(&ty) {
            if active_cell.contains(&owner) {
                disq_cell.insert(owner);
                hit = true;
            }
        }
    }
    if let Some(&(owner, _)) = discovery.guard_option_to_cell.get(&ty) {
        if active_cell.contains(&owner) {
            disq_cell.insert(owner);
            hit = true;
        }
    }
    if let Some(&(owner, _)) = discovery.guard_ref_option_to_cell.get(&ty) {
        if active_cell.contains(&owner) {
            disq_cell.insert(owner);
            hit = true;
        }
    }
    if let Some(&owners) = discovery.guard_mixed_result_to_cell.get(&ty) {
        for owner in owners.into_iter().flatten() {
            if active_cell.contains(&owner) {
                disq_cell.insert(owner);
                hit = true;
            }
        }
    }
    hit
}

fn is_any_guard_ty(discovery: &Discovery, ty: TypeId) -> bool {
    discovery.guard_to_cell.contains_key(&ty)
        || discovery.guard_result_to_cell.contains_key(&ty)
        || discovery.guard_option_to_cell.contains_key(&ty)
        || discovery.guard_ref_option_to_cell.contains_key(&ty)
        || discovery.guard_both_result_to_cell.contains_key(&ty)
        || discovery.guard_mixed_result_to_cell.contains_key(&ty)
        || discovery.guard_err_to_cell.contains_key(&ty)
}

fn const_tree_is_zero_int(mut node: &ConstTree) -> bool {
    for _ in 0..8 {
        match node {
            ConstTree::Scalar { bits: 0, .. } => return true,
            ConstTree::Aggregate(fields) if fields.len() == 1 => node = &fields[0],
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Aggregate(_)
            | ConstTree::Variant { .. }
            | ConstTree::Reference(_)
            | ConstTree::Slice(_)
            | ConstTree::Global { .. }
            | ConstTree::Address(_)
            | ConstTree::Dyn { .. }
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::ConstSlot { .. } => return false,
        }
    }
    false
}

fn const_tree_is_none_or_zero(mut node: &ConstTree) -> bool {
    for _ in 0..8 {
        match node {
            ConstTree::Unit | ConstTree::Scalar { bits: 0, .. } => return true,
            ConstTree::Variant { fields, .. } if fields.is_empty() => return true,
            ConstTree::Aggregate(fields) if fields.len() == 1 => node = &fields[0],
            ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Aggregate(_)
            | ConstTree::Variant { .. }
            | ConstTree::Reference(_)
            | ConstTree::Slice(_)
            | ConstTree::Global { .. }
            | ConstTree::Address(_)
            | ConstTree::Dyn { .. }
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::ConstSlot { .. } => return false,
        }
    }
    false
}

/// True when `ty != peeled` is a transparent wrapper struct (e.g. `__ConstLocalStorage<RefCell<T>>`
/// or `UnsafeCell<RefCell<T>>`) whose encoded `ConstTree::Aggregate` has `fields_len` matching its
/// own unpeeled struct fields rather than the peeled inner `RefCell<T>` fields.
fn is_transparent_wrapper_aggregate(
    types: &TypeTable,
    ty: TypeId,
    peeled: TypeId,
    fields_len: usize,
) -> bool {
    if ty == peeled {
        return false;
    }
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if desc.js.transparent.is_none() {
        return false;
    }
    matches!(
        &desc.kind,
        TypeKind::Adt {
            kind: AdtKind::Struct { fields: sfields, .. },
            ..
        } if sfields.len() == fields_len
    )
}

/// True when `ConstTree::Aggregate(fields)` inside a `Body::Static` constructs an unborrowed
/// non-ZST `RefCell<T>` whose JS constant lowering (`{ borrow: 0, value: <lowered T> }`) is
/// layout-compatible with `cell_form`'s `.value` property accesses.
///
/// Fails closed on `Mutex`/`RwLock` (different field name `"data"`), transparent / ZST `RefCell<()>`
/// (lowered as bare `0`), non-zero borrow flags, or unexpected field layouts.
fn is_safe_const_refcell_aggregate(
    types: &TypeTable,
    interns: &Interns,
    peeled: TypeId,
    fields: &[ConstTree],
    discovery: &Discovery,
) -> bool {
    let Some(cand) = discovery.cell_candidates.get(&peeled) else {
        return false;
    };
    if cand.kind != CellKind::RefCell || types.is_zst(cand.payload_ty) {
        return false;
    }
    let Some(desc) = types.get(peeled) else {
        return false;
    };
    if desc.js.transparent.is_some() {
        return false;
    }
    let TypeKind::Adt {
        kind: AdtKind::Struct {
            fields: sfields, ..
        },
        ..
    } = &desc.kind
    else {
        return false;
    };
    if sfields.len() != fields.len() {
        return false;
    }
    let expected_payload = types.peeled(cand.payload_ty);
    let mut saw_value = false;
    for (f_desc, f_node) in sfields.iter().zip(fields) {
        if types.is_zst(f_desc.ty) {
            let zst_ok = match f_node {
                ConstTree::Unit => true,
                ConstTree::Aggregate(xs) => xs.is_empty(),
                ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Variant { .. }
                | ConstTree::Reference(_)
                | ConstTree::Slice(_)
                | ConstTree::Global { .. }
                | ConstTree::Address(_)
                | ConstTree::Dyn { .. }
                | ConstTree::SliceAddress { .. }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. }
                | ConstTree::ConstSlot { .. } => false,
            };
            if !zst_ok {
                return false;
            }
            continue;
        }
        let FieldKey::Name(key_id) = f_desc.key else {
            return false;
        };
        match interns.str(key_id) {
            Some("value") => {
                if saw_value || types.peeled(f_desc.ty) != expected_payload {
                    return false;
                }
                saw_value = true;
            }
            Some("borrow") => {
                if !matches!(
                    types.get(types.peeled(f_desc.ty)).map(|d| &d.kind),
                    Some(TypeKind::Integer { .. })
                ) || !const_tree_is_zero_int(f_node)
                {
                    return false;
                }
            }
            Some("borrowed_at") => {
                if !const_tree_is_none_or_zero(f_node) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    saw_value
}

/// Type-directed audit of a materialized `ConstTree`: only disqualifies active `Rc`/cell/guard
/// types that are actually populated in `tree` (so uninitialized `MaybeUninit<RwLock<T>>` /
/// `OnceLock::new()` with `ConstTree::Unit`, `Option::<Rc<T>>::None` with empty variant fields,
/// or a `Body::Static` `thread_local!` `RefCell<T>` initialized with `borrow == 0` and an empty
/// container do not falsely disqualify the wrapped type).
#[expect(
    clippy::too_many_arguments,
    reason = "exhaustive type-directed ConstTree audit covering Rc, RefCell, guards, and Rc<str>::ptr_eq / Rc::as_ptr escapes"
)]
pub(super) fn audit_const_tree<'a>(
    tree: &ConstTree,
    root_ty: TypeId,
    interns: &'a Interns,
    reachable: &BTreeSet<JsName>,
    view: ActivePlanView<'_>,
    is_static_item: bool,
    type_memo: &mut RcCellTypeMemo<'a>,
    disq: &mut AuditDisqualifications,
) {
    let types = &interns.types;
    let discovery = view.discovery;
    let active_rc = view.active_rc;
    let active_cell = view.active_cell;
    let mut stack: Vec<(&ConstTree, TypeId)> = vec![(tree, root_ty)];
    while let Some((node, ty)) = stack.pop() {
        match node {
            ConstTree::Unit => {
                // ZST or uninitialized `MaybeUninit<T>` slot — no runtime object materialized.
                continue;
            }
            ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. } => {
                let peeled = types.peeled(ty);
                if active_rc.contains(&ty) {
                    disq.rc.insert(ty);
                }
                if active_rc.contains(&peeled) {
                    disq.rc.insert(peeled);
                }
                if active_cell.contains(&peeled) {
                    disq.cell.insert(peeled);
                }
                disq_guard_maps_for_ty(discovery, active_cell, ty, &mut disq.cell);
                continue;
            }
            ConstTree::Global { target, .. } => {
                // Function pointers (`LocalKey<RefCell<T>>` init fns, `FnDef` items) and
                // references to already-audited statics do not materialize a cell/Rc here;
                // the referenced function or static item is audited independently.
                // Fail closed if a function pointer captures an `Rc<str>::ptr_eq` or
                // `Rc::as_ptr` item.
                if let mires_object::jir::semantic::GlobalReference::Function(r) = target {
                    if let Some(s) = interns.str(r.link_name) {
                        if discovery.rc_str_ptr_eq_items.contains(s)
                            || discovery.rc_as_ptr_items.contains(s)
                        {
                            if let Some(info) = discovery.supported_rc_items.get(s) {
                                if active_rc.contains(&info.rc_ty) {
                                    disq.rc.insert(info.rc_ty);
                                }
                            }
                        }
                    }
                }
                let audited = match target {
                    mires_object::jir::semantic::GlobalReference::Function(r) => interns
                        .str(r.link_name)
                        .is_some_and(|s| reachable.contains(s)),
                    mires_object::jir::semantic::GlobalReference::Static(r) => interns
                        .str(r.link_name)
                        .is_some_and(|s| reachable.contains(s)),
                    mires_object::jir::semantic::GlobalReference::Type(_) => true,
                };
                if audited {
                    continue;
                }
            }
            ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
                if interns
                    .str(target.link_name)
                    .is_some_and(|s| reachable.contains(s))
                {
                    continue;
                }
            }
            ConstTree::Slice(elems) => {
                if elems.is_empty() {
                    continue;
                }
                let peeled = types.peeled(ty);
                if let Some(
                    TypeKind::Slice(elem_ty)
                    | TypeKind::Array {
                        element: elem_ty, ..
                    },
                ) = types.get(peeled).map(|d| &d.kind)
                {
                    for elem in elems {
                        stack.push((elem, *elem_ty));
                    }
                    continue;
                }
            }
            ConstTree::ConstSlot { elements, .. } => {
                if elements.is_empty() {
                    continue;
                }
                let peeled = peel_pattern_ty(types, ty);
                if let Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) = types.get(peeled).map(|d| &d.kind)
                {
                    let elem_ty = match types.get(types.peeled(*pointee)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                        _ => *pointee,
                    };
                    for elem in elements {
                        stack.push((elem, elem_ty));
                    }
                    continue;
                }
            }
            ConstTree::Variant { variant, fields } => {
                if fields.is_empty() {
                    continue;
                }
                let peeled = types.peeled(ty);
                if active_rc.contains(&ty) || active_rc.contains(&peeled) {
                    disq.rc.insert(ty);
                    disq.rc.insert(peeled);
                }
                if active_cell.contains(&peeled) {
                    disq.cell.insert(peeled);
                }
                disq_guard_maps_for_ty(discovery, active_cell, ty, &mut disq.cell);
                if let Some(TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                }) = types.get(peeled).map(|d| &d.kind)
                {
                    if let Some(v) = variants.get(*variant) {
                        if v.fields.len() == fields.len() {
                            for (f_node, f_desc) in fields.iter().zip(&v.fields) {
                                stack.push((f_node, f_desc.ty));
                            }
                            continue;
                        }
                    }
                }
            }
            ConstTree::Aggregate(fields) => {
                let peeled = types.peeled(ty);
                if active_rc.contains(&ty) || active_rc.contains(&peeled) {
                    disq.rc.insert(ty);
                    disq.rc.insert(peeled);
                }
                if active_cell.contains(&peeled) {
                    let safe_static_cell = is_static_item
                        && (is_transparent_wrapper_aggregate(types, ty, peeled, fields.len())
                            || is_safe_const_refcell_aggregate(
                                types, interns, peeled, fields, discovery,
                            ));
                    if !safe_static_cell {
                        disq.cell.insert(peeled);
                    }
                }
                disq_guard_maps_for_ty(discovery, active_cell, ty, &mut disq.cell);
                // Check unpeeled `ty` first so transparent single-field structs (e.g.
                // `LocalKey<RefCell<T>> { inner: fn() }` or `__ConstLocalStorage<RefCell<T>>`)
                // match their struct fields rather than their peeled inner type.
                let mut matched = false;
                for check_ty in [ty, peeled] {
                    let Some(desc) = types.get(check_ty) else {
                        continue;
                    };
                    match &desc.kind {
                        TypeKind::Adt {
                            kind:
                                AdtKind::Struct {
                                    fields: sfields, ..
                                },
                            ..
                        } if sfields.len() == fields.len() => {
                            for (f_node, f_desc) in fields.iter().zip(sfields) {
                                stack.push((f_node, f_desc.ty));
                            }
                            matched = true;
                            break;
                        }
                        TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        } if variants.len() == 1
                            && variants[VariantIdx(0)].fields.len() == fields.len() =>
                        {
                            for (f_node, f_desc) in
                                fields.iter().zip(&variants[VariantIdx(0)].fields)
                            {
                                stack.push((f_node, f_desc.ty));
                            }
                            matched = true;
                            break;
                        }
                        TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        } if fields.iter().all(|f| matches!(f, ConstTree::Unit)) => {
                            matched = true;
                            break;
                        }
                        TypeKind::Tuple(elems) if elems.len() == fields.len() => {
                            for (f_node, &e_ty) in fields.iter().zip(elems) {
                                stack.push((f_node, e_ty));
                            }
                            matched = true;
                            break;
                        }
                        TypeKind::Array { element, .. } => {
                            for f_node in fields {
                                stack.push((f_node, *element));
                            }
                            matched = true;
                            break;
                        }
                        TypeKind::Closure { upvars, .. }
                        | TypeKind::CoroutineClosure { upvars, .. }
                            if upvars.len() == fields.len() =>
                        {
                            for (f_node, &u_ty) in fields.iter().zip(upvars) {
                                stack.push((f_node, u_ty));
                            }
                            matched = true;
                            break;
                        }
                        // Unmatched / non-decomposable aggregate shapes leave `matched = false`
                        // and fall through to fail-closed `collect_mentioned_targets`.
                        TypeKind::Adt { .. }
                        | TypeKind::Tuple(_)
                        | TypeKind::Bool
                        | TypeKind::Char
                        | TypeKind::Integer { .. }
                        | TypeKind::Float(_)
                        | TypeKind::Str
                        | TypeKind::Never
                        | TypeKind::Reference { .. }
                        | TypeKind::RawPointer { .. }
                        | TypeKind::Slice(_)
                        | TypeKind::Pattern(_)
                        | TypeKind::Opaque
                        | TypeKind::FnDef { .. }
                        | TypeKind::FnPtr { .. }
                        | TypeKind::Dynamic { .. }
                        | TypeKind::Closure { .. }
                        | TypeKind::Coroutine(_)
                        | TypeKind::CoroutineClosure { .. }
                        | TypeKind::Foreign(_) => {}
                    }
                }
                if matched {
                    continue;
                }
            }
            ConstTree::Reference(inner) => {
                if let Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) = types.get(peel_pattern_ty(types, ty)).map(|d| &d.kind)
                {
                    stack.push((inner, *pointee));
                    continue;
                }
            }
            ConstTree::Dyn { .. } => {}
        }
        // Fallback for unrecognized/union/slot/dyn/global const trees: fail closed on `ty`.
        type_memo.collect_mentioned_targets(types, ty, view, disq);
    }
}

/// Peels transparent wrappers and `TypeKind::Pattern` (`pattern_type!(*const T is !null)`
/// inside `NonNull<T>` and `NonZero<usize>`) with a strict cycle bound.
pub(super) fn peel_pattern_ty(types: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..8 {
        let p = types.peeled(ty);
        if let Some(TypeKind::Pattern(base)) = types.get(p).map(|d| &d.kind) {
            if *base == p {
                return p;
            }
            ty = *base;
        } else {
            return p;
        }
    }
    types.peeled(ty)
}

fn unwrap_maybe_uninit(types: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..8 {
        ty = peel_pattern_ty(types, ty);
        match types.get(ty).map(|d| &d.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Union { fields, .. },
                ..
            }) => {
                let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
                let Some(first) = non_zst.next() else {
                    break;
                };
                if non_zst.next().is_some() {
                    break;
                }
                ty = first.ty;
            }
            _ => break,
        }
    }
    peel_pattern_ty(types, ty)
}

fn unwrap_maybe_uninit_preserving_rc(
    types: &TypeTable,
    mut ty: TypeId,
    active_rc: &BTreeSet<TypeId>,
) -> TypeId {
    for _ in 0..8 {
        if active_rc.contains(&ty) {
            return ty;
        }
        let Some(desc) = types.get(ty) else {
            return ty;
        };
        if let Some(tf) = desc.js.transparent {
            if tf.ty != ty {
                ty = tf.ty;
                continue;
            }
        }
        match &desc.kind {
            TypeKind::Pattern(base) if *base != ty => {
                ty = *base;
            }
            TypeKind::Adt {
                kind: AdtKind::Union { fields, .. },
                ..
            } => {
                let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
                let Some(first) = non_zst.next() else {
                    break;
                };
                if non_zst.next().is_some() || first.ty == ty {
                    break;
                }
                ty = first.ty;
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt {
                kind: AdtKind::Struct { .. } | AdtKind::Enum { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => break,
        }
    }
    ty
}

/// True when `a` and `b` are structurally identical by-value types up to `MaybeUninit<T>` /
/// `ManuallyDrop<T>` wrappers and lossless 1-element array wrapping (`T <-> [MaybeUninit<T>; 1]`,
/// `[T; N] <-> [MaybeUninit<T>; N]`, `MaybeUninit<[T; N]> <-> [MaybeUninit<T>; N]`).
///
/// Stops peeling at any `active_rc` handle so `Rc<T> <-> *const RcInner<T>` / `NonNull<...>` still
/// fails closed while `Rc<T> <-> [MaybeUninit<Rc<T>>; 1]` (as in `core::array::IntoIter`) succeeds
/// (`lower/js/unsize.rs::try_transmute` lowers it directly to `[v]` / `v[0]`).
/// Fails closed if either side is an active cell guard or lengths/types differ.
fn same_value_up_to_maybe_uninit(
    types: &TypeTable,
    a: TypeId,
    b: TypeId,
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
    discovery: &Discovery,
    depth: u8,
) -> bool {
    if depth > 8 {
        return false;
    }
    if classify_guard_ty(types, a, active_cell, discovery) != GuardValClass::None
        || classify_guard_ty(types, b, active_cell, discovery) != GuardValClass::None
    {
        return false;
    }
    let ua = unwrap_maybe_uninit_preserving_rc(types, a, active_rc);
    let ub = unwrap_maybe_uninit_preserving_rc(types, b, active_rc);
    if ua == ub {
        return true;
    }
    if !active_rc.contains(&ua) && !active_rc.contains(&ub) && types.is_zst(ua) && types.is_zst(ub)
    {
        return true;
    }
    match (
        types.get(ua).map(|d| &d.kind),
        types.get(ub).map(|d| &d.kind),
    ) {
        (
            Some(TypeKind::Array {
                element: ea,
                length: la,
            }),
            Some(TypeKind::Array {
                element: eb,
                length: lb,
            }),
        ) if la == lb => same_value_up_to_maybe_uninit(
            types,
            *ea,
            *eb,
            active_rc,
            active_cell,
            discovery,
            depth + 1,
        ),
        (
            Some(TypeKind::Array {
                element: ea,
                length: 1,
            }),
            _,
        ) => same_value_up_to_maybe_uninit(
            types,
            *ea,
            ub,
            active_rc,
            active_cell,
            discovery,
            depth + 1,
        ),
        (
            _,
            Some(TypeKind::Array {
                element: eb,
                length: 1,
            }),
        ) => same_value_up_to_maybe_uninit(
            types,
            ua,
            *eb,
            active_rc,
            active_cell,
            discovery,
            depth + 1,
        ),
        _ => false,
    }
}

fn unwrap_seq_and_maybe_uninit(types: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..4 {
        ty = unwrap_maybe_uninit(types, ty);
        match types.get(ty).map(|d| &d.kind) {
            Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => {
                ty = *e;
            }
            _ => break,
        }
    }
    unwrap_maybe_uninit(types, ty)
}

/// Extracts `(unwrapped_pointee_elem, is_raw_ptr)` for a pointer, reference, transparent pointer
/// wrapper (`NonNull<T>`, `Unique<T>`, `Box<T>`, including `TypeKind::Pattern` inside `NonNull`),
/// or niche `Option<NonNull<T>>` / `Option<&T>`.
pub(super) fn ptr_or_niche_option_elem(types: &TypeTable, ty: TypeId) -> Option<(TypeId, bool)> {
    let p = peel_pattern_ty(types, ty);
    match types.get(p).map(|d| &d.kind)? {
        TypeKind::RawPointer { pointee, .. } => {
            Some((unwrap_seq_and_maybe_uninit(types, *pointee), true))
        }
        TypeKind::Reference { pointee, .. } => {
            Some((unwrap_seq_and_maybe_uninit(types, *pointee), false))
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if variants.len() == 2 => {
            let mut ptr_field: Option<(TypeId, bool)> = None;
            let mut empty_variant = false;
            for v in variants {
                let mut non_zst = v.fields.iter().filter(|f| !types.is_zst(f.ty));
                match (non_zst.next(), non_zst.next()) {
                    (None, _) => empty_variant = true,
                    (Some(f), None) => match types
                        .get(peel_pattern_ty(types, f.ty))
                        .map(|d| &d.kind)
                    {
                        Some(TypeKind::RawPointer { pointee, .. }) => {
                            ptr_field = Some((unwrap_seq_and_maybe_uninit(types, *pointee), true));
                        }
                        Some(TypeKind::Reference { pointee, .. }) => {
                            ptr_field = Some((unwrap_seq_and_maybe_uninit(types, *pointee), false));
                        }
                        _ => return None,
                    },
                    _ => return None,
                }
            }
            empty_variant.then_some(ptr_field).flatten()
        }
        TypeKind::Adt { .. }
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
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

pub(super) fn func_calls_zeroed_alloc(func: &Func, interns: &Interns) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => {
                    if let Some(s) = interns.str(*link_name) {
                        if s.contains("zeroed") {
                            return true;
                        }
                    }
                }
                OpKind::Call {
                    callee: RCallee::Foreign { symbol, .. },
                    ..
                } => {
                    if let Some(s) = interns.str(*symbol) {
                        if s.contains("zeroed") {
                            return true;
                        }
                    }
                }
                OpKind::Intrinsic { name, .. } if interns.str(*name) == Some("zeroed") => {
                    return true;
                }
                OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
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
    false
}

fn is_heap_indirection_ty(types: &TypeTable, ty: TypeId) -> bool {
    types.get(ty).is_some_and(|d| {
        matches!(
            d.candidate(),
            RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
                | RepresentationCandidate::Box
                | RepresentationCandidate::Vec
        )
    })
}

fn collect_shallow_heap_indirections(types: &TypeTable, root_ty: TypeId) -> BTreeSet<TypeId> {
    let mut out = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !seen.insert(ty) {
            continue;
        }
        let Some(desc) = types.get(ty) else {
            continue;
        };
        if is_heap_indirection_ty(types, ty) {
            out.insert(ty);
            if desc.allocator() != AllocatorIdentity::Global {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    for &a in args.iter().skip(1) {
                        stack.push(a);
                    }
                }
            }
            continue;
        }
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        match &desc.kind {
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(fields) => stack.extend(fields.iter().copied()),
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        stack.extend(fields.iter().map(|f| f.ty));
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(cd) => {
                stack.extend(cd.upvars.iter().copied());
                stack.extend(cd.saved_locals.iter().map(|l| l.ty));
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
    out
}

/// True when `a` and `b` are instantiations of the same struct ADT whose fields all match
/// pairwise after unwrapping transparent wrappers and `MaybeUninit<T>` (e.g.
/// `ArcInner<MaybeUninit<T>>` vs `ArcInner<T>` in `Arc::new_cyclic_in`).
fn same_struct_up_to_maybe_uninit(types: &TypeTable, a: TypeId, b: TypeId) -> bool {
    let (Some(da), Some(db)) = (types.get(a), types.get(b)) else {
        return false;
    };
    let (
        TypeKind::Adt {
            def: def_a,
            kind: AdtKind::Struct { fields: fa, .. },
            ..
        },
        TypeKind::Adt {
            def: def_b,
            kind: AdtKind::Struct { fields: fb, .. },
            ..
        },
    ) = (&da.kind, &db.kind)
    else {
        return false;
    };
    def_a == def_b
        && fa.len() == fb.len()
        && fa
            .iter()
            .zip(fb)
            .all(|(x, y)| unwrap_maybe_uninit(types, x.ty) == unwrap_maybe_uninit(types, y.ty))
}

/// True when `a` and `b` are instantiations of the exact same struct `DefinitionId` whose layout,
/// JS lowering shape, and non-ZST fields all match pairwise (differing only in ZST / `PhantomData`
/// marker fields such as `BTreeMap`'s `NodeRef<Immut, K, V, LeafOrInternal>` vs
/// `NodeRef<Mut, K, V, Leaf>`). Fails closed if any non-ZST field differs in type, key, or offset.
fn same_struct_layout_up_to_zst_markers(
    types: &TypeTable,
    a: TypeId,
    b: TypeId,
    depth: u8,
) -> bool {
    if a == b {
        return true;
    }
    if depth >= 4 {
        return false;
    }
    let (Some(da), Some(db)) = (types.get(a), types.get(b)) else {
        return false;
    };
    if da.layout.size() != db.layout.size()
        || da.layout.align() != db.layout.align()
        || !da.layout.is_sized()
        || !db.layout.is_sized()
        || types.is_indirect(a) != types.is_indirect(b)
        || da.candidate() != db.candidate()
        || da.boundary_kind() != db.boundary_kind()
        || da.boundary() != db.boundary()
        || da.js.transparent.is_some() != db.js.transparent.is_some()
    {
        return false;
    }
    let (
        TypeKind::Adt {
            def: def_a,
            kind: AdtKind::Struct { fields: fa, .. },
            ..
        },
        TypeKind::Adt {
            def: def_b,
            kind: AdtKind::Struct { fields: fb, .. },
            ..
        },
    ) = (&da.kind, &db.kind)
    else {
        return false;
    };
    if def_a != def_b || fa.len() != fb.len() {
        return false;
    }
    let mut non_zst_count = 0usize;
    for (x, y) in fa.iter().zip(fb) {
        if x.key != y.key {
            return false;
        }
        let xz = types.is_zst(x.ty);
        let yz = types.is_zst(y.ty);
        if xz && yz {
            continue;
        }
        if xz || yz || x.offset != y.offset {
            return false;
        }
        non_zst_count += 1;
        if non_zst_count > 16 {
            return false;
        }
        if x.ty != y.ty && !same_struct_layout_up_to_zst_markers(types, x.ty, y.ty, depth + 1) {
            return false;
        }
    }
    non_zst_count >= 1
}

/// `rc_cell`-checked specialization of [`same_struct_layout_up_to_zst_markers`]: additionally
/// fails closed if `a`/`b` (or their peeled forms) are active `Rc`/cell/guard types or if any
/// non-ZST field is a guard type whose token would not propagate across `CastKind::Transmute`.
fn same_struct_up_to_zst_markers(
    types: &TypeTable,
    a: TypeId,
    b: TypeId,
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
    discovery: &Discovery,
    depth: u8,
) -> bool {
    if a == b {
        return true;
    }
    if depth >= 4 {
        return false;
    }
    let pa = types.peeled(a);
    let pb = types.peeled(b);
    for ty in [a, b, pa, pb] {
        if active_rc.contains(&ty)
            || active_cell.contains(&ty)
            || classify_guard_ty(types, ty, active_cell, discovery) != GuardValClass::None
        {
            return false;
        }
    }
    let (Some(da), Some(db)) = (types.get(a), types.get(b)) else {
        return false;
    };
    if da.layout.size() != db.layout.size()
        || da.layout.align() != db.layout.align()
        || !da.layout.is_sized()
        || !db.layout.is_sized()
        || types.is_indirect(a) != types.is_indirect(b)
        || da.candidate() != db.candidate()
        || da.boundary_kind() != db.boundary_kind()
        || da.boundary() != db.boundary()
        || da.js.transparent.is_some() != db.js.transparent.is_some()
    {
        return false;
    }
    let (
        TypeKind::Adt {
            def: def_a,
            kind: AdtKind::Struct { fields: fa, .. },
            ..
        },
        TypeKind::Adt {
            def: def_b,
            kind: AdtKind::Struct { fields: fb, .. },
            ..
        },
    ) = (&da.kind, &db.kind)
    else {
        return false;
    };
    if def_a != def_b || fa.len() != fb.len() {
        return false;
    }
    let mut non_zst_count = 0usize;
    for (x, y) in fa.iter().zip(fb) {
        if x.key != y.key {
            return false;
        }
        let xz = types.is_zst(x.ty);
        let yz = types.is_zst(y.ty);
        if xz && yz {
            continue;
        }
        if xz || yz || x.offset != y.offset {
            return false;
        }
        if is_any_guard_ty(discovery, x.ty) || is_any_guard_ty(discovery, y.ty) {
            return false;
        }
        non_zst_count += 1;
        if non_zst_count > 16 {
            return false;
        }
        if x.ty != y.ty
            && !same_struct_up_to_zst_markers(
                types,
                x.ty,
                y.ty,
                active_rc,
                active_cell,
                discovery,
                depth + 1,
            )
        {
            return false;
        }
    }
    non_zst_count >= 1
}

/// Returns `true` when one side is a `#[repr(C)]` struct whose field 0 at offset 0 (peeling
/// transparent/`MaybeUninit` wrappers) has the same peeled type as the other side (which must
/// itself be an ADT struct, e.g. `alloc::collections::btree::node::LeafNode<K, V>` <->
/// `InternalNode<K, V>`).
pub(super) fn is_repr_c_struct_prefix_pair(types: &TypeTable, ea: TypeId, eb: TypeId) -> bool {
    let check = |outer: TypeId, prefix: TypeId| -> bool {
        let p_outer = types.peeled(outer);
        let p_prefix = types.peeled(prefix);
        if p_outer == p_prefix {
            return false;
        }
        let prefix_is_struct = !types.is_zst(p_prefix)
            && matches!(
                types.get(p_prefix).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                })
            );
        if !prefix_is_struct {
            return false;
        }
        let Some(TypeKind::Adt {
            abi: mires_object::jir::types::NominalAbi::C,
            kind: AdtKind::Struct { fields, .. },
            ..
        }) = types.get(p_outer).map(|d| &d.kind)
        else {
            return false;
        };
        fields.first().is_some_and(|f0| {
            f0.offset == 0 && types.peeled(unwrap_maybe_uninit_plain(types, f0.ty)) == p_prefix
        })
    };
    check(ea, eb) || check(eb, ea)
}

/// Returns `true` when `ty` (after peeling transparent/`TypeKind::Pattern` wrappers) is an
/// integer or fieldless numeric enum (e.g. `usize`, `NonZero<usize>`, `core::mem::Alignment`).
pub(super) fn is_int_or_numeric_enum_ty(types: &TypeTable, ty: TypeId) -> bool {
    types.get(peel_pattern_ty(types, ty)).is_some_and(|d| {
        matches!(d.kind, TypeKind::Integer { .. })
            || matches!(
                d.js.enum_repr(),
                Some(mires_object::jir::WireEnumRepr::Number { .. })
            )
    })
}

/// Returns `true` when a `PtrToPtr` or `Transmute` cast provably cannot forge a `dyn Trait`
/// fat pointer or mutate an existing `dyn Trait` through a type-punned pointer.
///
/// Permits only:
/// 1. Same-element pointer / reference / `Option<NonNull<T>>` / `UnsafeCell<T>` / `MaybeUninit<T>`
///    / sequence-element casts (`RefCell::borrow`, `NonNull::new`, `Unique -> NonNull -> *mut T`,
///    `alloc_elems` / `dealloc_elems`), and `#[repr(C)]` offset-0 struct prefix casts
///    (`LeafNode<K, V> <-> InternalNode<K, V>`).
/// 2. Raw `*const T -> *const ()` (ZST target, e.g. `NonNull::cast::<()>()`, `fmt::rt::Argument`:
///    0-byte pointee cannot read/write bytes; casting back from `*const ()` fails closed), raw
///    `*mut T -> *mut u8` casts whose result strictly flows to deallocation (`Box::drop`,
///    `RawVec::deallocate`), or `u8 <-> T` casts inside authenticated non-zeroed allocator-backing
///    items (`alloc::alloc::*`, `alloc::raw_vec::*`, `ManagedAlloc`).
/// 3. Direct identity or `MaybeUninit<T> <-> T` value transmutes.
/// 4. Pointer-to-integer address/nullness transmutes (`ptr.is_null()`, `ptr.addr()`,
///    `fmt::Arguments::as_str`): scalar output can neither forge a `dyn Trait` nor mutate memory.
/// 5. Provenance-free integer / fieldless numeric enum to thin sized raw-pointer transmutes
///    (`NonNull::dangling::<T>()` transmuting `core::mem::Alignment` -> `NonNull<T>`, or
///    `Arguments::from_str`'s tagged `(len << 1) | 1`): a dangling provenance-free address has no
///    JS allocation and cannot forge a `dyn Trait` fat pointer.
#[expect(
    clippy::too_many_arguments,
    reason = "verifies cast soundness against item origin, authenticated std crates, SSA uses, and type table"
)]
pub(super) fn is_harmless_dyn_cast(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
    src_val: Option<ValueId>,
    op_result: Option<ValueId>,
    kind: &CastKind,
    from: TypeId,
    to: TypeId,
) -> bool {
    let types = &interns.types;
    if let (Some((ea, a_raw)), Some((eb, b_raw))) = (
        ptr_or_niche_option_elem(types, from),
        ptr_or_niche_option_elem(types, to),
    ) {
        if types.peeled(ea) == types.peeled(eb)
            || (a_raw && b_raw && same_struct_up_to_maybe_uninit(types, ea, eb))
            || (a_raw && b_raw && is_repr_c_struct_prefix_pair(types, ea, eb))
        {
            return true;
        }
        if a_raw && b_raw && types.is_zst(types.peeled(eb)) && !types.is_zst(types.peeled(ea)) {
            return true;
        }
        if a_raw && b_raw {
            let ea_byte = types.byte_element(types.peeled(ea));
            let eb_byte = types.byte_element(types.peeled(eb));
            if eb_byte && !ea_byte && u8_ptr_only_flows_to_dealloc(func, interns, op_result) {
                return true;
            }
            if ea_byte != eb_byte
                && is_alloc_backing_fn_ptr_item(item, interns)
                && (std_crate_ids.is_empty()
                    || matches!(
                        item.jir.semantic(),
                        Some(BodySemantic::Standard(
                            StandardOperation::BoxNew
                                | StandardOperation::TypedAlloc
                                | StandardOperation::TypedRealloc
                                | StandardOperation::TypedDealloc
                                | StandardOperation::ManagedDealloc
                        ))
                    )
                    || item
                        .jir
                        .body_ref()
                        .is_some_and(|b| std_crate_ids.contains(&b.item().definition.crate_id)))
            {
                return true;
            }
        }
    }
    if *kind == CastKind::Transmute && is_identity_or_maybe_uninit_fn_ptr_transmute(types, from, to)
    {
        return true;
    }
    if *kind == CastKind::Transmute
        && matches!(
            types.get(peel_pattern_ty(types, to)).map(|d| &d.kind),
            Some(TypeKind::Integer { .. })
        )
        && ptr_or_niche_option_elem(types, from).is_some()
    {
        return true;
    }
    if *kind == CastKind::Transmute
        && is_int_or_numeric_enum_ty(types, from)
        && matches!(
            types.get(peel_pattern_ty(types, to)).map(|d| &d.kind),
            Some(TypeKind::RawPointer { pointee, .. })
                if types.get(*pointee).is_some_and(|d| d.layout.is_sized())
        )
        && src_val.is_some_and(|v| is_provenance_free_int(func, types, v))
    {
        return true;
    }
    false
}

/// True when `root_val` (the result of a `*const T -> *const u8` / `*mut T -> *mut u8` cast)
/// only flows through pointer copies/casts/wrappers into deallocation or address/null checks
/// without ever being dereferenced or read as raw bytes.
pub(super) fn u8_ptr_only_flows_to_dealloc(
    func: &Func,
    interns: &Interns,
    root_val: Option<ValueId>,
) -> bool {
    let Some(root) = root_val else {
        return false;
    };
    let types = &interns.types;
    let mut tracked: BTreeSet<ValueId> = BTreeSet::new();
    tracked.insert(root);
    let mut changed = true;
    while changed && tracked.len() < 32 {
        changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let mut uses_tracked = false;
                op.kind.for_each_use(|u| {
                    if tracked.contains(&u) {
                        uses_tracked = true;
                    }
                });
                if !uses_tracked {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        if let Some(res) = op.result {
                            if tracked.insert(res) {
                                changed = true;
                            }
                        }
                    }
                    OpKind::Cast {
                        kind:
                            CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::Subtype
                            | CastKind::Transmute,
                        to,
                        ..
                    } => {
                        if matches!(
                            types.get(types.peeled(*to)).map(|d| &d.kind),
                            Some(TypeKind::Integer { signed: false, .. })
                        ) {
                            // Null check / `ptr.addr()`.
                            continue;
                        }
                        if ptr_or_niche_option_elem(types, *to)
                            .is_some_and(|(e, raw)| raw && types.byte_element(e))
                        {
                            if let Some(res) = op.result {
                                if tracked.insert(res) {
                                    changed = true;
                                }
                            }
                            continue;
                        }
                        return false;
                    }
                    OpKind::Aggregate { ty, .. }
                        if ptr_or_niche_option_elem(types, *ty)
                            .is_some_and(|(e, raw)| raw && types.byte_element(e)) =>
                    {
                        if let Some(res) = op.result {
                            if tracked.insert(res) {
                                changed = true;
                            }
                        }
                    }
                    OpKind::Field { base, .. }
                        if func
                            .ty(*base)
                            .and_then(|t| ptr_or_niche_option_elem(types, t))
                            .is_some_and(|(e, raw)| raw && types.byte_element(e)) =>
                    {
                        if let Some(res) = op.result {
                            if tracked.insert(res) {
                                changed = true;
                            }
                        }
                    }
                    OpKind::Call { callee, .. } => {
                        let is_dealloc = match callee {
                            RCallee::Foreign { symbol, .. } => {
                                interns.str(*symbol).is_some_and(|s| {
                                    s.contains("__rust_dealloc") || s.contains("__rust_realloc")
                                })
                            }
                            RCallee::Direct { link_name, .. } => {
                                interns.str(*link_name).is_some_and(|s| {
                                    s.contains("dealloc")
                                        || s.contains("deallocate")
                                        || s.contains("realloc")
                                })
                            }
                            RCallee::Indirect { .. }
                            | RCallee::Virtual { .. }
                            | RCallee::Runtime { .. }
                            | RCallee::Nop => false,
                        };
                        if !is_dealloc {
                            return false;
                        }
                    }
                    // Fail closed on every other use (deref, byte read/write, escape, host/intrinsic).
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
            match &block.term {
                RTerm::Switch { scrut, .. } if tracked.contains(scrut) => return false,
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) if tracked.contains(v) => {
                    return false;
                }
                RTerm::Goto(_)
                | RTerm::Switch { .. }
                | RTerm::Return(_)
                | RTerm::Throw(_)
                | RTerm::Unreachable
                | RTerm::Invoke { .. } => {}
            }
            let follow_target = |t: &BlockTarget| {
                for (&param, &arg) in func.blocks[t.block].params.iter().zip(&t.args) {
                    if tracked.contains(&arg) && tracked.insert(param) {
                        changed = true;
                    }
                }
            };
            block.term.for_each_target(follow_target);
        }
    }
    tracked.len() < 32
}

/// True when `CastKind::Transmute` or `CastKind::PtrToPtr` from `from` to `to` cannot observe or
/// reinterpret the internal representation of any active `Rc`/`Arc`/cell/guard.
fn is_harmless_rc_cell_cast(
    func: &Func,
    interns: &Interns,
    op_result: Option<ValueId>,
    kind: &CastKind,
    (from, to): (TypeId, TypeId),
    alloc_non_zeroed: bool,
    view: ActivePlanView<'_>,
) -> bool {
    let discovery = view.discovery;
    let active_rc = view.active_rc;
    let active_cell = view.active_cell;
    let types = &interns.types;
    if !matches!(kind, CastKind::Transmute | CastKind::PtrToPtr) {
        return false;
    }
    for ty in [from, to] {
        if classify_guard_ty(types, ty, active_cell, discovery) != GuardValClass::None {
            return false;
        }
    }
    // 0. By-value `MaybeUninit<T> <-> T` / `ManuallyDrop<T> <-> T` and 1-element array
    //    wrapping (`T <-> [MaybeUninit<T>; 1]`, `[T; N] <-> [MaybeUninit<T>; N]`, as in
    //    `core::array::IntoIter::new`). Checked before the `active_rc` guard below because
    //    `same_value_up_to_maybe_uninit` stops peeling at `active_rc` handles, keeping
    //    `Rc<T> <-> *const RcInner<T>` fail-closed while allowing lossless `[rc]` / `arr[0]`.
    if *kind == CastKind::Transmute
        && same_value_up_to_maybe_uninit(types, from, to, active_rc, active_cell, discovery, 0)
    {
        return true;
    }
    for ty in [from, to] {
        if active_rc.contains(&ty) || active_rc.contains(&types.peeled(ty)) {
            return false;
        }
    }
    // 1. Same-element pointer / `Option<NonNull<T>>` / `MaybeUninit<T>` / `[T]` cast
    //    (e.g. `NonNull::new`, `Box::assume_init`, `*mut MaybeUninit<T> <-> *mut T`,
    //    `NonNull<ArcInner<MaybeUninit<T>>> -> *const ArcInner<T>`).
    if let (Some((ea, a_raw)), Some((eb, b_raw))) = (
        ptr_or_niche_option_elem(types, from),
        ptr_or_niche_option_elem(types, to),
    ) {
        if ea == eb
            || (a_raw && b_raw && same_struct_up_to_maybe_uninit(types, ea, eb))
            || (a_raw == b_raw
                && same_struct_up_to_zst_markers(
                    types,
                    ea,
                    eb,
                    active_rc,
                    active_cell,
                    discovery,
                    0,
                ))
        {
            if active_rc.contains(&ea)
                || active_rc.contains(&eb)
                || is_any_guard_ty(discovery, ea)
                || is_any_guard_ty(discovery, eb)
            {
                return false;
            }
            // Reject `&Cell<T> -> *const Cell<T>` reference-to-raw transmute; allow
            // raw-pointer / `NonNull` / `Box` / `Option<NonNull>` casts on the same type.
            if (active_cell.contains(&ea) || active_cell.contains(&eb)) && (!a_raw || !b_raw) {
                return false;
            }
            return true;
        }
        // 2. Casting any raw pointer to `*const ()` / `*mut ()` (e.g. `Weak::is_dangling`:
        //    `(ptr as *const ()).addr() == usize::MAX` in `Rc::drop`, `Weak::upgrade`, `Arc::drop`)
        //    cannot read or observe any bytes/fields of `ea` because `()` is zero-sized; any
        //    subsequent cast from `*const ()` back to a concrete type still fails closed.
        if a_raw
            && b_raw
            && types.is_zst(eb)
            && !types.is_zst(ea)
            && !active_rc.contains(&ea)
            && !is_any_guard_ty(discovery, ea)
        {
            return true;
        }
        // 3. Allocator backing-storage casts (`*mut u8 <-> *mut T` / `*mut MaybeUninit<T>`)
        //    inside non-zeroed `alloc` functions (`mires_box_new`, `Box::new_uninit_in`,
        //    `Arc::new`, `RawVec`), OR `*const T -> *const u8` whose result only flows to
        //    deallocation (`Arc::drop`, `Rc::drop`, `RawVec::deallocate`).
        if a_raw && b_raw {
            if types.byte_element(eb)
                && !types.byte_element(ea)
                && !active_rc.contains(&ea)
                && !is_any_guard_ty(discovery, ea)
                && (alloc_non_zeroed || u8_ptr_only_flows_to_dealloc(func, interns, op_result))
            {
                return true;
            }
            if alloc_non_zeroed
                && types.byte_element(ea)
                && !types.byte_element(eb)
                && !active_rc.contains(&eb)
                && !is_any_guard_ty(discovery, eb)
            {
                return true;
            }
        }
    }
    // 3. Pointer-to-address / null check (`ptr.is_null()` / `ptr.addr()`):
    //    `transmute::<*mut T, usize>` only queries the pointer's address/nullness and never
    //    reads or observes any internal fields of `T`.
    if *kind == CastKind::Transmute
        && matches!(
            types.get(peel_pattern_ty(types, to)).map(|d| &d.kind),
            Some(TypeKind::Integer { signed: false, .. })
        )
        && ptr_or_niche_option_elem(types, from).is_some_and(|(ea, is_raw)| {
            is_raw && !active_rc.contains(&ea) && !is_any_guard_ty(discovery, ea)
        })
    {
        return true;
    }
    // 4. Dangling alignment pointer (`NonNull::dangling::<Container>()`:
    //    `transmute::<NonZero<usize> | Alignment, NonNull<Container>>` for empty `Vec`/`RawVec`).
    //    Never allowed directly on an active `Rc`/cell/guard type.
    if *kind == CastKind::Transmute
        && types.get(peel_pattern_ty(types, from)).is_some_and(|d| {
            matches!(d.kind, TypeKind::Integer { signed: false, .. })
                || matches!(
                    d.js.enum_repr(),
                    Some(mires_object::jir::WireEnumRepr::Number { .. })
                )
        })
        && ptr_or_niche_option_elem(types, to).is_some_and(|(eb, is_raw)| {
            is_raw
                && !active_rc.contains(&eb)
                && !active_cell.contains(&eb)
                && !is_any_guard_ty(discovery, eb)
        })
    {
        return true;
    }
    // 5. By-value ZST / `PhantomData`-only marker transmute between identical-layout
    //    instantiations of the same struct `DefinitionId` (e.g. `BTreeMap`'s
    //    `NodeRef<Immut, K, V, LeafOrInternal> -> NodeRef<Mut, K, V, Leaf>`), which lowers to a
    //    zero-cost JS identity value.
    if *kind == CastKind::Transmute
        && same_struct_up_to_zst_markers(types, from, to, active_rc, active_cell, discovery, 0)
    {
        return true;
    }
    false
}

fn is_array_to_slice_coercion(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let (from_p, to_p) = match (
        types
            .get(from)
            .map(|d| (d.candidate(), d.allocator(), &d.kind)),
        types
            .get(to)
            .map(|d| (d.candidate(), d.allocator(), &d.kind)),
    ) {
        (
            Some((_, _, TypeKind::Reference { pointee: a, .. })),
            Some((_, _, TypeKind::Reference { pointee: b, .. })),
        )
        | (
            Some((_, _, TypeKind::RawPointer { pointee: a, .. })),
            Some((_, _, TypeKind::RawPointer { pointee: b, .. })),
        ) => (*a, *b),
        (
            Some((
                RepresentationCandidate::Box,
                AllocatorIdentity::Global,
                TypeKind::Adt { args: fa, .. },
            )),
            Some((
                RepresentationCandidate::Box,
                AllocatorIdentity::Global,
                TypeKind::Adt { args: ta, .. },
            )),
        ) => {
            let (Some(&a), Some(&b)) = (fa.first(), ta.first()) else {
                return false;
            };
            (a, b)
        }
        _ => return false,
    };
    matches!(
        (
            types.get(types.peeled(from_p)).map(|d| &d.kind),
            types.get(types.peeled(to_p)).map(|d| &d.kind),
        ),
        (
            Some(TypeKind::Array { element: a, .. }),
            Some(TypeKind::Slice(b)),
        ) if types.peeled(*a) == types.peeled(*b)
    )
}

/// Recognizes direct global `Rc<[T; N]> -> Rc<[T]>` and `Arc<[T; N]> -> Arc<[T]>` unsizing
/// coercions with identical unpeeled element type `T` and no transparent union crossing.
///
/// Rejects structural container coercions such as `Rc<RefCell<[T; N]>> -> Rc<RefCell<[T]>>`
/// (which must remain fail-closed because the inner `RefCell`'s monomorphic `TypeId` changes).
fn global_rc_array_to_slice_coercion_elem(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<TypeId> {
    let (Some(fd), Some(td)) = (types.get(from), types.get(to)) else {
        return None;
    };
    if fd.allocator() != AllocatorIdentity::Global || td.allocator() != AllocatorIdentity::Global {
        return None;
    }
    let same_kind = matches!(
        (fd.candidate(), td.candidate()),
        (RepresentationCandidate::Rc, RepresentationCandidate::Rc)
            | (RepresentationCandidate::Arc, RepresentationCandidate::Arc)
    );
    if !same_kind {
        return None;
    }
    let (TypeKind::Adt { args: fa, .. }, TypeKind::Adt { args: ta, .. }) = (&fd.kind, &td.kind)
    else {
        return None;
    };
    let (&from_p, &to_p) = (fa.first()?, ta.first()?);
    if types.crosses_transparent_union(from_p) || types.crosses_transparent_union(to_p) {
        return None;
    }
    match (
        types.get(from_p).map(|d| &d.kind),
        types.get(to_p).map(|d| &d.kind),
    ) {
        (Some(TypeKind::Array { element: a, .. }), Some(TypeKind::Slice(b))) if a == b => Some(*a),
        _ => None,
    }
}

/// True when `from -> to` is a mutability-only coercion (`&mut T -> &T` or `*mut T -> *const T`)
/// preserving the exact pointee type without unsizing or reference-to-raw conversion.
fn is_same_pointee_mut_to_const_coercion(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    match (
        types.get(types.peeled(from)).map(|d| &d.kind),
        types.get(types.peeled(to)).map(|d| &d.kind),
    ) {
        (
            Some(TypeKind::Reference { pointee: a, .. }),
            Some(TypeKind::Reference { pointee: b, .. }),
        )
        | (
            Some(TypeKind::RawPointer { pointee: a, .. }),
            Some(TypeKind::RawPointer { pointee: b, .. }),
        ) => types.peeled(*a) == types.peeled(*b),
        _ => false,
    }
}

/// True when `from -> to` reifies a zero-sized `FnDef` or captureless `Closure` into a `FnPtr`.
fn is_fn_item_to_fn_ptr_coercion(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    matches!(
        (
            types.get(types.peeled(from)).map(|d| &d.kind),
            types.get(types.peeled(to)).map(|d| &d.kind),
        ),
        (
            Some(TypeKind::FnDef { .. } | TypeKind::Closure { .. }),
            Some(TypeKind::FnPtr { .. }),
        )
    )
}

/// Extracts `(unpeeled_pointee, is_raw_ptr, is_mutable)` for a reference, raw pointer, or plain
/// transparent pointer wrapper (`NonNull<T>`, `Unique<T>`, `ManuallyDrop<*const T>`), stopping and
/// returning `None` if any wrapper step is a managed representation candidate (`Rc`/`Arc`/`Box`/
/// `RefCell`/`Mutex`/`RwLock`/etc.) so `Rc<T>` itself is never mistaken for `*const RcInner<T>`.
fn ptr_pointee_unpeeled(types: &TypeTable, ty: TypeId) -> Option<(TypeId, bool, bool)> {
    let mut cur = ty;
    for _ in 0..8 {
        let desc = types.get(cur)?;
        if desc.candidate() != RepresentationCandidate::None {
            return None;
        }
        match &desc.kind {
            TypeKind::Reference { pointee, mutable } => return Some((*pointee, false, *mutable)),
            TypeKind::RawPointer { pointee, mutable } => return Some((*pointee, true, *mutable)),
            TypeKind::Pattern(base) => {
                if *base == cur {
                    return None;
                }
                cur = *base;
            }
            TypeKind::Adt { .. }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => {
                let next = desc.js.transparent?.ty;
                if next == cur {
                    return None;
                }
                cur = next;
            }
        }
    }
    None
}

fn build_val_defs(func: &Func) -> Vec<Option<&Op>> {
    let mut defs = vec![None; func.values.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                if let Some(slot) = defs.get_mut(res.0 as usize) {
                    *slot = Some(op);
                }
            }
        }
    }
    defs
}

fn single_cell_store(func: &Func, cell: CellId) -> Option<ValueId> {
    let mut stored: Option<ValueId> = None;
    let mut count = 0u32;
    for blk in &func.blocks {
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell: c, v } if *c == cell => {
                    count = count.saturating_add(1);
                    if count > 1 {
                        return None;
                    }
                    stored = Some(*v);
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } if *c == cell => return None,
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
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
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    (count == 1).then_some(stored).flatten()
}

/// True when raw pointer value `start` originates locally from an immutable `&expected_pt`
/// (`&x as *const U` / `NonNull::from_ref(x)` / `&raw const *x`), never from an arbitrary raw
/// pointer or `&mut U`.
fn raw_ptr_originates_from_immut_ref(
    func: &Func,
    types: &TypeTable,
    start: ValueId,
    expected_pt: TypeId,
) -> bool {
    let val_defs = build_val_defs(func);
    let mut cur = start;
    for _ in 0..16 {
        let Some(def) = val_defs.get(cur.0 as usize).copied().flatten() else {
            return false;
        };
        match &def.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } => cur = *src,
            OpKind::Cast {
                kind: CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Transmute,
                v: src,
                from,
                to,
            } => {
                let Some((from_pt, from_raw, from_mut)) = ptr_pointee_unpeeled(types, *from) else {
                    return false;
                };
                let Some((to_pt, to_raw, _)) = ptr_pointee_unpeeled(types, *to) else {
                    return false;
                };
                if !to_raw || to_pt != expected_pt || from_pt != expected_pt {
                    return false;
                }
                if !from_raw {
                    return !from_mut;
                }
                cur = *src;
            }
            OpKind::RawView {
                root: Root::Value(r),
                path,
                ..
            } if matches!(path.as_slice(), [Proj::Deref]) => {
                return func.ty(*r).is_some_and(|rty| {
                    ptr_pointee_unpeeled(types, rty) == Some((expected_pt, false, false))
                });
            }
            OpKind::Aggregate { ty, fields, .. }
                if ptr_pointee_unpeeled(types, *ty)
                    .is_some_and(|(pt, is_raw, _)| is_raw && pt == expected_pt) =>
            {
                let mut non_zst = fields
                    .iter()
                    .copied()
                    .filter(|f| func.ty(*f).is_some_and(|ft| !types.is_zst(ft)));
                let Some(inner) = non_zst.next() else {
                    return false;
                };
                if non_zst.next().is_some() {
                    return false;
                }
                if !func.ty(inner).is_some_and(|ft| {
                    ptr_pointee_unpeeled(types, ft)
                        .is_some_and(|(pt, is_raw, _)| is_raw && pt == expected_pt)
                }) {
                    return false;
                }
                cur = inner;
            }
            OpKind::Field { base, .. }
                if func.ty(*base).is_some_and(|bty| {
                    ptr_pointee_unpeeled(types, bty)
                        .is_some_and(|(pt, is_raw, _)| is_raw && pt == expected_pt)
                }) =>
            {
                cur = *base;
            }
            OpKind::CellLoad(cell) => {
                let Some(src) = single_cell_store(func, *cell) else {
                    return false;
                };
                cur = src;
            }
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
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
            | OpKind::VtableEq { .. } => return false,
        }
    }
    false
}

/// Recognizes `core::fmt::rt::ArgumentType::Placeholder { value, formatter, .. }` purely from
/// `TypeTable` + `Interns` (mirroring `analysis::heap::boxes::scanner::is_named_core_fmt_placeholder`):
/// verifies the 2-variant `[Placeholder, Count]` shape, `value: RawPointer`, `formatter: FnPtr`
/// returning `core::result::Result` (`EnumBoundaryKind::Result`), and `ArgumentType` residing in
/// the same `crate_id` as `core::result::Result` (failing closed on fake user-crate enums).
fn is_core_fmt_placeholder_aggregate(
    types: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    variant: u32,
) -> Option<(usize, usize)> {
    if variant != 0 {
        return None;
    }
    let desc = types.get(types.peeled(ty))?;
    let TypeKind::Adt {
        def,
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let v0 = &variants[VariantIdx(0)];
    let v1 = &variants[VariantIdx(1)];
    if interns.str(v0.name) != Some("Placeholder") || interns.str(v1.name) != Some("Count") {
        return None;
    }
    let mut value_idx = None;
    let mut formatter_idx = None;
    let mut formatter_sig = None;
    for (idx, field) in v0.fields.iter().enumerate() {
        match field.key {
            FieldKey::Name(name) if interns.str(name) == Some("value") => {
                if !matches!(
                    types.get(types.peeled(field.ty)).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { .. })
                ) {
                    return None;
                }
                value_idx = Some(idx);
            }
            FieldKey::Name(name) if interns.str(name) == Some("formatter") => {
                let Some(TypeKind::FnPtr { sig }) =
                    types.get(types.peeled(field.ty)).map(|d| &d.kind)
                else {
                    return None;
                };
                formatter_idx = Some(idx);
                formatter_sig = Some(*sig);
            }
            FieldKey::Name(_) | FieldKey::Index(_) | FieldKey::Transparent => {
                if !types.is_zst(field.ty) {
                    return None;
                }
            }
        }
    }
    let sig_desc = interns.sig(formatter_sig?)?;
    let TypeKind::Adt {
        def: out_def,
        kind: AdtKind::Enum { meta: out_meta, .. },
        ..
    } = types.get(types.peeled(sig_desc.output)).map(|d| &d.kind)?
    else {
        return None;
    };
    if out_meta.boundary_kind != EnumBoundaryKind::Result || out_def.crate_id != def.crate_id {
        return None;
    }
    Some((value_idx?, formatter_idx?))
}

fn resolve_concrete_formatter_fn<'a>(
    func: &Func,
    types: &TypeTable,
    interns: &'a Interns,
    val_defs: &[Option<&Op>],
    mut v: ValueId,
) -> Option<&'a str> {
    for _ in 0..16 {
        if let Some(ty) = func.ty(v) {
            if let Some(TypeKind::FnDef {
                instance: Some(r), ..
            }) = types.get(types.peeled(ty)).map(|d| &d.kind)
            {
                return interns.str(r.link_name);
            }
        }
        let def = val_defs.get(v.0 as usize).copied().flatten()?;
        match &def.kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::CellLoad(cell) => v = single_cell_store(func, *cell)?,
            OpKind::Cast {
                kind:
                    CastKind::Transmute
                    | CastKind::PointerCoercion
                    | CastKind::FnPtrToPtr
                    | CastKind::PtrToPtr
                    | CastKind::Subtype,
                v: src,
                ..
            } => v = *src,
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && matches!(
                        interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                v = args[0];
            }
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(r),
                offset: 0,
            }) => return interns.str(r.link_name),
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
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
        }
    }
    None
}

fn formatter_sig_matches_immut_ref(
    table: &BTreeMap<JsName, LinkItem>,
    fmt_name: &str,
    expected_pt: TypeId,
) -> bool {
    let Some(item) = table.get(fmt_name) else {
        return false;
    };
    let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) else {
        return false;
    };
    if sig.arguments.len() != 2 {
        return false;
    }
    ptr_pointee_unpeeled(&interns.types, sig.arguments[0]) == Some((expected_pt, false, false))
}

#[derive(Clone, Copy)]
enum RcFmtUse<'a> {
    Op(&'a Op),
    EdgeArg(ValueId),
    Escape,
}

fn build_rc_fmt_uses(func: &Func) -> Vec<Vec<RcFmtUse<'_>>> {
    let mut uses: Vec<Vec<RcFmtUse<'_>>> = vec![Vec::new(); func.values.len()];
    let push_edge = |uses: &mut [Vec<RcFmtUse<'_>>], target: &BlockTarget| {
        for (&param, &arg) in func.blocks[target.block].params.iter().zip(&target.args) {
            if let Some(slot) = uses.get_mut(arg.0 as usize) {
                slot.push(RcFmtUse::EdgeArg(param));
            }
        }
    };
    for block in &func.blocks {
        for op in block.all_ops() {
            op.kind.for_each_use(|u| {
                if let Some(slot) = uses.get_mut(u.0 as usize) {
                    slot.push(RcFmtUse::Op(op));
                }
            });
        }
        match &block.term {
            RTerm::Goto(t) => push_edge(&mut uses, t),
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                if let Some(slot) = uses.get_mut(scrut.0 as usize) {
                    slot.push(RcFmtUse::Escape);
                }
                for c in cases {
                    push_edge(&mut uses, &c.target);
                }
                push_edge(&mut uses, default);
            }
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                if let Some(slot) = uses.get_mut(v.0 as usize) {
                    slot.push(RcFmtUse::Escape);
                }
            }
            RTerm::Invoke { normal, unwind, .. } => {
                push_edge(&mut uses, normal);
                push_edge(&mut uses, unwind);
            }
            RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
        }
    }
    uses
}

fn val_only_flows_to_audited_fmt_placeholder(
    func: &Func,
    interns: &Interns,
    cx: &RcCellAuditCx<'_>,
    start: ValueId,
    expected_pt: TypeId,
) -> bool {
    let types = &interns.types;
    let val_defs = build_val_defs(func);
    let val_uses = build_rc_fmt_uses(func);
    let is_allowed_raw = |ty: TypeId| {
        ptr_pointee_unpeeled(types, ty)
            .is_some_and(|(pt, is_raw, _)| is_raw && (pt == expected_pt || types.is_zst(pt)))
    };

    let mut stack = vec![start];
    let mut seen = BTreeSet::new();
    let mut saw_placeholder = false;
    while let Some(v) = stack.pop() {
        if !seen.insert(v) {
            continue;
        }
        let Some(v_uses) = val_uses.get(v.0 as usize) else {
            return false;
        };
        for &site in v_uses {
            match site {
                RcFmtUse::EdgeArg(param) => stack.push(param),
                RcFmtUse::Escape => return false,
                RcFmtUse::Op(uop) => match &uop.kind {
                    OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                        let Some(r) = uop.result else { return false };
                        stack.push(r);
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Cast {
                        kind:
                            CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::Subtype
                            | CastKind::Transmute,
                        v: u,
                        to,
                        ..
                    } if *u == v && is_allowed_raw(*to) => {
                        let Some(r) = uop.result else { return false };
                        stack.push(r);
                    }
                    OpKind::Field { base, .. }
                        if *base == v
                            && func.ty(v).is_some_and(is_allowed_raw)
                            && uop
                                .result
                                .and_then(|r| func.ty(r))
                                .is_some_and(is_allowed_raw) =>
                    {
                        let Some(r) = uop.result else { return false };
                        stack.push(r);
                    }
                    OpKind::Aggregate { ty, .. } if is_allowed_raw(*ty) => {
                        let Some(r) = uop.result else { return false };
                        stack.push(r);
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        fields,
                        ..
                    } => {
                        let Some((value_idx, formatter_idx)) =
                            is_core_fmt_placeholder_aggregate(types, interns, *ty, *variant)
                        else {
                            return false;
                        };
                        if fields.get(value_idx) != Some(&v)
                            || fields
                                .iter()
                                .enumerate()
                                .any(|(i, &f)| i != value_idx && f == v)
                        {
                            return false;
                        }
                        let Some(fmt_name) = resolve_concrete_formatter_fn(
                            func,
                            types,
                            interns,
                            &val_defs,
                            fields[formatter_idx],
                        ) else {
                            return false;
                        };
                        if !cx.audited_ssa_fns.contains(fmt_name)
                            || !formatter_sig_matches_immut_ref(cx.table, fmt_name, expected_pt)
                        {
                            return false;
                        }
                        saw_placeholder = true;
                    }
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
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
                    | OpKind::VtableEq { .. } => return false,
                },
            }
        }
    }
    saw_placeholder
}

/// True when `from -> to` is a safe reference-to-`&dyn Trait` unsizing coercion (`&T -> &dyn Trait`
/// or `&mut T -> &mut dyn Trait`, never a raw pointer).
fn is_safe_ref_to_dyn_coercion(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    matches!(
        (
            types.get(types.peeled(from)).map(|d| &d.kind),
            types.get(types.peeled(to)).map(|d| &d.kind),
        ),
        (
            Some(TypeKind::Reference { .. }),
            Some(TypeKind::Reference { pointee: to_p, .. }),
        ) if matches!(
            types.get(types.peeled(*to_p)).map(|d| &d.kind),
            Some(TypeKind::Dynamic { .. })
        )
    )
}

/// Outer-pointer `T -> dyn Trait` unsizing coercion that leaves `T`'s concrete fields/upvars
/// untouched (never nested structural unsizing such as `Box<RefCell<Concrete>> -> Box<RefCell<dyn Tr>>`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OuterDynCoercion {
    /// `&T -> &dyn Trait` or `&mut T -> &mut dyn Trait`.
    SafeRef,
    /// `Box<T, Global> -> Box<dyn Trait, Global>`, `Rc<T, Global> -> Rc<dyn Trait, Global>`, or
    /// `Arc<T, Global> -> Arc<dyn Trait, Global>` where the direct pointee `to_pointee` is
    /// unpeeled `TypeKind::Dynamic`.
    GlobalSmartPtr {
        from_pointee: TypeId,
        to_pointee: TypeId,
    },
}

fn classify_outer_dyn_coercion(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<OuterDynCoercion> {
    if is_safe_ref_to_dyn_coercion(types, from, to) {
        return Some(OuterDynCoercion::SafeRef);
    }
    let (Some(fd), Some(td)) = (types.get(from), types.get(to)) else {
        return None;
    };
    if fd.allocator() != AllocatorIdentity::Global
        || td.allocator() != AllocatorIdentity::Global
        || fd.candidate() != td.candidate()
        || !matches!(
            fd.candidate(),
            RepresentationCandidate::Box
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
        )
    {
        return None;
    }
    let (TypeKind::Adt { args: fa, .. }, TypeKind::Adt { args: ta, .. }) = (&fd.kind, &td.kind)
    else {
        return None;
    };
    let (&from_pointee, &to_pointee) = (fa.first()?, ta.first()?);
    // Require `to_pointee` ITSELF (unpeeled) to be `TypeKind::Dynamic` so nested structural
    // unsizing like `Box<RefCell<Concrete>> -> Box<RefCell<dyn Tr>>` fails closed.
    if matches!(
        types.get(to_pointee).map(|d| &d.kind),
        Some(TypeKind::Dynamic { .. })
    ) {
        Some(OuterDynCoercion::GlobalSmartPtr {
            from_pointee,
            to_pointee,
        })
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GuardValClass {
    None,
    Guard(TypeId),
    /// Reference to an active guard (`(cell_ty, is_mut)`).
    GuardRef(TypeId, bool),
    GuardResult(TypeId),
    GuardOption(TypeId, u32),
    GuardRefOption(TypeId, u32),
    GuardBothResult(TypeId),
    GuardMixedResult([Option<TypeId>; 2]),
    GuardErr(TypeId),
    GuardErrRef(TypeId),
}

fn classify_guard_ty(
    types: &TypeTable,
    ty: TypeId,
    active_cell: &BTreeSet<TypeId>,
    discovery: &Discovery,
) -> GuardValClass {
    if active_cell.is_empty() || discovery.guard_to_cell.is_empty() {
        return GuardValClass::None;
    }
    // Check UNPEELED `ty` first so `&RwLock<T>` (the peeled form of `RwLockReadGuard`) never
    // aliases with a guard or `PoisonError<Guard>`.
    if let Some(&owner) = discovery.guard_to_cell.get(&ty) {
        if active_cell.contains(&owner) {
            return GuardValClass::Guard(owner);
        }
    }
    if let Some(&owner) = discovery.guard_result_to_cell.get(&ty) {
        if active_cell.contains(&owner) {
            return GuardValClass::GuardResult(owner);
        }
    }
    if let Some(&(owner, some_v)) = discovery.guard_option_to_cell.get(&ty) {
        if active_cell.contains(&owner) {
            return GuardValClass::GuardOption(owner, some_v);
        }
    }
    if let Some(&(owner, some_v)) = discovery.guard_ref_option_to_cell.get(&ty) {
        if active_cell.contains(&owner) {
            return GuardValClass::GuardRefOption(owner, some_v);
        }
    }
    if let Some(&owner) = discovery.guard_both_result_to_cell.get(&ty) {
        if active_cell.contains(&owner) {
            return GuardValClass::GuardBothResult(owner);
        }
    }
    if let Some(&[o0, o1]) = discovery.guard_mixed_result_to_cell.get(&ty) {
        let a0 = o0.filter(|c| active_cell.contains(c));
        let a1 = o1.filter(|c| active_cell.contains(c));
        if a0.is_some() || a1.is_some() {
            return GuardValClass::GuardMixedResult([a0, a1]);
        }
    }
    if let Some(&owner) = discovery.guard_err_to_cell.get(&ty) {
        if active_cell.contains(&owner) {
            return GuardValClass::GuardErr(owner);
        }
    }
    if let Some(TypeKind::Reference { pointee, mutable }) = types.get(ty).map(|d| &d.kind) {
        if let Some(&owner) = discovery.guard_to_cell.get(pointee) {
            if active_cell.contains(&owner) {
                return GuardValClass::GuardRef(owner, *mutable);
            }
        }
        if let Some(&owner) = discovery.guard_err_to_cell.get(pointee) {
            if active_cell.contains(&owner) {
                return GuardValClass::GuardErrRef(owner);
            }
        }
    }
    GuardValClass::None
}

fn step_proj_ty(types: &TypeTable, cur_ty: TypeId, proj: &Proj) -> Option<TypeId> {
    let peeled = peel_pattern_ty(types, cur_ty);
    let desc = types.get(peeled)?;
    match proj {
        Proj::Deref => match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                Some(*pointee)
            }
            TypeKind::Adt { args, .. } if desc.candidate() == RepresentationCandidate::Box => {
                args.first().copied()
            }
            TypeKind::Adt { .. }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => None,
        },
        Proj::Field { ty, .. } => Some(*ty),
        Proj::Index(_) | Proj::ConstantIndex { .. } => {
            if let TypeKind::Array { element, .. } | TypeKind::Slice(element) = desc.kind {
                Some(element)
            } else {
                None
            }
        }
        Proj::Subslice { .. } | Proj::Downcast { .. } => Some(peeled),
    }
}

fn is_refcell_value_field(
    types: &TypeTable,
    interns: &Interns,
    cur_ty: TypeId,
    field_idx: u32,
    view: ActivePlanView<'_>,
) -> bool {
    if !view.active_cell.contains(&cur_ty)
        || !view
            .discovery
            .cell_candidates
            .get(&cur_ty)
            .is_some_and(|c| c.kind == CellKind::RefCell)
    {
        return false;
    }
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = types.get(cur_ty).map(|d| &d.kind)
    else {
        return false;
    };
    fields
        .get(FieldIdx(field_idx))
        .is_some_and(|f| matches!(f.key, FieldKey::Name(k) if interns.str(k) == Some("value")))
}

fn audit_place_path(
    types: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    view: ActivePlanView<'_>,
    disq: &mut AuditDisqualifications,
) -> Option<TypeId> {
    audit_place_path_with_drop_glue(types, root_ty, path, view, disq, None)
}

fn audit_place_path_with_drop_glue(
    types: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    view: ActivePlanView<'_>,
    disq: &mut AuditDisqualifications,
    drop_glue_interns: Option<&Interns>,
) -> Option<TypeId> {
    let discovery = view.discovery;
    let active_rc = view.active_rc;
    let active_cell = view.active_cell;
    let mut cur = root_ty;
    for proj in path {
        if let Proj::Field { field, .. } = proj {
            // Check UNPEELED `cur`: accessing `.0` on a user newtype `struct R(Rc<T>)` does not
            // read `Rc<T>`'s private fields.
            if active_rc.contains(&cur) {
                disq.rc.insert(cur);
            }
            if active_cell.contains(&cur) {
                let allow_refcell_value_drop = drop_glue_interns.is_some_and(|interns| {
                    is_refcell_value_field(types, interns, cur, *field, view)
                });
                if !allow_refcell_value_drop {
                    disq.cell.insert(cur);
                }
            }
            if let Some(&owner) = discovery.guard_to_cell.get(&cur) {
                if active_cell.contains(&owner) {
                    disq.cell.insert(owner);
                }
            }
        }
        cur = step_proj_ty(types, cur, proj)?;
    }
    Some(cur)
}

fn root_ty_of(func: &Func, root: &Root) -> Option<TypeId> {
    match root {
        Root::Value(v) => func.ty(*v),
        Root::Cell(c) => func.cells.get(*c).map(|cell| cell.ty),
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct GuardToken {
    block: u32,
    op_idx: u32,
    cell_ty: TypeId,
    is_mut: bool,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum GuardLoc {
    Value(ValueId),
    Cell(CellId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RootTokenState {
    /// Non-empty sorted deduplicated set of `1..=MAX_EXACT` guard tokens that this location may
    /// hold. Unused trailing slots (`len..MAX_EXACT`) are filled with `tokens[0]` so derived `Eq`
    /// is canonical.
    Set {
        tokens: [GuardToken; Self::MAX_EXACT],
        len: u8,
    },
    Ambiguous,
}

impl RootTokenState {
    const MAX_EXACT: usize = 4;

    #[inline]
    fn one(tok: GuardToken) -> Self {
        Self::Set {
            tokens: [tok; Self::MAX_EXACT],
            len: 1,
        }
    }

    #[inline]
    fn as_slice(&self) -> Option<&[GuardToken]> {
        match self {
            Self::Set { tokens, len } => Some(&tokens[..usize::from(*len)]),
            Self::Ambiguous => None,
        }
    }

    fn merge(self, other: Self) -> Self {
        let (Some(a), Some(b)) = (self.as_slice(), other.as_slice()) else {
            return Self::Ambiguous;
        };
        let mut out = [a[0]; Self::MAX_EXACT];
        let mut n = 0usize;
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() || j < b.len() {
            let next = match (a.get(i), b.get(j)) {
                (Some(&x), Some(&y)) if x == y => {
                    i += 1;
                    j += 1;
                    x
                }
                (Some(&x), Some(&y)) if x < y => {
                    i += 1;
                    x
                }
                (_, Some(&y)) => {
                    j += 1;
                    y
                }
                (Some(&x), None) => {
                    i += 1;
                    x
                }
                (None, None) => break,
            };
            if n == Self::MAX_EXACT {
                return Self::Ambiguous;
            }
            out[n] = next;
            n += 1;
        }
        debug_assert!(n >= 1);
        let fill = out[0];
        for slot in &mut out[n..] {
            *slot = fill;
        }
        Self::Set {
            tokens: out,
            len: n as u8,
        }
    }

    #[inline]
    fn may_hold(&self, tok: GuardToken) -> bool {
        match self {
            Self::Set { tokens, len } => tokens[..usize::from(*len)].contains(&tok),
            Self::Ambiguous => true,
        }
    }
}

#[derive(Clone, Default, Eq, PartialEq)]
struct GuardFlowState {
    active: BTreeSet<GuardToken>,
    roots: BTreeMap<GuardLoc, RootTokenState>,
    /// Monotone drop-flag correlation: for every `tok ∈ active` and `loc ∈ must_be_true[tok]`,
    /// every concrete execution path reaching this point with `tok` live guarantees `loc == 1`.
    /// When `tok` is live on both incoming edges of a join, `must_be_true[tok]` intersects; when
    /// `tok` is live on only one edge, the implication holds vacuously on the inactive edge and is
    /// preserved from the active edge.
    must_be_true: BTreeMap<GuardToken, BTreeSet<GuardLoc>>,
}

impl GuardFlowState {
    fn join_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for &tok in &other.active {
            if self.active.insert(tok) {
                changed = true;
                if let Some(locs) = other.must_be_true.get(&tok) {
                    if !locs.is_empty() {
                        self.must_be_true.insert(tok, locs.clone());
                    }
                }
            } else if let Some(cur_locs) = self.must_be_true.get_mut(&tok) {
                if let Some(other_locs) = other.must_be_true.get(&tok) {
                    let before = cur_locs.len();
                    cur_locs.retain(|l| other_locs.contains(l));
                    if cur_locs.len() != before {
                        changed = true;
                    }
                    if cur_locs.is_empty() {
                        self.must_be_true.remove(&tok);
                    }
                } else {
                    self.must_be_true.remove(&tok);
                    changed = true;
                }
            }
        }
        for (&loc, &st) in &other.roots {
            match self.roots.get_mut(&loc) {
                None => {
                    self.roots.insert(loc, st);
                    changed = true;
                }
                Some(cur) => {
                    let merged = cur.merge(st);
                    if *cur != merged {
                        *cur = merged;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    fn map_edge(
        &self,
        target_params: &[ValueId],
        args: &[ValueId],
        const_one_vals: &BTreeSet<ValueId>,
    ) -> Self {
        let mut out = self.clone();
        for (&param, &arg) in target_params.iter().zip(args.iter()) {
            let dst = GuardLoc::Value(param);
            if let Some(&st) = self.roots.get(&GuardLoc::Value(arg)) {
                out.roots.insert(dst, st);
            } else {
                out.roots.remove(&dst);
            }
        }
        if !target_params.is_empty() && !self.active.is_empty() {
            for &tok in &self.active {
                let src_locs = self.must_be_true.get(&tok);
                let mut dst_locs = src_locs.cloned().unwrap_or_default();
                for &param in target_params {
                    dst_locs.remove(&GuardLoc::Value(param));
                }
                for (&param, &arg) in target_params.iter().zip(args.iter()) {
                    let is_one = const_one_vals.contains(&arg)
                        || src_locs.is_some_and(|ls| ls.contains(&GuardLoc::Value(arg)));
                    if is_one {
                        dst_locs.insert(GuardLoc::Value(param));
                    }
                }
                if dst_locs.is_empty() {
                    out.must_be_true.remove(&tok);
                } else {
                    out.must_be_true.insert(tok, dst_locs);
                }
            }
        }
        out
    }

    /// Filters out tokens whose drop-flag `scrut` is guaranteed to be `1` whenever live, used on
    /// outgoing `Switch` edges where `scrut == 0` is proven.
    fn without_tokens_requiring_true(&self, scrut: ValueId) -> Self {
        let scrut_loc = GuardLoc::Value(scrut);
        let mut out = self.clone();
        let to_remove: Vec<GuardToken> = out
            .active
            .iter()
            .copied()
            .filter(|tok| {
                out.must_be_true
                    .get(tok)
                    .is_some_and(|ls| ls.contains(&scrut_loc))
            })
            .collect();
        for tok in to_remove {
            out.active.remove(&tok);
            out.must_be_true.remove(&tok);
        }
        out
    }
}

/// Reachable vtable index for resolving `RCallee::Virtual { slot, receiver }`, `DropGlue::Dynamic`,
/// and `NativeRcDrop` on `Rc<dyn Trait>` during `cell_form` interprocedural effect propagation and
/// borrow-overlap checking. Fails closed to `None` (opaque) whenever the closed-world vtable set
/// for a principal cannot be proven complete.
#[derive(Default)]
pub(super) struct CellVtableIndex {
    world_opaque: bool,
    by_principal: BTreeMap<DefinitionId, Vec<JsName>>,
    /// Per-monomorphized `dyn_ty` vtables (`peeled_dyn_ty -> Vec<JsName>`) built from closed-world
    /// `PointerCoercion` / `ConstTree::Dyn` / `DynUpcast` edges.
    by_dyn_ty: BTreeMap<TypeId, Vec<JsName>>,
    /// Principals where every live vtable is accounted for by non-opaque unsize edges so
    /// `by_dyn_ty` narrowing is sound (otherwise falls back to `by_principal`).
    exact_dyn_ty_principals: BTreeSet<DefinitionId>,
    /// Primary-supertrait upcast edges (`super_principal -> { sub_principals }`) for
    /// `CastKind::DynUpcast { slot: None }`, where the subtrait vtable stays live at runtime.
    primary_subtraits: BTreeMap<DefinitionId, BTreeSet<DefinitionId>>,
    opaque_principals: BTreeSet<DefinitionId>,
}

fn collect_dyn_principals_in_ty(
    types: &TypeTable,
    root_ty: TypeId,
    out: &mut BTreeSet<DefinitionId>,
) {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = types.get(ty) else {
            continue;
        };
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        match &desc.kind {
            TypeKind::Dynamic {
                principal: Some(p), ..
            } => {
                out.insert(p.def);
            }
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        stack.extend(fields.iter().map(|f| f.ty));
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            TypeKind::Dynamic {
                principal: None, ..
            }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
}

fn extract_sole_dyn_principal(types: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let mut set = BTreeSet::new();
    collect_dyn_principals_in_ty(types, ty, &mut set);
    if set.len() == 1 {
        set.into_iter().next()
    } else {
        None
    }
}

impl<F: Borrow<Func>> ReachabilityCx<'_, F> {
    #[expect(
        clippy::too_many_lines,
        reason = "closed-world per-principal and per-dyn_ty vtable index builder over reachable vtables, statics, and SSA functions"
    )]
    pub(super) fn build_vtable_index(
        &self,
        reachable: &BTreeSet<JsName>,
        has_custom_panic_hook: bool,
    ) -> CellVtableIndex {
        let table = self.table;
        let funcs = self.funcs;
        let heap = self.cx.heap;
        let existing_bodies = self.existing_bodies;
        let existing_ssa_bodies = self.existing_ssa_bodies;
        let discovery = self.view.discovery;
        let active_rc = self.view.active_rc;
        let active_cell = self.view.active_cell;
        let mut idx = CellVtableIndex::default();
        let mut vtable_concretes: BTreeMap<DefinitionId, Vec<(TypeId, TypeId, JsName)>> =
            BTreeMap::new();
        let mut unsize_edges: BTreeSet<(TypeId, DefinitionId, TypeId)> = BTreeSet::new();
        let mut dyn_ty_upcast_edges: BTreeSet<((TypeId, DefinitionId), (TypeId, DefinitionId))> =
            BTreeSet::new();
        let mut upcast_principals: BTreeSet<(DefinitionId, DefinitionId)> = BTreeSet::new();
        let mut opaque_unsize_principals: BTreeSet<DefinitionId> = BTreeSet::new();
        let mut const_fail_closed = false;

        for name in reachable {
            let Some(item) = table.get(name) else {
                idx.world_opaque = true;
                return idx;
            };
            if item.kind == ItemKind::Vtable {
                let (Some(vt), Some(interns)) = (
                    item.jir.body().and_then(Body::as_vtable),
                    item.jir.interns(),
                ) else {
                    idx.world_opaque = true;
                    return idx;
                };
                if let Some(principal) = vt.trait_def() {
                    idx.by_principal
                        .entry(principal)
                        .or_default()
                        .push(name.clone());
                    let peeled_c = interns.types.peeled(vt.concrete);
                    vtable_concretes.entry(principal).or_default().push((
                        vt.concrete,
                        peeled_c,
                        name.clone(),
                    ));
                }
                for m in &vt.methods {
                    if let VtableMethod::TraitVPtr(super_s) = m {
                        if interns.str(*super_s).is_none_or(|s| !reachable.contains(s)) {
                            idx.world_opaque = true;
                            return idx;
                        }
                    }
                }
                continue;
            }
            if item.kind == ItemKind::Static {
                if let (Some(st), Some(interns)) = (
                    item.jir.body().and_then(Body::as_static),
                    item.jir.interns(),
                ) {
                    if item.linkage.is_exported() || item.linkage.is_root() {
                        collect_dyn_principals_in_ty(
                            &interns.types,
                            st.ty,
                            &mut idx.opaque_principals,
                        );
                    }
                    scan_const_tree_dyn_facts(
                        &interns.types,
                        interns,
                        &st.init,
                        Some(st.ty),
                        &mut unsize_edges,
                        &mut opaque_unsize_principals,
                        &mut const_fail_closed,
                    );
                }
                continue;
            }
            if existing_bodies.contains_key(name)
                || crate::analysis::heap::is_dead_native_hook_item(heap, item)
                || crate::analysis::heap::native_vec_drop_glue_elem(heap, item).is_some()
                || discovery
                    .supported_rc_items
                    .get(name)
                    .is_some_and(|i| active_rc.contains(&i.rc_ty))
                || discovery
                    .supported_cell_items
                    .get(name)
                    .is_some_and(|i| active_cell.contains(&i.cell_ty))
            {
                continue;
            }
            if item.kind == ItemKind::Import {
                if let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) {
                    for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                        collect_dyn_principals_in_ty(
                            &interns.types,
                            ty,
                            &mut idx.opaque_principals,
                        );
                    }
                }
                continue;
            }
            if item.kind != ItemKind::Fn {
                continue;
            }
            let (Some(func), Some(interns)) = (
                existing_ssa_bodies
                    .get(name)
                    .map(VerifiedFunc::as_func)
                    .or_else(|| {
                        funcs
                            .get(name)
                            .and_then(|r| r.as_ref().ok().map(Borrow::borrow))
                    }),
                item.jir.interns(),
            ) else {
                let known_non_forging = matches!(
                    item.synthesized,
                    Some(mires_object::item::SynthesizedItem::AllocShim {
                        body: mires_object::item::AllocShimBody::Empty
                            | mires_object::item::AllocShimBody::Runtime { .. },
                        ..
                    })
                ) || (item.jir.semantic() == Some(BodySemantic::PanicImpl)
                    && item.refs.is_empty())
                    || matches!(
                        item.jir.semantic(),
                        Some(BodySemantic::Standard(op)) if op.is_native_rc_or_weak()
                    );
                if !known_non_forging {
                    idx.world_opaque = true;
                    return idx;
                }
                continue;
            };
            let types = &interns.types;
            let live_blocks = live_blocks_with_const_switches(
                func,
                table,
                interns,
                func_returns_never(func, types),
                !has_custom_panic_hook,
            );
            for (bi, block) in func.blocks.iter().enumerate() {
                if !live_blocks[bi] {
                    continue;
                }
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Cast { kind, v, from, to } => match kind {
                            CastKind::PointerCoercion => {
                                let mut acc = DynUnsizeAcc {
                                    unsize_edges: &mut unsize_edges,
                                    dyn_ty_upcast_edges: &mut dyn_ty_upcast_edges,
                                    upcast_edges: &mut upcast_principals,
                                    opaque_unsize_principals: &mut opaque_unsize_principals,
                                };
                                if !collect_dyn_unsize_edges(types, *from, *to, &mut acc, 0) {
                                    collect_dyn_principals_in_ty(
                                        types,
                                        *to,
                                        &mut opaque_unsize_principals,
                                    );
                                }
                            }
                            CastKind::DynUpcast { slot } => {
                                if let (Some((ft, fd)), Some((tt, td))) = (
                                    direct_dyn_ty_and_principal(types, *from),
                                    direct_dyn_ty_and_principal(types, *to),
                                ) {
                                    if slot.is_none() && fd != td {
                                        idx.primary_subtraits.entry(td).or_default().insert(fd);
                                    }
                                    if ft != tt || fd != td {
                                        dyn_ty_upcast_edges.insert(((ft, fd), (tt, td)));
                                    }
                                } else if slot.is_none() {
                                    match (
                                        extract_sole_dyn_principal(types, *from),
                                        extract_sole_dyn_principal(types, *to),
                                    ) {
                                        (Some(from_p), Some(to_p)) if from_p != to_p => {
                                            idx.primary_subtraits
                                                .entry(to_p)
                                                .or_default()
                                                .insert(from_p);
                                            opaque_unsize_principals.insert(to_p);
                                        }
                                        (Some(_), Some(_)) => {}
                                        _ => {
                                            collect_dyn_principals_in_ty(
                                                types,
                                                *to,
                                                &mut idx.opaque_principals,
                                            );
                                        }
                                    }
                                } else {
                                    collect_dyn_principals_in_ty(
                                        types,
                                        *to,
                                        &mut opaque_unsize_principals,
                                    );
                                }
                            }
                            CastKind::Transmute => {
                                let fp = direct_dyn_ty_and_principal(types, *from).map(|(_, d)| d);
                                let tp = direct_dyn_ty_and_principal(types, *to).map(|(_, d)| d);
                                let harmless = is_harmless_dyn_cast(
                                    item,
                                    func,
                                    interns,
                                    heap.std_crate_ids(),
                                    Some(*v),
                                    op.result,
                                    kind,
                                    *from,
                                    *to,
                                );
                                if !harmless && (tp.is_none() || fp != tp) {
                                    collect_dyn_principals_in_ty(
                                        types,
                                        *from,
                                        &mut idx.opaque_principals,
                                    );
                                    collect_dyn_principals_in_ty(
                                        types,
                                        *to,
                                        &mut idx.opaque_principals,
                                    );
                                }
                            }
                            CastKind::PointerWithExposedProvenance => {
                                let fp = direct_dyn_ty_and_principal(types, *from).map(|(_, d)| d);
                                let tp = direct_dyn_ty_and_principal(types, *to).map(|(_, d)| d);
                                if tp.is_none() || fp != tp {
                                    collect_dyn_principals_in_ty(
                                        types,
                                        *from,
                                        &mut idx.opaque_principals,
                                    );
                                    collect_dyn_principals_in_ty(
                                        types,
                                        *to,
                                        &mut idx.opaque_principals,
                                    );
                                }
                            }
                            CastKind::PtrToPtr => {
                                let fp = direct_dyn_ty_and_principal(types, *from).map(|(_, d)| d);
                                let tp = direct_dyn_ty_and_principal(types, *to).map(|(_, d)| d);
                                let is_auth_any_downcast = fp.is_some_and(|d| {
                                    discovery.authenticated_any_principals.contains(&d)
                                }) && tp.is_none();
                                let harmless = is_harmless_dyn_cast(
                                    item,
                                    func,
                                    interns,
                                    heap.std_crate_ids(),
                                    Some(*v),
                                    op.result,
                                    kind,
                                    *from,
                                    *to,
                                );
                                if !is_auth_any_downcast && !harmless && (tp.is_none() || fp != tp)
                                {
                                    collect_dyn_principals_in_ty(
                                        types,
                                        *from,
                                        &mut idx.opaque_principals,
                                    );
                                    collect_dyn_principals_in_ty(
                                        types,
                                        *to,
                                        &mut idx.opaque_principals,
                                    );
                                }
                            }
                            CastKind::Subtype
                            | CastKind::IntToInt
                            | CastKind::FloatToInt
                            | CastKind::FloatToFloat
                            | CastKind::IntToFloat
                            | CastKind::PointerExposeProvenance
                            | CastKind::FnPtrToPtr => {}
                        },
                        OpKind::Const(tree) => {
                            scan_const_tree_dyn_facts(
                                types,
                                interns,
                                tree,
                                op.result.and_then(|r| func.ty(r)),
                                &mut unsize_edges,
                                &mut opaque_unsize_principals,
                                &mut const_fail_closed,
                            );
                        }
                        OpKind::Host { payload, args } => {
                            if !host_payload_cannot_forge_dyn_local(interns, payload) {
                                for ty in args
                                    .iter()
                                    .filter_map(|v| func.ty(*v))
                                    .chain(op.result.and_then(|r| func.ty(r)))
                                {
                                    collect_dyn_principals_in_ty(
                                        types,
                                        ty,
                                        &mut idx.opaque_principals,
                                    );
                                }
                            }
                        }
                        OpKind::Call {
                            semantic: CallSemantic::Host(payload),
                            args,
                            ..
                        } if !host_payload_cannot_forge_dyn_local(interns, payload) => {
                            for ty in args
                                .iter()
                                .filter_map(|v| func.ty(*v))
                                .chain(op.result.and_then(|r| func.ty(r)))
                            {
                                collect_dyn_principals_in_ty(types, ty, &mut idx.opaque_principals);
                            }
                        }
                        OpKind::NativeRc(rc) => {
                            if matches!(
                                rc.action,
                                mires_jir_ssa::repr::NativeRcAction::FromRaw { .. }
                                    | mires_jir_ssa::repr::NativeRcAction::WeakFromRaw { .. }
                            ) {
                                rc.for_each_type(|ty| {
                                    collect_dyn_principals_in_ty(
                                        types,
                                        ty,
                                        &mut idx.opaque_principals,
                                    );
                                });
                                if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                                    collect_dyn_principals_in_ty(
                                        types,
                                        res_ty,
                                        &mut idx.opaque_principals,
                                    );
                                }
                            }
                        }
                        OpKind::NativeVec(nv) => {
                            if matches!(
                                nv.action,
                                mires_jir_ssa::repr::NativeVecAction::FromRawParts { .. }
                            ) {
                                nv.for_each_type(|ty| {
                                    collect_dyn_principals_in_ty(
                                        types,
                                        ty,
                                        &mut idx.opaque_principals,
                                    );
                                });
                                if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                                    collect_dyn_principals_in_ty(
                                        types,
                                        res_ty,
                                        &mut idx.opaque_principals,
                                    );
                                }
                            }
                        }
                        OpKind::Copy(_)
                        | OpKind::Move(_)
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
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => {}
                    }
                }
            }
        }

        // Build per-monomorphized `by_dyn_ty` index when all live vtables for a principal are
        // accounted for by non-opaque unsize edges (falling back to `by_principal` otherwise).
        if !const_fail_closed {
            let mut dyn_ty_sets: BTreeMap<TypeId, BTreeSet<JsName>> = BTreeMap::new();
            let mut accounted_by_principal: BTreeMap<DefinitionId, BTreeSet<TypeId>> =
                BTreeMap::new();
            for &(dyn_ty, def, concrete) in &unsize_edges {
                accounted_by_principal
                    .entry(def)
                    .or_default()
                    .insert(concrete);
                if let Some(entries) = vtable_concretes.get(&def) {
                    for (vt_c, vt_peeled, vt_name) in entries {
                        let c_matches = *vt_c == concrete
                            || *vt_peeled == concrete
                            || table
                                .get(vt_name)
                                .and_then(|i| i.jir.interns())
                                .is_some_and(|vi| {
                                    let pc = vi.types.peeled(concrete);
                                    pc == *vt_c || pc == *vt_peeled
                                });
                        if c_matches {
                            dyn_ty_sets
                                .entry(dyn_ty)
                                .or_default()
                                .insert(vt_name.clone());
                            accounted_by_principal.entry(def).or_default().insert(*vt_c);
                            accounted_by_principal
                                .entry(def)
                                .or_default()
                                .insert(*vt_peeled);
                        }
                    }
                }
            }
            // Close `dyn_ty_sets` forward along `dyn_ty_upcast_edges` (`from_ty -> to_ty`).
            loop {
                let mut changed = false;
                for &((from_ty, _), (to_ty, _)) in &dyn_ty_upcast_edges {
                    if let Some(from_set) = dyn_ty_sets.get(&from_ty).cloned() {
                        let dst = dyn_ty_sets.entry(to_ty).or_default();
                        for vt_name in from_set {
                            if dst.insert(vt_name) {
                                changed = true;
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            for (&principal, entries) in &vtable_concretes {
                if idx.opaque_principals.contains(&principal)
                    || opaque_unsize_principals.contains(&principal)
                    || idx.primary_subtraits.contains_key(&principal)
                {
                    continue;
                }
                let all_accounted = accounted_by_principal.get(&principal).is_some_and(|set| {
                    entries
                        .iter()
                        .all(|(c, pc, _)| set.contains(c) || set.contains(pc))
                });
                if all_accounted {
                    idx.exact_dyn_ty_principals.insert(principal);
                }
            }
            for (dyn_ty, vt_set) in dyn_ty_sets {
                idx.by_dyn_ty.insert(dyn_ty, vt_set.into_iter().collect());
            }
        }
        idx
    }
}

impl CellVtableIndex {
    /// Resolves the closed-world set of reachable vtables for a `TypeKind::Dynamic` type (using
    /// per-monomorphized `by_dyn_ty` narrowing when every vtable for that principal is accounted
    /// for, otherwise falling back to `by_principal` across the principal and transitive
    /// primary-supertrait subtraits). Returns `None` if opaque.
    fn resolve_vtables<'a>(
        &'a self,
        caller_types: &TypeTable,
        dyn_ty: TypeId,
    ) -> Option<Vec<&'a JsName>> {
        if self.world_opaque {
            return None;
        }
        let peeled = caller_types.peeled(dyn_ty);
        let TypeKind::Dynamic {
            principal: Some(principal_key),
            ..
        } = caller_types.get(peeled)?.kind
        else {
            return None;
        };
        let principal = principal_key.def;
        let mut principals = BTreeSet::new();
        let mut work = vec![principal];
        while let Some(p) = work.pop() {
            if !principals.insert(p) {
                continue;
            }
            if self.opaque_principals.contains(&p) {
                return None;
            }
            if let Some(subs) = self.primary_subtraits.get(&p) {
                for &sub in subs {
                    work.push(sub);
                }
            }
        }
        if self.exact_dyn_ty_principals.contains(&principal) {
            if let Some(vts) = self.by_dyn_ty.get(&peeled) {
                return Some(vts.iter().collect());
            }
            // No reachable unsize edge constructs this exact monomorphized `dyn_ty` (and every
            // live vtable for `principal` is accounted for by other `dyn_ty`s).
            return Some(Vec::new());
        }
        let mut vts: Vec<&'a JsName> = Vec::new();
        for p in principals {
            if let Some(vt_names) = self.by_principal.get(&p) {
                vts.extend(vt_names.iter());
            }
        }
        Some(vts)
    }

    /// Resolves `RCallee::Virtual { slot, receiver }` to the complete set of reachable target
    /// method link names across all live vtables implementing `receiver`'s trait object.
    /// Returns `None` if opaque.
    fn resolve_targets<'a>(
        &self,
        table: &'a BTreeMap<JsName, LinkItem>,
        caller_types: &TypeTable,
        slot: u32,
        receiver: TypeId,
    ) -> Option<Vec<&'a str>> {
        let vt_names = self.resolve_vtables(caller_types, receiver)?;
        let mut targets: Vec<&'a str> = Vec::new();
        for vt_name in vt_names {
            let vt_item = table.get(vt_name)?;
            let vt_body = vt_item.jir.body()?.as_vtable()?;
            let vt_interns = vt_item.jir.interns()?;
            match vt_body.method_at_slot(slot)? {
                VtableMethod::Method(m) => {
                    let link = vt_interns.str(m.link_name)?;
                    targets.push(link);
                }
                VtableMethod::Vacant => {}
                VtableMethod::TraitVPtr(_) => return None,
            }
        }
        Some(targets)
    }

    /// Resolves `DropGlue::Dynamic` or `NativeRcDrop` on `dyn_ty` to the complete set of reachable
    /// concrete `drop_in_place` link names across all live vtables for `dyn_ty` (skipping vtables
    /// whose `drop_in_place` is `None`). Fails closed (`None`) if opaque or any vtable/link name
    /// cannot be resolved.
    fn resolve_drop_targets<'a>(
        &self,
        table: &'a BTreeMap<JsName, LinkItem>,
        caller_types: &TypeTable,
        dyn_ty: TypeId,
    ) -> Option<Vec<&'a str>> {
        let vt_names = self.resolve_vtables(caller_types, dyn_ty)?;
        let mut targets: Vec<&'a str> = Vec::new();
        for vt_name in vt_names {
            let vt_item = table.get(vt_name)?;
            let vt_body = vt_item.jir.body()?.as_vtable()?;
            let vt_interns = vt_item.jir.interns()?;
            if let Some(drop_ref) = &vt_body.drop_in_place {
                let link = vt_interns.str(drop_ref.link_name)?;
                targets.push(link);
            }
        }
        Some(targets)
    }
}

/// Extracts the `TypeKind::Dynamic` `TypeId` dropped by an `OpKind::Drop { root, path, glue: DropGlue::Dynamic }`.
fn extract_dropped_dyn_ty(
    func: &Func,
    types: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> Option<TypeId> {
    let mut cur = root_ty_of(func, root)?;
    for proj in path {
        cur = step_proj_ty(types, cur, proj)?;
    }
    direct_dyn_ty_and_principal(types, cur).map(|(dt, _)| dt)
}

/// Canonical ABI identity for [`FnPtrKey`].
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum CanonicalSigAbi {
    Rust,
    RustCall { spread_arity: Option<u16> },
    C,
    Other(String),
}

/// Canonical identity of a `TypeKind::FnPtr` across higher-ranked vs erased-region `TypeId`s.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum FnPtrKey {
    Sig {
        abi: CanonicalSigAbi,
        inputs: Vec<TypeId>,
        output: TypeId,
    },
    /// Fallback when `Interns::sig` lacks a descriptor (e.g. synthetic unit-test fixtures).
    TypeId(TypeId),
}

fn fn_ptr_key_of(types: &TypeTable, interns: &Interns, ty: TypeId) -> Option<FnPtrKey> {
    let peeled = types.peeled(ty);
    let TypeKind::FnPtr { sig } = types.get(peeled)?.kind else {
        return None;
    };
    let Some(desc) = interns.sig(sig) else {
        return Some(FnPtrKey::TypeId(peeled));
    };
    let abi = match desc.abi {
        mires_object::jir::types::SigAbi::Rust => CanonicalSigAbi::Rust,
        mires_object::jir::types::SigAbi::RustCall { spread_arity } => {
            CanonicalSigAbi::RustCall { spread_arity }
        }
        mires_object::jir::types::SigAbi::C => CanonicalSigAbi::C,
        mires_object::jir::types::SigAbi::Other(s) => {
            let Some(name) = interns.str(s) else {
                return Some(FnPtrKey::TypeId(peeled));
            };
            CanonicalSigAbi::Other(name.to_owned())
        }
    };
    Some(FnPtrKey::Sig {
        abi,
        inputs: desc.inputs.clone(),
        output: desc.output,
    })
}

fn collect_fn_ptrs_in_ty(
    types: &TypeTable,
    interns: &Interns,
    root_ty: TypeId,
    out: &mut BTreeSet<FnPtrKey>,
) {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        if let Some(key) = fn_ptr_key_of(types, interns, ty) {
            out.insert(key);
        }
        let Some(desc) = types.get(ty) else {
            continue;
        };
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        match &desc.kind {
            TypeKind::FnPtr { sig } => {
                if let Some(sdesc) = interns.sig(*sig) {
                    stack.extend(sdesc.inputs.iter().copied());
                    stack.push(sdesc.output);
                }
            }
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        stack.extend(fields.iter().map(|f| f.ty));
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            TypeKind::Dynamic { .. }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
}

fn single_non_zst_union_field(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let TypeKind::Adt {
        kind: AdtKind::Union { fields, .. },
        ..
    } = &types.get(ty)?.kind
    else {
        return None;
    };
    let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
    let first = non_zst.next()?;
    if non_zst.next().is_some() {
        return None;
    }
    Some(first.ty)
}

fn unwrap_maybe_uninit_plain(types: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..8 {
        let Some(desc) = types.get(ty) else {
            break;
        };
        if let Some(tf) = desc.js.transparent {
            if tf.ty == ty {
                break;
            }
            ty = tf.ty;
            continue;
        }
        if let Some(inner) = single_non_zst_union_field(types, ty) {
            if inner == ty {
                break;
            }
            ty = inner;
            continue;
        }
        let peeled = types.peeled(ty);
        if peeled == ty {
            break;
        }
        ty = peeled;
    }
    ty
}

fn unwrap_seq_and_maybe_uninit_plain(types: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..4 {
        let unwrapped = unwrap_maybe_uninit_plain(types, ty);
        match types.get(unwrapped).map(|d| &d.kind) {
            Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => {
                ty = *e;
            }
            _ => return unwrapped,
        }
    }
    unwrap_maybe_uninit_plain(types, ty)
}

fn ptr_pointee_unpeeled_fn_ptr(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = types.peeled(ty);
    match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            Some(*pointee)
        }
        _ => None,
    }
}

/// Returns `true` iff `root` is computed purely from compile-time `ConstTree::Scalar` literals
/// and/or slice/`str` lengths (`UnaryOp::PtrMetadata` on `str`/`[T]` pointers/refs, or
/// `StandardOperation::StrLen`) via copies, moves, integer casts, and integer ops — carrying zero
/// pointer provenance (e.g. `NonNull::dangling()` alignment constants or
/// `core::fmt::Arguments::from_str`'s `(s.len() << 1) | 1` tagged pointer).
pub(super) fn is_provenance_free_int(func: &Func, types: &TypeTable, root: ValueId) -> bool {
    let mut def_op: HashMap<ValueId, &mires_jir_ssa::repr::OpKind> = HashMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                def_op.insert(res, &op.kind);
            }
        }
    }
    let mut stack = vec![root];
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut steps = 0usize;
    while let Some(v) = stack.pop() {
        if !seen.insert(v) {
            continue;
        }
        steps += 1;
        if steps > 24 {
            return false;
        }
        let Some(kind) = def_op.get(&v) else {
            return false;
        };
        match kind {
            OpKind::Const(ConstTree::Scalar { .. }) => {}
            OpKind::Const(ConstTree::Variant { fields, .. }) if fields.is_empty() => {}
            OpKind::Const(ConstTree::Aggregate(fields)) if fields.len() == 1 => {
                // Transparent wrapper around a provenance-free scalar or fieldless enum constant
                // (e.g. `core::mem::Alignment(AlignmentEnum::_Align1Shl2)`).
                match &fields[0] {
                    ConstTree::Scalar { .. } => {}
                    ConstTree::Variant { fields: vf, .. } if vf.is_empty() => {}
                    ConstTree::Unit
                    | ConstTree::Str(_)
                    | ConstTree::Aggregate(_)
                    | ConstTree::Variant { .. }
                    | ConstTree::Reference(_)
                    | ConstTree::Slice(_)
                    | ConstTree::Global { .. }
                    | ConstTree::Address(_)
                    | ConstTree::Dyn { .. }
                    | ConstTree::SliceAddress { .. }
                    | ConstTree::StaticField { .. }
                    | ConstTree::StaticSlice { .. }
                    | ConstTree::ConstSlot { .. } => return false,
                }
            }
            OpKind::Aggregate { ty, fields, .. }
                if fields.len() == 1
                    && types.get(*ty).is_some_and(|d| d.js.transparent.is_some()) =>
            {
                stack.push(fields[0]);
            }
            OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::StrLen),
                ..
            } => {}
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: ptr_v,
                ..
            } => {
                // Slice / `str` metadata is a plain `usize` length with zero pointer provenance.
                let is_seq_meta = func.ty(*ptr_v).is_some_and(|t| {
                    matches!(
                        types.get(peel_pattern_ty(types, t)).map(|d| &d.kind),
                        Some(
                            TypeKind::Reference { pointee, .. }
                                | TypeKind::RawPointer { pointee, .. }
                        ) if matches!(
                            types.get(types.peeled(*pointee)).map(|d| &d.kind),
                            Some(TypeKind::Str | TypeKind::Slice(_))
                        )
                    )
                });
                if !is_seq_meta {
                    return false;
                }
            }
            OpKind::Copy(s)
            | OpKind::Move(s)
            | OpKind::Cast {
                kind: CastKind::IntToInt | CastKind::Subtype,
                v: s,
                ..
            }
            | OpKind::Unary {
                op: UnaryOp::Not | UnaryOp::Neg,
                v: s,
                ..
            } => stack.push(*s),
            OpKind::Binary {
                op:
                    BinaryOp::Add
                    | BinaryOp::AddUnchecked
                    | BinaryOp::Sub
                    | BinaryOp::SubUnchecked
                    | BinaryOp::Mul
                    | BinaryOp::MulUnchecked
                    | BinaryOp::Div
                    | BinaryOp::Rem
                    | BinaryOp::BitXor
                    | BinaryOp::BitAnd
                    | BinaryOp::BitOr
                    | BinaryOp::Shl
                    | BinaryOp::ShlUnchecked
                    | BinaryOp::Shr
                    | BinaryOp::ShrUnchecked,
                l,
                r,
                ty,
            } if matches!(
                types.get(peel_pattern_ty(types, *ty)).map(|d| &d.kind),
                Some(TypeKind::Integer { .. })
            ) =>
            {
                stack.push(*l);
                stack.push(*r);
            }
            OpKind::Binary { .. }
            | OpKind::Const(_)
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
            | OpKind::VtableEq { .. } => return false,
        }
    }
    true
}

fn is_same_pointee_fn_ptr_cast(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let uf = unwrap_maybe_uninit_plain(types, from);
    let ut = unwrap_maybe_uninit_plain(types, to);
    let (Some(a), Some(b)) = (
        ptr_pointee_unpeeled_fn_ptr(types, uf),
        ptr_pointee_unpeeled_fn_ptr(types, ut),
    ) else {
        return false;
    };
    let ea = unwrap_seq_and_maybe_uninit_plain(types, a);
    let eb = unwrap_seq_and_maybe_uninit_plain(types, b);
    types.peeled(ea) == types.peeled(eb)
}

fn is_alloc_u8_fn_ptr_cast(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let uf = unwrap_maybe_uninit_plain(types, from);
    let ut = unwrap_maybe_uninit_plain(types, to);
    let (Some(a), Some(b)) = (
        ptr_pointee_unpeeled_fn_ptr(types, uf),
        ptr_pointee_unpeeled_fn_ptr(types, ut),
    ) else {
        return false;
    };
    let ea = unwrap_seq_and_maybe_uninit_plain(types, a);
    let eb = unwrap_seq_and_maybe_uninit_plain(types, b);
    types.byte_element(types.peeled(ea)) || types.byte_element(types.peeled(eb))
}

fn is_identity_or_maybe_uninit_fn_ptr_transmute(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> bool {
    let uf = unwrap_maybe_uninit_plain(types, from);
    let ut = unwrap_maybe_uninit_plain(types, to);
    let elem_eq = |a: TypeId, b: TypeId| -> bool {
        if is_same_pointee_fn_ptr_cast(types, a, b) {
            return true;
        }
        let ua = unwrap_maybe_uninit_plain(types, a);
        let ub = unwrap_maybe_uninit_plain(types, b);
        ua == ub
            && !matches!(
                types.get(ua).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            )
    };
    if elem_eq(uf, ut) {
        return true;
    }
    match (
        types.get(uf).map(|d| &d.kind),
        types.get(ut).map(|d| &d.kind),
    ) {
        (
            Some(TypeKind::Array {
                element: fa,
                length: fl,
            }),
            Some(TypeKind::Array {
                element: ta,
                length: tl,
            }),
        ) if fl == tl => elem_eq(*fa, *ta),
        (
            Some(TypeKind::Array {
                element: fa,
                length: 1,
            }),
            _,
        ) => elem_eq(*fa, ut),
        (
            _,
            Some(TypeKind::Array {
                element: ta,
                length: 1,
            }),
        ) => elem_eq(uf, *ta),
        _ => false,
    }
}

fn is_alloc_backing_fn_ptr_item(item: &LinkItem, interns: &Interns) -> bool {
    if matches!(
        item.jir.semantic(),
        Some(BodySemantic::Standard(
            StandardOperation::BoxNew
                | StandardOperation::TypedAlloc
                | StandardOperation::TypedRealloc
                | StandardOperation::TypedDealloc
        ))
    ) {
        return true;
    }
    let (_, path) = crate::lower::semantic_ops::item_origin_info(item, interns);
    if path.contains("zeroed") {
        return false;
    }
    path.starts_with("alloc::raw_vec::")
        || path.starts_with("alloc::alloc::")
        || path.starts_with("std::raw_vec::")
        || path.starts_with("std::alloc::")
        || path.contains(" as alloc::alloc::ManagedAlloc")
        || path.contains(" as std::alloc::ManagedAlloc")
}

fn record_subtype_fn_ptr_edges(
    types: &TypeTable,
    interns: &Interns,
    from: TypeId,
    to: TypeId,
    subtype_edges: &mut BTreeMap<FnPtrKey, BTreeSet<FnPtrKey>>,
    opaque_keys: &mut BTreeSet<FnPtrKey>,
    depth: u8,
) {
    let fp = types.peeled(from);
    let tp = types.peeled(to);
    if fp == tp {
        return;
    }
    if depth >= 8 {
        collect_fn_ptrs_in_ty(types, interns, to, opaque_keys);
        return;
    }
    if let (Some(fk), Some(tk)) = (
        fn_ptr_key_of(types, interns, fp),
        fn_ptr_key_of(types, interns, tp),
    ) {
        if fk != tk {
            subtype_edges.entry(fk).or_default().insert(tk);
        }
        return;
    }
    match (
        types.get(fp).map(|d| &d.kind),
        types.get(tp).map(|d| &d.kind),
    ) {
        (
            Some(TypeKind::Reference {
                pointee: fa,
                mutable: fm,
            }),
            Some(TypeKind::Reference {
                pointee: ta,
                mutable: tm,
            }),
        ) if fm == tm => {
            record_subtype_fn_ptr_edges(
                types,
                interns,
                *fa,
                *ta,
                subtype_edges,
                opaque_keys,
                depth + 1,
            );
        }
        (
            Some(TypeKind::RawPointer {
                pointee: fa,
                mutable: fm,
            }),
            Some(TypeKind::RawPointer {
                pointee: ta,
                mutable: tm,
            }),
        ) if fm == tm => {
            record_subtype_fn_ptr_edges(
                types,
                interns,
                *fa,
                *ta,
                subtype_edges,
                opaque_keys,
                depth + 1,
            );
        }
        (Some(TypeKind::Slice(fa)), Some(TypeKind::Slice(ta))) => {
            record_subtype_fn_ptr_edges(
                types,
                interns,
                *fa,
                *ta,
                subtype_edges,
                opaque_keys,
                depth + 1,
            );
        }
        (
            Some(TypeKind::Array {
                element: fa,
                length: fl,
            }),
            Some(TypeKind::Array {
                element: ta,
                length: tl,
            }),
        ) if fl == tl => {
            record_subtype_fn_ptr_edges(
                types,
                interns,
                *fa,
                *ta,
                subtype_edges,
                opaque_keys,
                depth + 1,
            );
        }
        (Some(TypeKind::Tuple(fs)), Some(TypeKind::Tuple(ts))) if fs.len() == ts.len() => {
            for (&fa, &ta) in fs.iter().zip(ts.iter()) {
                record_subtype_fn_ptr_edges(
                    types,
                    interns,
                    fa,
                    ta,
                    subtype_edges,
                    opaque_keys,
                    depth + 1,
                );
            }
        }
        (
            Some(TypeKind::Adt {
                def: fd,
                args: fargs,
                kind: fk,
                ..
            }),
            Some(TypeKind::Adt {
                def: td,
                args: targs,
                kind: tk,
                ..
            }),
        ) if fd == td && fargs.len() == targs.len() => {
            for (&fa, &ta) in fargs.iter().zip(targs.iter()) {
                record_subtype_fn_ptr_edges(
                    types,
                    interns,
                    fa,
                    ta,
                    subtype_edges,
                    opaque_keys,
                    depth + 1,
                );
            }
            match (fk, tk) {
                (
                    AdtKind::Struct { fields: ff, .. } | AdtKind::Union { fields: ff, .. },
                    AdtKind::Struct { fields: tf, .. } | AdtKind::Union { fields: tf, .. },
                ) if ff.len() == tf.len() => {
                    for (fa, ta) in ff.iter().zip(tf.iter()) {
                        record_subtype_fn_ptr_edges(
                            types,
                            interns,
                            fa.ty,
                            ta.ty,
                            subtype_edges,
                            opaque_keys,
                            depth + 1,
                        );
                    }
                }
                (AdtKind::Enum { variants: fv, .. }, AdtKind::Enum { variants: tv, .. })
                    if fv.len() == tv.len() =>
                {
                    for (fa, ta) in fv.iter().zip(tv.iter()) {
                        if fa.fields.len() != ta.fields.len() {
                            collect_fn_ptrs_in_ty(types, interns, to, opaque_keys);
                            return;
                        }
                        for (ff, tf) in fa.fields.iter().zip(ta.fields.iter()) {
                            record_subtype_fn_ptr_edges(
                                types,
                                interns,
                                ff.ty,
                                tf.ty,
                                subtype_edges,
                                opaque_keys,
                                depth + 1,
                            );
                        }
                    }
                }
                _ => collect_fn_ptrs_in_ty(types, interns, to, opaque_keys),
            }
        }
        _ => collect_fn_ptrs_in_ty(types, interns, to, opaque_keys),
    }
}

fn walk_static_path_ty<'a>(
    mut cur: TypeId,
    st_interns: &Interns,
    path: impl IntoIterator<Item = &'a StaticStep>,
    path_interns: &Interns,
) -> Option<TypeId> {
    let st_types = &st_interns.types;
    for step in path {
        let peeled = st_types.peeled(cur);
        match step {
            StaticStep::Field(field_name) => {
                let wanted = path_interns.str(*field_name)?;
                let lookup = |ty: TypeId| -> Option<TypeId> {
                    let desc = st_types.get(ty)?;
                    let fields = match &desc.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Struct { fields, .. },
                            ..
                        } => fields.as_slice(),
                        TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        } if variants.len() == 1 => variants.iter().next()?.fields.as_slice(),
                        TypeKind::Adt {
                            kind: AdtKind::Union { fields, .. },
                            ..
                        } if single_non_zst_union_field(st_types, ty).is_some() => {
                            fields.as_slice()
                        }
                        TypeKind::Adt { .. }
                        | TypeKind::Bool
                        | TypeKind::Char
                        | TypeKind::Integer { .. }
                        | TypeKind::Float(_)
                        | TypeKind::Str
                        | TypeKind::Never
                        | TypeKind::Tuple(_)
                        | TypeKind::Array { .. }
                        | TypeKind::Slice(_)
                        | TypeKind::Reference { .. }
                        | TypeKind::RawPointer { .. }
                        | TypeKind::Pattern(_)
                        | TypeKind::Opaque
                        | TypeKind::FnDef { .. }
                        | TypeKind::FnPtr { .. }
                        | TypeKind::Dynamic { .. }
                        | TypeKind::Closure { .. }
                        | TypeKind::Coroutine(_)
                        | TypeKind::CoroutineClosure { .. }
                        | TypeKind::Foreign(_) => return None,
                    };
                    fields.iter().find_map(|f| {
                        let fname = match f.key {
                            FieldKey::Name(id) => st_interns.str(id).map(str::to_owned),
                            FieldKey::Index(i) => Some(format!("_{i}")),
                            FieldKey::Transparent => None,
                        };
                        (fname.as_deref() == Some(wanted)).then_some(f.ty)
                    })
                };
                cur = lookup(cur).or_else(|| (peeled != cur).then(|| lookup(peeled)).flatten())?;
            }
            StaticStep::Index(idx) => {
                let desc = st_types.get(peeled)?;
                cur = match &desc.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => *element,
                    TypeKind::Tuple(elems) => *elems.get(*idx as usize)?,
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Str
                    | TypeKind::Never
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
                    | TypeKind::Foreign(_) => return None,
                };
            }
        }
    }
    Some(cur)
}

/// Closed-world `FnPtr` target index resolving `RCallee::Indirect { function, signature }` calls
/// (such as `LocalKey::with`'s `(self.inner)(None)`, `__LazyLocalStorage` / `OnceLock` init
/// functions, and `Option<fn(...)>` callbacks) to their exact closed-world target set during
/// `cell_form` interprocedural effect propagation and borrow-overlap checking.
///
/// Defaults to fail-closed (`world_opaque: true`) so any caller that skips closed-world indexing
/// treats indirect calls as opaque.
pub(super) struct CellFnPtrIndex {
    world_opaque: bool,
    targets: BTreeMap<FnPtrKey, BTreeSet<JsName>>,
    opaque_keys: BTreeSet<FnPtrKey>,
}

impl Default for CellFnPtrIndex {
    fn default() -> Self {
        Self {
            world_opaque: true,
            targets: BTreeMap::new(),
            opaque_keys: BTreeSet::new(),
        }
    }
}

struct CellFnPtrConstScanner<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    reachable: &'a BTreeSet<JsName>,
    existing_bodies: &'a BTreeMap<JsName, NativeBody>,
    types: &'a TypeTable,
    interns: &'a Interns,
    out: &'a mut CellFnPtrIndex,
}

impl CellFnPtrConstScanner<'_> {
    fn audited_static_body(&self, stat: StaticRef) -> Option<(&StaticBody, &Interns)> {
        let stat_name = self.interns.str(stat.link_name)?;
        if !self.reachable.contains(stat_name) || self.existing_bodies.contains_key(stat_name) {
            return None;
        }
        let item = self.table.get(stat_name)?;
        if item.linkage.is_exported() || item.linkage.is_root() {
            return None;
        }
        let interns = item.jir.interns()?;
        let st = item.jir.body()?.as_static()?;
        Some((st, interns))
    }

    fn static_ptr_matches(
        &self,
        peeled_ptr_ty: TypeId,
        target_ty: TypeId,
        st_interns: &Interns,
    ) -> bool {
        let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
            self.types.get(peeled_ptr_ty).map(|d| &d.kind)
        else {
            return false;
        };
        let pt_unwrapped = unwrap_maybe_uninit_plain(self.types, *pointee);
        let st_unwrapped = unwrap_maybe_uninit_plain(&st_interns.types, target_ty);
        if pt_unwrapped == st_unwrapped {
            return true;
        }
        matches!(
            st_interns.types.get(st_unwrapped).map(|d| &d.kind),
            Some(TypeKind::Array { element, .. })
                if pt_unwrapped == unwrap_maybe_uninit_plain(&st_interns.types, *element)
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive type-directed ConstTree scanner collecting FnPtr targets and failing closed on unrecognized slots"
    )]
    fn scan(&mut self, root_tree: &ConstTree, root_ty: TypeId) {
        let mut work: Vec<(&ConstTree, TypeId, u8)> = vec![(root_tree, root_ty, 0)];
        while let Some((tree, ty, depth)) = work.pop() {
            if depth >= 16 {
                collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.opaque_keys);
                continue;
            }
            let unpeeled_kind = self.types.get(ty).map(|d| &d.kind);
            if matches!(
                unpeeled_kind,
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            ) {
                if matches!(tree, ConstTree::Unit)
                    || matches!(tree, ConstTree::Aggregate(fields) if fields.is_empty())
                {
                    continue;
                }
                if let ConstTree::Aggregate(fields) = tree {
                    if fields.len() == 1 {
                        if let Some(inner_ty) = single_non_zst_union_field(self.types, ty) {
                            work.push((&fields[0], inner_ty, depth + 1));
                            continue;
                        }
                    }
                }
                collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.opaque_keys);
                continue;
            }
            match tree {
                ConstTree::Aggregate(fields) => {
                    if let Some(TypeKind::Adt {
                        kind:
                            AdtKind::Struct {
                                fields: sfields, ..
                            },
                        ..
                    }) = unpeeled_kind
                    {
                        if sfields.len() == fields.len() {
                            for (sub, fd) in fields.iter().zip(sfields) {
                                work.push((sub, fd.ty, depth + 1));
                            }
                            continue;
                        }
                    }
                }
                ConstTree::Variant { variant, fields } => {
                    if let Some(TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    }) = unpeeled_kind
                    {
                        if let Some(vdesc) = variants.get(*variant) {
                            if vdesc.fields.len() == fields.len() {
                                for (sub, fd) in fields.iter().zip(&vdesc.fields) {
                                    work.push((sub, fd.ty, depth + 1));
                                }
                                continue;
                            }
                        }
                    }
                }
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Reference(_)
                | ConstTree::Slice(_)
                | ConstTree::Global { .. }
                | ConstTree::Address(_)
                | ConstTree::Dyn { .. }
                | ConstTree::SliceAddress { .. }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. }
                | ConstTree::ConstSlot { .. } => {}
            }
            let peeled = self.types.peeled(ty);
            if let Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            }) = self.types.get(peeled).map(|d| &d.kind)
            {
                if matches!(tree, ConstTree::Unit)
                    || matches!(tree, ConstTree::Aggregate(fields) if fields.is_empty())
                {
                    continue;
                }
                if let ConstTree::Aggregate(fields) = tree {
                    if fields.len() == 1 {
                        if let Some(inner_ty) = single_non_zst_union_field(self.types, peeled) {
                            work.push((&fields[0], inner_ty, depth + 1));
                            continue;
                        }
                    }
                }
                collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.opaque_keys);
                continue;
            }
            if let Some(key) = fn_ptr_key_of(self.types, self.interns, peeled) {
                if let ConstTree::Global {
                    target: GlobalReference::Function(r),
                    offset: 0,
                } = tree
                {
                    if let Some(sym) = self.interns.str(r.link_name) {
                        self.out
                            .targets
                            .entry(key)
                            .or_default()
                            .insert(JsName::from(sym));
                        continue;
                    }
                }
                self.out.opaque_keys.insert(key);
                collect_fn_ptrs_in_ty(self.types, self.interns, peeled, &mut self.out.opaque_keys);
                continue;
            }
            match tree {
                ConstTree::Unit => {}
                ConstTree::Address(_) | ConstTree::Scalar { .. } => {
                    // `peeled` is already known not to be `TypeKind::FnPtr` (checked above).
                    // A bare compile-time provenance-less `Address`/`Scalar` stored in a raw
                    // pointer (e.g. `ptr::null()`, `NonNull::dangling()`, or
                    // `core::fmt::Arguments::from_str`'s tagged `(len << 1 | 1)`
                    // `NonNull<rt::Argument>`) has no backing JS allocation and cannot hold or
                    // forge a function pointer.
                    let harmless_raw_addr = matches!(
                        self.types.get(peeled).map(|d| &d.kind),
                        Some(TypeKind::RawPointer { pointee, .. })
                            if self
                                .types
                                .get(*pointee)
                                .is_some_and(|d| d.layout.is_sized())
                    ) || (matches!(tree, ConstTree::Address(_))
                        && matches!(
                            self.types.get(peeled).map(|d| &d.kind),
                            Some(TypeKind::Reference { pointee, .. }) if self.types.is_zst(*pointee)
                        ));
                    if !harmless_raw_addr {
                        collect_fn_ptrs_in_ty(
                            self.types,
                            self.interns,
                            ty,
                            &mut self.out.opaque_keys,
                        );
                    }
                }
                ConstTree::SliceAddress { length: 0, .. } => {
                    let slice_ptr = matches!(
                        self.types.get(peeled).map(|d| &d.kind),
                        Some(
                            TypeKind::Reference { pointee, .. }
                                | TypeKind::RawPointer { pointee, .. }
                        ) if matches!(
                            self.types.get(self.types.peeled(*pointee)).map(|d| &d.kind),
                            Some(TypeKind::Slice(_))
                        )
                    );
                    if !slice_ptr {
                        collect_fn_ptrs_in_ty(
                            self.types,
                            self.interns,
                            ty,
                            &mut self.out.opaque_keys,
                        );
                    }
                }
                ConstTree::Global {
                    target: GlobalReference::Static(stat),
                    offset: 0,
                } => {
                    let ok = self
                        .audited_static_body(*stat)
                        .is_some_and(|(st, st_interns)| {
                            self.static_ptr_matches(peeled, st.ty, st_interns)
                        });
                    if !ok {
                        collect_fn_ptrs_in_ty(
                            self.types,
                            self.interns,
                            ty,
                            &mut self.out.opaque_keys,
                        );
                    }
                }
                ConstTree::StaticField { target, path } => {
                    let ok = self
                        .audited_static_body(*target)
                        .is_some_and(|(st, st_interns)| {
                            let Some(field_ty) =
                                walk_static_path_ty(st.ty, st_interns, path.iter(), self.interns)
                            else {
                                return false;
                            };
                            self.static_ptr_matches(peeled, field_ty, st_interns)
                        });
                    if !ok {
                        collect_fn_ptrs_in_ty(
                            self.types,
                            self.interns,
                            ty,
                            &mut self.out.opaque_keys,
                        );
                    }
                }
                ConstTree::StaticSlice {
                    target,
                    path,
                    length,
                    ..
                } => {
                    let slice_elem_ty = match self.types.get(peeled).map(|d| &d.kind) {
                        Some(
                            TypeKind::Reference { pointee, .. }
                            | TypeKind::RawPointer { pointee, .. },
                        ) => match self.types.get(self.types.peeled(*pointee)).map(|d| &d.kind) {
                            Some(TypeKind::Slice(elem)) => Some(*elem),
                            _ => None,
                        },
                        _ => None,
                    };
                    if *length == 0 && slice_elem_ty.is_some() {
                        continue;
                    }
                    let ok = slice_elem_ty.is_some_and(|slice_elem| {
                        self.audited_static_body(*target)
                            .is_some_and(|(st, st_interns)| {
                                let Some(arr_ty) =
                                    walk_static_path_ty(st.ty, st_interns, path, self.interns)
                                else {
                                    return false;
                                };
                                let st_arr = unwrap_maybe_uninit_plain(&st_interns.types, arr_ty);
                                let Some(
                                    TypeKind::Array { element, .. } | TypeKind::Slice(element),
                                ) = st_interns.types.get(st_arr).map(|d| &d.kind)
                                else {
                                    return false;
                                };
                                unwrap_maybe_uninit_plain(self.types, slice_elem)
                                    == unwrap_maybe_uninit_plain(&st_interns.types, *element)
                            })
                    });
                    if !ok {
                        collect_fn_ptrs_in_ty(
                            self.types,
                            self.interns,
                            ty,
                            &mut self.out.opaque_keys,
                        );
                    }
                }
                ConstTree::Str(_) | ConstTree::SliceAddress { .. } | ConstTree::Global { .. } => {
                    collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.opaque_keys);
                }
                ConstTree::Aggregate(fields) => match self.types.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Adt {
                        kind:
                            AdtKind::Struct {
                                fields: sfields, ..
                            },
                        ..
                    }) if sfields.len() == fields.len() => {
                        for (sub, fd) in fields.iter().zip(sfields) {
                            work.push((sub, fd.ty, depth + 1));
                        }
                    }
                    Some(TypeKind::Tuple(elems)) if elems.len() == fields.len() => {
                        for (sub, &et) in fields.iter().zip(elems) {
                            work.push((sub, et, depth + 1));
                        }
                    }
                    Some(TypeKind::Array { element, .. }) => {
                        for sub in fields {
                            work.push((sub, *element, depth + 1));
                        }
                    }
                    _ => collect_fn_ptrs_in_ty(
                        self.types,
                        self.interns,
                        ty,
                        &mut self.out.opaque_keys,
                    ),
                },
                ConstTree::Variant { variant, fields } => {
                    if let Some(TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    }) = self.types.get(peeled).map(|d| &d.kind)
                    {
                        if let Some(vdesc) = variants.get(*variant) {
                            if vdesc.fields.len() == fields.len() {
                                for (sub, fd) in fields.iter().zip(&vdesc.fields) {
                                    work.push((sub, fd.ty, depth + 1));
                                }
                                continue;
                            }
                        }
                    }
                    collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.opaque_keys);
                }
                ConstTree::Slice(elems) => match self.types.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) => {
                        for sub in elems {
                            work.push((sub, *elem, depth + 1));
                        }
                    }
                    Some(
                        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                    ) => {
                        let elem =
                            match self.types.get(self.types.peeled(*pointee)).map(|d| &d.kind) {
                                Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                                _ => *pointee,
                            };
                        for sub in elems {
                            work.push((sub, elem, depth + 1));
                        }
                    }
                    _ => collect_fn_ptrs_in_ty(
                        self.types,
                        self.interns,
                        ty,
                        &mut self.out.opaque_keys,
                    ),
                },
                ConstTree::ConstSlot { elements, .. } => {
                    match self.types.get(peeled).map(|d| &d.kind) {
                        Some(
                            TypeKind::Reference { pointee, .. }
                            | TypeKind::RawPointer { pointee, .. },
                        ) => {
                            let elem = match self
                                .types
                                .get(self.types.peeled(*pointee))
                                .map(|d| &d.kind)
                            {
                                Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                                _ => *pointee,
                            };
                            for sub in elements {
                                work.push((sub, elem, depth + 1));
                            }
                        }
                        _ => collect_fn_ptrs_in_ty(
                            self.types,
                            self.interns,
                            ty,
                            &mut self.out.opaque_keys,
                        ),
                    }
                }
                ConstTree::Reference(inner) => match self.types.get(peeled).map(|d| &d.kind) {
                    Some(
                        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                    ) => {
                        work.push((inner, *pointee, depth + 1));
                    }
                    _ => collect_fn_ptrs_in_ty(
                        self.types,
                        self.interns,
                        ty,
                        &mut self.out.opaque_keys,
                    ),
                },
                ConstTree::Dyn { data, concrete, .. } => {
                    work.push((data, *concrete, depth + 1));
                }
            }
        }
    }
}

impl<F: Borrow<Func>> ReachabilityCx<'_, F> {
    #[expect(
        clippy::too_many_lines,
        reason = "closed-world FnPtr target index builder over reachable statics, exports, imports, and SSA functions"
    )]
    pub(super) fn build_fn_ptr_index(
        &self,
        reachable: &BTreeSet<JsName>,
        has_custom_panic_hook: bool,
    ) -> CellFnPtrIndex {
        let table = self.table;
        let funcs = self.funcs;
        let heap = self.cx.heap;
        let existing_bodies = self.existing_bodies;
        let existing_ssa_bodies = self.existing_ssa_bodies;
        let discovery = self.view.discovery;
        let active_rc = self.view.active_rc;
        let active_cell = self.view.active_cell;
        let mut idx = CellFnPtrIndex {
            world_opaque: false,
            targets: BTreeMap::new(),
            opaque_keys: BTreeSet::new(),
        };
        let mut subtype_edges: BTreeMap<FnPtrKey, BTreeSet<FnPtrKey>> = BTreeMap::new();

        for name in reachable {
            let Some(item) = table.get(name) else {
                idx.world_opaque = true;
                return idx;
            };
            if crate::link::compile::is_weak_getrandom_fallback(item) {
                continue;
            }
            // Rust's internal `#[lang = "panic_impl"]` (`rust_begin_unwind`) is `Linkage::Rooted`
            // solely to survive DCE for internal Rust panics; external JS cannot call it or pass
            // forged `PanicInfo` / `fmt::Arguments` formatter function pointers.
            let is_external_root_sig = item.linkage.is_exported()
                || (item.linkage.is_root() && item.jir.semantic() != Some(BodySemantic::PanicImpl));
            if is_external_root_sig {
                if let (Some(body), Some(interns)) = (item.jir.body_ref(), item.jir.interns()) {
                    let types = &interns.types;
                    if let Some(sig) = body.fn_signature() {
                        for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                            collect_fn_ptrs_in_ty(types, interns, ty, &mut idx.opaque_keys);
                        }
                    } else if let Some(st) = body.as_static() {
                        collect_fn_ptrs_in_ty(types, interns, st.ty, &mut idx.opaque_keys);
                    } else if let Some(vt) = body.as_vtable() {
                        collect_fn_ptrs_in_ty(types, interns, vt.concrete, &mut idx.opaque_keys);
                    }
                }
            }
            if item.kind == ItemKind::Vtable {
                continue;
            }
            if item.kind == ItemKind::Static {
                if let (Some(st), Some(interns)) = (
                    item.jir.body().and_then(Body::as_static),
                    item.jir.interns(),
                ) {
                    CellFnPtrConstScanner {
                        table,
                        reachable,
                        existing_bodies,
                        types: &interns.types,
                        interns,
                        out: &mut idx,
                    }
                    .scan(&st.init, st.ty);
                }
                continue;
            }
            if existing_bodies.contains_key(name)
                || crate::analysis::heap::is_dead_native_hook_item(heap, item)
                || crate::analysis::heap::native_vec_drop_glue_elem(heap, item).is_some()
                || discovery
                    .supported_rc_items
                    .get(name)
                    .is_some_and(|i| active_rc.contains(&i.rc_ty))
                || discovery
                    .supported_cell_items
                    .get(name)
                    .is_some_and(|i| active_cell.contains(&i.cell_ty))
            {
                continue;
            }
            if item.kind == ItemKind::Import {
                if let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) {
                    for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                        collect_fn_ptrs_in_ty(&interns.types, interns, ty, &mut idx.opaque_keys);
                    }
                }
                continue;
            }
            if item.kind != ItemKind::Fn {
                continue;
            }
            let (Some(func), Some(interns)) = (
                existing_ssa_bodies
                    .get(name)
                    .map(VerifiedFunc::as_func)
                    .or_else(|| {
                        funcs
                            .get(name)
                            .and_then(|r| r.as_ref().ok().map(Borrow::borrow))
                    }),
                item.jir.interns(),
            ) else {
                let known_non_forging = matches!(
                    item.synthesized,
                    Some(mires_object::item::SynthesizedItem::AllocShim {
                        body: mires_object::item::AllocShimBody::Empty
                            | mires_object::item::AllocShimBody::Runtime { .. },
                        ..
                    })
                ) || (item.jir.semantic() == Some(BodySemantic::PanicImpl)
                    && item.refs.is_empty())
                    || matches!(
                        item.jir.semantic(),
                        Some(BodySemantic::Standard(op)) if op.is_native_rc_or_weak()
                    );
                if !known_non_forging {
                    if let (Some(Body::Function(fn_body)), Some(interns)) =
                        (item.jir.body(), item.jir.interns())
                    {
                        for &ty in fn_body
                            .signature
                            .arguments
                            .iter()
                            .chain(std::iter::once(&fn_body.signature.result))
                            .chain(fn_body.locals.iter().map(|l| &l.ty))
                        {
                            collect_fn_ptrs_in_ty(
                                &interns.types,
                                interns,
                                ty,
                                &mut idx.opaque_keys,
                            );
                        }
                    } else {
                        idx.world_opaque = true;
                        return idx;
                    }
                }
                continue;
            };
            let types = &interns.types;
            let is_alloc_backing = is_alloc_backing_fn_ptr_item(item, interns);
            let live_blocks = live_blocks_with_const_switches(
                func,
                table,
                interns,
                func_returns_never(func, types),
                !has_custom_panic_hook,
            );
            for (bi, block) in func.blocks.iter().enumerate() {
                if !live_blocks[bi] {
                    continue;
                }
                for op in block.all_ops() {
                    let res_ty = op.result.and_then(|r| func.ty(r));
                    match &op.kind {
                        OpKind::Const(tree) => {
                            if let Some(ty) = res_ty {
                                CellFnPtrConstScanner {
                                    table,
                                    reachable,
                                    existing_bodies,
                                    types,
                                    interns,
                                    out: &mut idx,
                                }
                                .scan(tree, ty);
                            }
                        }
                        OpKind::Cast { kind, v, from, to } => match kind {
                            CastKind::PointerCoercion => {
                                if let Some(to_key) = fn_ptr_key_of(types, interns, *to) {
                                    if let Some(from_key) = fn_ptr_key_of(types, interns, *from) {
                                        if from_key != to_key {
                                            subtype_edges
                                                .entry(from_key)
                                                .or_default()
                                                .insert(to_key);
                                        }
                                    } else {
                                        let target =
                                            match types.get(types.peeled(*from)).map(|d| &d.kind) {
                                                Some(
                                                    TypeKind::FnDef {
                                                        instance: Some(r), ..
                                                    }
                                                    | TypeKind::Closure {
                                                        fn_pointer_shim: Some(r),
                                                        ..
                                                    },
                                                ) => interns.str(r.link_name),
                                                _ => None,
                                            };
                                        if let Some(sym) = target {
                                            idx.targets
                                                .entry(to_key)
                                                .or_default()
                                                .insert(JsName::from(sym));
                                        } else {
                                            idx.opaque_keys.insert(to_key);
                                            collect_fn_ptrs_in_ty(
                                                types,
                                                interns,
                                                *to,
                                                &mut idx.opaque_keys,
                                            );
                                        }
                                    }
                                }
                            }
                            CastKind::Subtype => {
                                record_subtype_fn_ptr_edges(
                                    types,
                                    interns,
                                    *from,
                                    *to,
                                    &mut subtype_edges,
                                    &mut idx.opaque_keys,
                                    0,
                                );
                            }
                            CastKind::FnPtrToPtr => {
                                collect_fn_ptrs_in_ty(types, interns, *to, &mut idx.opaque_keys);
                            }
                            CastKind::Transmute => {
                                let ptr_to_int = matches!(
                                    types.get(peel_pattern_ty(types, *to)).map(|d| &d.kind),
                                    Some(TypeKind::Integer { .. })
                                ) && ptr_or_niche_option_elem(types, *from)
                                    .is_some();
                                let const_int_to_raw_ptr = is_int_or_numeric_enum_ty(types, *from)
                                    && matches!(
                                        types.get(peel_pattern_ty(types, *to)).map(|d| &d.kind),
                                        Some(TypeKind::RawPointer { pointee, .. })
                                            if types.get(*pointee).is_some_and(|d| d.layout.is_sized())
                                    )
                                    && is_provenance_free_int(func, types, *v);
                                let safe = ptr_to_int
                                    || const_int_to_raw_ptr
                                    || is_same_pointee_fn_ptr_cast(types, *from, *to)
                                    || is_identity_or_maybe_uninit_fn_ptr_transmute(
                                        types, *from, *to,
                                    );
                                if safe {
                                    // Identity / same-pointee / MaybeUninit transmute preserves fn-ptr provenance.
                                } else if let Some(to_key) = fn_ptr_key_of(types, interns, *to) {
                                    // Direct `FnPtr -> FnPtr` or `FnDef -> FnPtr` transmute (e.g.
                                    // `core::fmt::rt::Argument` erasing `fn(&T, &mut Formatter)` to
                                    // `fn(NonNull<()>, &mut Formatter)`): record exact provenance edge
                                    // instead of tainting `to_key` opaque; opacity still propagates if
                                    // `from_key` is opaque.
                                    if let Some(from_key) = fn_ptr_key_of(types, interns, *from) {
                                        if from_key != to_key {
                                            subtype_edges
                                                .entry(from_key)
                                                .or_default()
                                                .insert(to_key);
                                        }
                                    } else {
                                        let target =
                                            match types.get(types.peeled(*from)).map(|d| &d.kind) {
                                                Some(
                                                    TypeKind::FnDef {
                                                        instance: Some(r), ..
                                                    }
                                                    | TypeKind::Closure {
                                                        fn_pointer_shim: Some(r),
                                                        ..
                                                    },
                                                ) => interns.str(r.link_name),
                                                _ => None,
                                            };
                                        if let Some(sym) = target {
                                            idx.targets
                                                .entry(to_key)
                                                .or_default()
                                                .insert(JsName::from(sym));
                                        } else {
                                            collect_fn_ptrs_in_ty(
                                                types,
                                                interns,
                                                *from,
                                                &mut idx.opaque_keys,
                                            );
                                            collect_fn_ptrs_in_ty(
                                                types,
                                                interns,
                                                *to,
                                                &mut idx.opaque_keys,
                                            );
                                        }
                                    }
                                } else {
                                    collect_fn_ptrs_in_ty(
                                        types,
                                        interns,
                                        *from,
                                        &mut idx.opaque_keys,
                                    );
                                    collect_fn_ptrs_in_ty(
                                        types,
                                        interns,
                                        *to,
                                        &mut idx.opaque_keys,
                                    );
                                }
                            }
                            CastKind::PtrToPtr => {
                                let repr_c_prefix = match (
                                    ptr_or_niche_option_elem(types, *from),
                                    ptr_or_niche_option_elem(types, *to),
                                ) {
                                    (Some((ea, true)), Some((eb, true))) => {
                                        is_repr_c_struct_prefix_pair(types, ea, eb)
                                    }
                                    _ => false,
                                };
                                let safe = repr_c_prefix
                                    || is_same_pointee_fn_ptr_cast(types, *from, *to)
                                    || (is_alloc_backing
                                        && is_alloc_u8_fn_ptr_cast(types, *from, *to))
                                    || ptr_pointee_unpeeled_fn_ptr(types, *to).is_some_and(|pt| {
                                        types.is_zst(pt)
                                            || (types.byte_element(types.peeled(pt))
                                                && u8_ptr_only_flows_to_dealloc(
                                                    func, interns, op.result,
                                                ))
                                    });
                                if !safe {
                                    collect_fn_ptrs_in_ty(
                                        types,
                                        interns,
                                        *from,
                                        &mut idx.opaque_keys,
                                    );
                                    collect_fn_ptrs_in_ty(
                                        types,
                                        interns,
                                        *to,
                                        &mut idx.opaque_keys,
                                    );
                                }
                            }
                            CastKind::PointerWithExposedProvenance => {
                                collect_fn_ptrs_in_ty(types, interns, *from, &mut idx.opaque_keys);
                                collect_fn_ptrs_in_ty(types, interns, *to, &mut idx.opaque_keys);
                            }
                            CastKind::PointerExposeProvenance
                            | CastKind::IntToInt
                            | CastKind::FloatToInt
                            | CastKind::FloatToFloat
                            | CastKind::IntToFloat
                            | CastKind::DynUpcast { .. } => {}
                        },
                        OpKind::Intrinsic {
                            name: iname,
                            types: targs,
                            args,
                            ..
                        } => {
                            if IntrinsicId::from_interns(interns, *iname).is_transmute() {
                                let fn_ptr_transmute_handled = args.len() == 1
                                    && (targs.is_empty() || targs.len() == 2)
                                    && func.ty(args[0]).zip(res_ty).is_some_and(|(s, d)| {
                                        let targs_match = targs.is_empty()
                                            || (types.peeled(targs[0]) == types.peeled(s)
                                                && types.peeled(targs[1]) == types.peeled(d));
                                        if !targs_match {
                                            return false;
                                        }
                                        let Some(to_key) = fn_ptr_key_of(types, interns, d) else {
                                            return false;
                                        };
                                        if let Some(from_key) = fn_ptr_key_of(types, interns, s) {
                                            if from_key != to_key {
                                                subtype_edges
                                                    .entry(from_key)
                                                    .or_default()
                                                    .insert(to_key);
                                            }
                                            true
                                        } else {
                                            let target = match types
                                                .get(types.peeled(s))
                                                .map(|desc| &desc.kind)
                                            {
                                                Some(
                                                    TypeKind::FnDef {
                                                        instance: Some(r), ..
                                                    }
                                                    | TypeKind::Closure {
                                                        fn_pointer_shim: Some(r),
                                                        ..
                                                    },
                                                ) => interns.str(r.link_name),
                                                _ => None,
                                            };
                                            if let Some(sym) = target {
                                                idx.targets
                                                    .entry(to_key)
                                                    .or_default()
                                                    .insert(JsName::from(sym));
                                                true
                                            } else {
                                                false
                                            }
                                        }
                                    });
                                let safe = fn_ptr_transmute_handled
                                    || (args.len() == 1
                                        && (targs.is_empty() || targs.len() == 2)
                                        && func.ty(args[0]).zip(res_ty).is_some_and(|(s, d)| {
                                            let pair_ok = |a: TypeId, b: TypeId| {
                                                let ptr_to_int = matches!(
                                                    types
                                                        .get(peel_pattern_ty(types, b))
                                                        .map(|desc| &desc.kind),
                                                    Some(TypeKind::Integer { .. })
                                                ) && ptr_or_niche_option_elem(types, a).is_some();
                                                let const_int_to_raw_ptr = is_int_or_numeric_enum_ty(
                                                    types, a,
                                                ) && matches!(
                                                    types
                                                        .get(peel_pattern_ty(types, b))
                                                        .map(|desc| &desc.kind),
                                                    Some(TypeKind::RawPointer { pointee, .. })
                                                        if types
                                                            .get(*pointee)
                                                            .is_some_and(|desc| desc.layout.is_sized())
                                                ) && is_provenance_free_int(func, types, args[0]);
                                                ptr_to_int
                                                    || const_int_to_raw_ptr
                                                    || is_same_pointee_fn_ptr_cast(types, a, b)
                                                    || is_identity_or_maybe_uninit_fn_ptr_transmute(
                                                        types, a, b,
                                                    )
                                            };
                                            pair_ok(s, d)
                                                && (targs.len() != 2
                                                    || pair_ok(targs[0], targs[1]))
                                        }));
                                if !safe {
                                    for &ty in targs {
                                        collect_fn_ptrs_in_ty(
                                            types,
                                            interns,
                                            ty,
                                            &mut idx.opaque_keys,
                                        );
                                    }
                                    for ty in args.iter().filter_map(|v| func.ty(*v)).chain(res_ty)
                                    {
                                        collect_fn_ptrs_in_ty(
                                            types,
                                            interns,
                                            ty,
                                            &mut idx.opaque_keys,
                                        );
                                    }
                                }
                            }
                        }
                        OpKind::Host { payload, args } => {
                            if !is_repr_opaque_host_payload(interns, payload) {
                                for ty in args.iter().filter_map(|v| func.ty(*v)).chain(res_ty) {
                                    collect_fn_ptrs_in_ty(types, interns, ty, &mut idx.opaque_keys);
                                }
                            }
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            let taints = match semantic {
                                CallSemantic::Host(payload) => {
                                    !is_repr_opaque_host_payload(interns, payload)
                                }
                                CallSemantic::Ordinary
                                | CallSemantic::GlobalAllocator
                                | CallSemantic::RawParts
                                | CallSemantic::Standard(_) => match callee {
                                    RCallee::Runtime { .. } => true,
                                    RCallee::Foreign { symbol, .. } => {
                                        let sym = interns.str(*symbol);
                                        classify_default_alloc_foreign_symbol(
                                            self.default_allocator,
                                            has_custom_panic_hook,
                                            table,
                                            sym,
                                        ) == HostCallEffect::Opaque
                                            && !sym.is_some_and(|s| {
                                                reachable.contains(s)
                                                    && table
                                                        .get(s)
                                                        .is_some_and(|i| i.kind == ItemKind::Fn)
                                            })
                                    }
                                    RCallee::Direct { link_name, .. } => {
                                        !interns.str(*link_name).is_some_and(|s| {
                                            reachable.contains(s)
                                                || table.get(s).is_some_and(|it| {
                                                    crate::analysis::heap::is_dead_native_hook_item(
                                                        heap, it,
                                                    )
                                                })
                                        })
                                    }
                                    RCallee::Virtual { .. }
                                    | RCallee::Indirect { .. }
                                    | RCallee::Nop => false,
                                },
                            };
                            if taints {
                                for ty in args.iter().filter_map(|v| func.ty(*v)).chain(res_ty) {
                                    collect_fn_ptrs_in_ty(types, interns, ty, &mut idx.opaque_keys);
                                }
                            }
                        }
                        OpKind::SpillRead(_) => {
                            if let Some(ty) = res_ty {
                                collect_fn_ptrs_in_ty(types, interns, ty, &mut idx.opaque_keys);
                            }
                        }
                        OpKind::SpillWrite { v, .. } => {
                            if let Some(ty) = func.ty(*v) {
                                collect_fn_ptrs_in_ty(types, interns, ty, &mut idx.opaque_keys);
                            }
                        }
                        OpKind::Copy(_)
                        | OpKind::Move(_)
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
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => {}
                    }
                }
            }
        }

        // Close `opaque_keys` and `targets` forward along `subtype_edges` (`from -> to`).
        if !subtype_edges.is_empty() {
            let mut opq_work: VecDeque<FnPtrKey> = idx.opaque_keys.iter().cloned().collect();
            while let Some(src) = opq_work.pop_front() {
                if let Some(dsts) = subtype_edges.get(&src) {
                    for dst in dsts {
                        if idx.opaque_keys.insert(dst.clone()) {
                            opq_work.push_back(dst.clone());
                        }
                    }
                }
            }
            let mut tgt_work: VecDeque<FnPtrKey> = idx.targets.keys().cloned().collect();
            while let Some(src) = tgt_work.pop_front() {
                let Some(dsts) = subtype_edges.get(&src) else {
                    continue;
                };
                let Some(src_targets) = idx.targets.get(&src).cloned() else {
                    continue;
                };
                for dst in dsts {
                    let dst_entry = idx.targets.entry(dst.clone()).or_default();
                    let mut changed = false;
                    for t in &src_targets {
                        if dst_entry.insert(t.clone()) {
                            changed = true;
                        }
                    }
                    if changed {
                        tgt_work.push_back(dst.clone());
                    }
                }
            }
        }

        idx
    }
}

impl CellFnPtrIndex {
    /// Resolves `RCallee::Indirect { signature, .. }` to the complete closed-world set of target
    /// function link names for `signature`. Returns `None` (opaque) when the closed world or
    /// `signature`'s canonical [`FnPtrKey`] is tainted.
    fn resolve_targets<'a>(
        &'a self,
        caller_types: &TypeTable,
        caller_interns: &Interns,
        signature: TypeId,
    ) -> Option<Vec<&'a str>> {
        if self.world_opaque {
            return None;
        }
        let key = fn_ptr_key_of(caller_types, caller_interns, signature)?;
        if self.opaque_keys.contains(&key) {
            return None;
        }
        Some(
            self.targets
                .get(&key)
                .map(|set| set.iter().map(JsName::as_str).collect())
                .unwrap_or_default(),
        )
    }
}

#[derive(Clone, Copy)]
enum LocalFnProjStep {
    Deref,
    Field(usize),
}

fn resolve_const_tree_with_steps<'a, 'b>(
    mut tree: &'b ConstTree,
    mut cur_interns: &'a Interns,
    table: &'a BTreeMap<JsName, LinkItem>,
    mut steps: Vec<LocalFnProjStep>,
) -> Option<&'a str>
where
    'a: 'b,
{
    let mut hops = 0u32;
    while let Some(step) = steps.pop() {
        hops += 1;
        if hops > 16 {
            return None;
        }
        match step {
            LocalFnProjStep::Deref => match tree {
                ConstTree::Reference(inner) => tree = inner,
                ConstTree::Global {
                    target: GlobalReference::Static(stat),
                    offset: 0,
                } => {
                    let stat_name = cur_interns.str(stat.link_name)?;
                    let item = table.get(stat_name)?;
                    if item.linkage.is_exported() || item.linkage.is_root() {
                        return None;
                    }
                    let st = item.jir.body()?.as_static()?;
                    if st.mutable {
                        return None;
                    }
                    cur_interns = item.jir.interns()?;
                    tree = &st.init;
                }
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Aggregate(_)
                | ConstTree::Variant { .. }
                | ConstTree::Slice(_)
                | ConstTree::Global { .. }
                | ConstTree::Address(_)
                | ConstTree::Dyn { .. }
                | ConstTree::SliceAddress { .. }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. }
                | ConstTree::ConstSlot { .. } => return None,
            },
            LocalFnProjStep::Field(idx) => match tree {
                ConstTree::Aggregate(fields) => tree = fields.get(idx)?,
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Variant { .. }
                | ConstTree::Reference(_)
                | ConstTree::Slice(_)
                | ConstTree::Global { .. }
                | ConstTree::Address(_)
                | ConstTree::Dyn { .. }
                | ConstTree::SliceAddress { .. }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. }
                | ConstTree::ConstSlot { .. } => return None,
            },
        }
    }
    match tree {
        ConstTree::Global {
            target: GlobalReference::Function(item_ref),
            offset: 0,
        } => cur_interns.str(item_ref.link_name),
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Aggregate(_)
        | ConstTree::Variant { .. }
        | ConstTree::Reference(_)
        | ConstTree::Slice(_)
        | ConstTree::Global { .. }
        | ConstTree::Address(_)
        | ConstTree::Dyn { .. }
        | ConstTree::SliceAddress { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. }
        | ConstTree::ConstSlot { .. } => None,
    }
}

/// Resolves an `RCallee::Indirect { function, .. }` value locally when it traces solely to a known
/// constant function item (`FnDef` / non-capturing closure shim coercion, `ConstTree::Global(Function)`,
/// or field/deref projection of an immutable `static` initializer such as `LocalKey.inner`) through
/// copies, moves, casts, or a single-store non-addr-taken cell. Fails closed (`None`) otherwise.
fn resolve_local_const_fn_callee<'a>(
    func: &Func,
    interns: &'a Interns,
    table: &'a BTreeMap<JsName, LinkItem>,
    start: ValueId,
) -> Option<&'a str> {
    let types = &interns.types;
    let mut cur = start;
    let mut steps: Vec<LocalFnProjStep> = Vec::new();
    let mut seen_vals: BTreeSet<ValueId> = BTreeSet::new();
    for _ in 0..16 {
        if !seen_vals.insert(cur) {
            return None;
        }
        if steps.is_empty() {
            if let Some(ty) = func.ty(cur) {
                if let Some(
                    TypeKind::FnDef {
                        instance: Some(inst),
                        ..
                    }
                    | TypeKind::Closure {
                        fn_pointer_shim: Some(inst),
                        ..
                    },
                ) = types.get(types.peeled(ty)).map(|d| &d.kind)
                {
                    return interns.str(inst.link_name);
                }
            }
        }
        let mut def_op: Option<&OpKind> = None;
        'find: for block in &func.blocks {
            for op in block.all_ops() {
                if op.result == Some(cur) {
                    def_op = Some(&op.kind);
                    break 'find;
                }
            }
        }
        match def_op? {
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            OpKind::Cast {
                kind:
                    CastKind::PointerCoercion
                    | CastKind::FnPtrToPtr
                    | CastKind::Subtype
                    | CastKind::Transmute,
                v: src,
                from,
                ..
            } => {
                if steps.is_empty() {
                    if let Some(
                        TypeKind::FnDef {
                            instance: Some(inst),
                            ..
                        }
                        | TypeKind::Closure {
                            fn_pointer_shim: Some(inst),
                            ..
                        },
                    ) = types.get(types.peeled(*from)).map(|d| &d.kind)
                    {
                        return interns.str(inst.link_name);
                    }
                }
                cur = *src;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                steps.push(LocalFnProjStep::Field(*field as usize));
                cur = *base;
            }
            OpKind::Deref(ptr) => {
                steps.push(LocalFnProjStep::Deref);
                cur = *ptr;
            }
            OpKind::BorrowView {
                root: Root::Value(base),
                path,
                mutable: false,
            } => {
                if !matches!(steps.pop(), Some(LocalFnProjStep::Deref)) {
                    return None;
                }
                for proj in path.iter().rev() {
                    match *proj {
                        Proj::Deref => steps.push(LocalFnProjStep::Deref),
                        Proj::Field { field, .. } => {
                            steps.push(LocalFnProjStep::Field(field as usize));
                        }
                        Proj::Downcast { .. }
                        | Proj::Index(_)
                        | Proj::ConstantIndex { .. }
                        | Proj::Subslice { .. } => {
                            return None;
                        }
                    }
                }
                cur = *base;
            }
            OpKind::Const(tree) => {
                return resolve_const_tree_with_steps(tree, interns, table, steps);
            }
            OpKind::CellLoad(cell) => {
                let mut stored: Option<ValueId> = None;
                let mut stores = 0u32;
                for block in &func.blocks {
                    for op in block.all_ops() {
                        match &op.kind {
                            OpKind::CellStore { cell: c, v } if c == cell => {
                                stores += 1;
                                stored = Some(*v);
                            }
                            OpKind::BorrowView {
                                root: Root::Cell(c),
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Cell(c),
                                ..
                            } if c == cell => return None,
                            OpKind::Const(_)
                            | OpKind::Copy(_)
                            | OpKind::Move(_)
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
                            | OpKind::VtableEq { .. } => {}
                        }
                    }
                }
                if stores != 1 {
                    return None;
                }
                cur = stored?;
            }
            OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field {
                variant: Some(_), ..
            }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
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
        }
    }
    None
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum BuiltinCollectionKind {
    WeakMap,
    WeakSet,
    Map,
    Set,
    DomNodeList,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum CollectionProv {
    #[default]
    Bottom,
    /// Value is `None` of `Option<JsValue>` (neutral when joined with `Exact(kind)`).
    NoneOnly,
    /// Value is strictly an instance of this built-in JS collection (or `Option<JsValue>` holding
    /// `None` / `Some(kind)`).
    Exact(BuiltinCollectionKind),
    /// Unknown, mixed, or potentially forged JS value (fail closed).
    Top,
}

impl CollectionProv {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bottom, x) | (x, Self::Bottom) => x,
            (Self::Top, _) | (_, Self::Top) => Self::Top,
            (Self::NoneOnly, x) | (x, Self::NoneOnly) => x,
            (Self::Exact(a), Self::Exact(b)) if a == b => Self::Exact(a),
            (Self::Exact(_), Self::Exact(_)) => Self::Top,
        }
    }

    fn exact(self) -> Option<BuiltinCollectionKind> {
        match self {
            Self::Exact(k) => Some(k),
            Self::Bottom | Self::NoneOnly | Self::Top => None,
        }
    }
}

/// Whole-program provenance index proving which struct fields, thin `#[js_extern]` wrappers,
/// and `Option::get_or_insert_with` helpers strictly produce built-in JS collections
/// (`WeakMap`/`WeakSet`/`Map`/`Set`), so non-reentrant `.get`/`.has`/`.set`/`.add`/`.delete`
/// calls on proven instances do not trigger false `RefCell` `guard_overlap`.
///
/// Any unknown/mixed/escaped/boundary `JsValue` stays `CollectionProv::Top` and fails closed as
/// `HostCallEffect::Opaque`.
#[derive(Default)]
pub(super) struct BuiltinCollectionIndex {
    world_opaque: bool,
    /// Thin 1-call `#[js_extern]` wrapper functions (decoded `Descriptor` + arity).
    extern_wrappers: BTreeMap<JsName, (Descriptor, usize)>,
    /// Functions proven to return a specific built-in JS collection (e.g. `#[js(new = "WeakMap")]`).
    fn_ret_prov: BTreeMap<JsName, BuiltinCollectionKind>,
    /// Monomorphized `Option::get_or_insert_with`-shaped callees that lazily initialize `&mut
    /// Option<JsValue>` with a proven 0-arg built-in collection constructor and return `&mut JsValue`.
    option_init_fns: BTreeMap<JsName, BuiltinCollectionKind>,
    /// Closed-world provenance of `(adt_def, field_idx)` struct fields of type `JsValue` / `Option<JsValue>`.
    field_prov: BTreeMap<(DefinitionId, u32), CollectionProv>,
    /// Closed-world interprocedural parameter provenance for strictly internal, non-escaped
    /// functions whose every reachable call site passes the same proven built-in JS collection
    /// (e.g. `elements(nodes: NodeList)` called solely with `querySelectorAll` results).
    fn_param_prov: BTreeMap<JsName, BTreeMap<usize, BuiltinCollectionKind>>,
}

fn decode_extern_descriptor(interns: &Interns, payload: &HostPayload) -> Option<Descriptor> {
    let HostPayload::Extern(bytes_id) = payload else {
        return None;
    };
    let bytes = interns.bytes(*bytes_id)?;
    let text = std::str::from_utf8(bytes).ok()?;
    Descriptor::decode(text).ok()
}

fn is_host_js_value_ty(types: &TypeTable, ty: TypeId) -> bool {
    let check = |t: TypeId| {
        types.get(t).is_some_and(|d| {
            matches!(
                d.boundary_kind(),
                BoundaryKind::HostAny
                    | BoundaryKind::JsObject
                    | BoundaryKind::Opaque
                    | BoundaryKind::JsString
                    | BoundaryKind::HostBox
                    | BoundaryKind::JsArray
                    | BoundaryKind::JsUint8Array
                    | BoundaryKind::JsFn
                    | BoundaryKind::Promise
                    | BoundaryKind::TypedPromise
                    | BoundaryKind::DisposableCallback
                    | BoundaryKind::JsCallback
            )
        })
    };
    check(ty) || check(types.peeled(ty))
}

fn is_option_of_ty(
    types: &TypeTable,
    ty: TypeId,
    pred: impl Fn(&TypeTable, TypeId) -> bool,
) -> bool {
    let Some(desc) = types.get(types.peeled(ty)) else {
        return false;
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, meta, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    if meta.boundary_kind != EnumBoundaryKind::Option || variants.len() != 2 {
        return false;
    }
    let v0_empty = variants[VariantIdx(0)].fields.is_empty();
    let v1_empty = variants[VariantIdx(1)].fields.is_empty();
    let some_v = if v0_empty && !v1_empty {
        &variants[VariantIdx(1)]
    } else if v1_empty && !v0_empty {
        &variants[VariantIdx(0)]
    } else {
        return false;
    };
    some_v.fields.len() == 1
        && pred(
            types,
            some_v.fields[mires_object::jir::types::FieldIdx(0)].ty,
        )
}

fn is_option_of_host_js_value_ty(types: &TypeTable, ty: TypeId) -> bool {
    is_option_of_ty(types, ty, is_host_js_value_ty)
}

fn is_simple_extern_boundary_leaf(types: &TypeTable, ty: TypeId) -> bool {
    if types.is_zst(ty) || is_host_js_value_ty(types, ty) {
        return true;
    }
    match types.get(types.peeled(ty)).map(|d| &d.kind) {
        Some(
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        ) => true,
        Some(TypeKind::Tuple(elems)) => elems.is_empty(),
        Some(TypeKind::Reference { pointee, mutable }) => {
            is_host_js_value_ty(types, *pointee)
                || (!*mutable
                    && types
                        .get(types.peeled(*pointee))
                        .is_some_and(|p| p.kind == TypeKind::Str))
        }
        Some(
            TypeKind::Float(
                mires_object::jir::types::FloatWidth::F16
                | mires_object::jir::types::FloatWidth::F32
                | mires_object::jir::types::FloatWidth::F128,
            )
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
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
            | TypeKind::Foreign(_),
        )
        | None => false,
    }
}

fn is_simple_extern_boundary_ty(types: &TypeTable, ty: TypeId) -> bool {
    is_simple_extern_boundary_leaf(types, ty)
        || is_option_of_ty(types, ty, is_simple_extern_boundary_leaf)
}

fn classify_zero_arg_collection_ctor(
    desc: &Descriptor,
    n_args: usize,
) -> Option<BuiltinCollectionKind> {
    if n_args != 0 {
        return None;
    }
    let JsOp::New {
        root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
        return_kind: ReturnKind::Plain,
        variadic: false,
    } = &desc.op
    else {
        return None;
    };
    match desc.name.as_str() {
        "WeakMap" => Some(BuiltinCollectionKind::WeakMap),
        "WeakSet" => Some(BuiltinCollectionKind::WeakSet),
        "Map" => Some(BuiltinCollectionKind::Map),
        "Set" => Some(BuiltinCollectionKind::Set),
        _ => None,
    }
}

fn is_pure_zero_arg_builtin_ctor(desc: &Descriptor, n_args: usize) -> bool {
    if n_args != 0 {
        return false;
    }
    let JsOp::New {
        root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
        return_kind: ReturnKind::Plain,
        variadic: false,
    } = &desc.op
    else {
        return false;
    };
    matches!(
        desc.name.as_str(),
        "WeakMap" | "WeakSet" | "Map" | "Set" | "Object"
    )
}

fn method_is_non_reentrant_for_collection(kind: BuiltinCollectionKind, name: &str) -> bool {
    match kind {
        BuiltinCollectionKind::WeakMap => matches!(name, "get" | "has" | "set" | "delete"),
        BuiltinCollectionKind::WeakSet => matches!(name, "has" | "add" | "delete"),
        BuiltinCollectionKind::Map => matches!(name, "get" | "has" | "set" | "delete" | "clear"),
        BuiltinCollectionKind::Set => matches!(name, "has" | "add" | "delete" | "clear"),
        BuiltinCollectionKind::DomNodeList => false,
    }
}

fn is_extern_str_arg_ty(types: &TypeTable, ty: TypeId) -> bool {
    let is_js_str = |t: TypeId| {
        types
            .get(t)
            .is_some_and(|d| d.boundary_kind() == BoundaryKind::JsString)
    };
    if is_js_str(ty) || is_js_str(types.peeled(ty)) {
        return true;
    }
    match types.get(types.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) => {
            is_js_str(*pointee)
                || is_js_str(types.peeled(*pointee))
                || types
                    .get(types.peeled(*pointee))
                    .is_some_and(|p| p.kind == TypeKind::Str)
        }
        _ => false,
    }
}

fn is_dom_query_receiver_ty(types: &TypeTable, ty: TypeId) -> bool {
    if is_host_js_value_ty(types, ty) {
        return true;
    }
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, .. }) if is_host_js_value_ty(types, *pointee)
    )
}

fn is_dom_nodelist_query_method(desc: &Descriptor, n_args: usize) -> bool {
    n_args == 2
        && matches!(
            desc.op,
            JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            }
        )
        && matches!(
            desc.name.as_str(),
            "querySelectorAll" | "getElementsByTagName" | "getElementsByClassName"
        )
}

/// Strictly classifies read-only DOM query methods on host DOM handles that cannot invoke
/// synchronous Rust/JS callbacks (unlike `dispatchEvent`, `focus`, `click`, `blur`, `remove`,
/// `appendChild`, `setAttribute`, etc., which all fail closed as `Opaque`).
///
/// Requires string arguments (`&str` / `JsString`, never arbitrary `JsValue` with `.toString()`)
/// and simple boundary return types. Callers still treat these as `NonReentrantMayThrow` (invalid
/// CSS selectors throw `SyntaxError`, so `Mutex`/`RwLock` unwind-poisoning remains fail-closed).
fn is_readonly_dom_query_method(
    func: &Func,
    types: &TypeTable,
    desc: &Descriptor,
    args: &[ValueId],
) -> bool {
    let Some(&recv) = args.first() else {
        return false;
    };
    if !func
        .ty(recv)
        .is_some_and(|t| is_dom_query_receiver_ty(types, t))
    {
        return false;
    }
    match desc.name.as_str() {
        "querySelector"
        | "querySelectorAll"
        | "getAttribute"
        | "hasAttribute"
        | "closest"
        | "matches"
        | "getElementsByTagName"
        | "getElementsByClassName" => {
            args.len() == 2
                && func
                    .ty(args[1])
                    .is_some_and(|t| is_extern_str_arg_ty(types, t))
        }
        "getBoundingClientRect" => args.len() == 1,
        _ => false,
    }
}

/// Returns `true` when `bb` is a pure unwind cleanup block containing only `Drop(None)` / `Copy`
/// / `Move` / `Const` and ending in `Throw` or `Unreachable` (no user drop glue or calls).
fn is_pure_unwind_block(func: &Func, bb: RBlockId) -> bool {
    let block = &func.blocks[bb];
    let ops_ok = block.plain_ops.iter().all(|op| {
        matches!(
            op.kind,
            OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Const(_)
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
        )
    });
    ops_ok && matches!(block.term, RTerm::Throw(_) | RTerm::Unreachable)
}

/// Recognizes a thin `#[js_extern]` wrapper function (either single-block or multi-block
/// `Invoke` under `panic = "unwind"` with a pure unwind block) whose entire body forwards its
/// parameters 1:1 to one `HostPayload::Extern` op and returns its result directly.
fn match_single_extern_wrapper(func: &Func, interns: &Interns) -> Option<(Descriptor, usize)> {
    if func.blocks.is_empty()
        || func.blocks.len() > 4
        || func.sig.abi.caller_location
        || func.sig.abi.spread.is_some()
    {
        return None;
    }
    let mut alias: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut unit_consts: BTreeSet<ValueId> = BTreeSet::new();
    let mut sole: Option<(Descriptor, Vec<ValueId>, Option<ValueId>)> = None;

    let resolve = |mut v: ValueId, alias: &BTreeMap<ValueId, ValueId>| -> ValueId {
        for _ in 0..16 {
            match alias.get(&v) {
                Some(&src) if src != v => v = src,
                _ => break,
            }
        }
        v
    };

    let mut cur_bb = RBlockId(0);
    let mut visited: BTreeSet<RBlockId> = BTreeSet::new();
    let ret_val = loop {
        if !visited.insert(cur_bb) {
            return None;
        }
        let block = &func.blocks[cur_bb];
        for op in &block.plain_ops {
            match &op.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => {
                    if let Some(res) = op.result {
                        let root = resolve(*src, &alias);
                        alias.insert(res, root);
                    }
                }
                OpKind::Const(ConstTree::Unit) => {
                    if let Some(res) = op.result {
                        unit_consts.insert(res);
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Call {
                    semantic: CallSemantic::Host(payload),
                    args,
                    ..
                }
                | OpKind::Host { payload, args } => {
                    if sole.is_some() {
                        return None;
                    }
                    let desc = decode_extern_descriptor(interns, payload)?;
                    sole = Some((desc, args.clone(), op.result));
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
        match &block.term {
            RTerm::Return(rv) => break *rv,
            RTerm::Goto(next) => {
                let next_params = &func.blocks[next.block].params;
                if next.args.len() != next_params.len() {
                    return None;
                }
                for (&arg, &param) in next.args.iter().zip(next_params) {
                    let root = resolve(arg, &alias);
                    alias.insert(param, root);
                    if unit_consts.contains(&root) {
                        unit_consts.insert(param);
                    }
                }
                cur_bb = next.block;
            }
            RTerm::Invoke { op, normal, unwind } => {
                if sole.is_some() || !is_pure_unwind_block(func, unwind.block) {
                    return None;
                }
                let raw_op = op.as_op();
                let (OpKind::Call {
                    semantic: CallSemantic::Host(payload),
                    args,
                    ..
                }
                | OpKind::Host { payload, args }) = &raw_op.kind
                else {
                    return None;
                };
                let desc = decode_extern_descriptor(interns, payload)?;
                sole = Some((desc, args.clone(), raw_op.result));
                let next_params = &func.blocks[normal.block].params;
                if normal.args.len() != next_params.len() {
                    return None;
                }
                for (&arg, &param) in normal.args.iter().zip(next_params) {
                    let root = resolve(arg, &alias);
                    alias.insert(param, root);
                    if unit_consts.contains(&root) {
                        unit_consts.insert(param);
                    }
                }
                cur_bb = normal.block;
            }
            RTerm::Switch { .. } | RTerm::Throw(_) | RTerm::Unreachable => return None,
        }
    };

    let (desc, args, call_res) = sole?;
    let params = func.params();
    if args.len() != params.len() {
        return None;
    }
    for (i, &arg) in args.iter().enumerate() {
        if resolve(arg, &alias) != params[i] {
            return None;
        }
    }
    let ret_ok = if interns.types.is_zst(func.sig.result) {
        match ret_val {
            None => true,
            Some(rv) => {
                let rr = resolve(rv, &alias);
                call_res.is_some_and(|cr| rr == cr) || unit_consts.contains(&rr)
            }
        }
    } else {
        let rv = ret_val?;
        let cr = call_res?;
        resolve(rv, &alias) == cr
    };
    ret_ok.then_some((desc, params.len()))
}

/// Recognizes a monomorphized `Option::get_or_insert_with`-shaped function whose signature is
/// `(&mut Option<JsValue>, ZstFn) -> &mut JsValue` and whose body only stores `Some(ctor_res)`
/// into `*param0` where `ctor_res` comes from a proven 0-arg built-in collection constructor, and
/// returns a borrow of `(*param0 as Some).0`.
fn match_option_collection_init_fn(
    func: &Func,
    interns: &Interns,
    fn_ret_prov: &BTreeMap<JsName, BuiltinCollectionKind>,
) -> Option<BuiltinCollectionKind> {
    let types = &interns.types;
    if !matches!(func.sig.arguments.len(), 1 | 2) || func.sig.abi.spread.is_some() {
        return None;
    }
    let p0_ty = func.sig.arguments[0];
    if func
        .sig
        .arguments
        .get(1)
        .is_some_and(|&p1_ty| !types.is_zst(p1_ty))
    {
        return None;
    }
    let Some(TypeKind::Reference {
        mutable: true,
        pointee: opt_ty,
    }) = types.get(types.peeled(p0_ty)).map(|d| &d.kind)
    else {
        return None;
    };
    if !is_option_of_host_js_value_ty(types, *opt_ty) {
        return None;
    }
    let Some(TypeKind::Reference {
        mutable: true,
        pointee: ret_pt,
    }) = types.get(types.peeled(func.sig.result)).map(|d| &d.kind)
    else {
        return None;
    };
    if !is_host_js_value_ty(types, *ret_pt) {
        return None;
    }
    let p0 = *func.params().first()?;
    let mut kind_found: Option<BuiltinCollectionKind> = None;
    let mut provs: HashMap<ValueId, BuiltinCollectionKind> = HashMap::new();
    let mut opt_provs: HashMap<ValueId, BuiltinCollectionKind> = HashMap::new();
    let mut safe_ret_refs: BTreeSet<ValueId> = BTreeSet::new();
    let mut p0_aliases: BTreeSet<ValueId> = BTreeSet::from([p0]);
    for _ in 0..4 {
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } => {
                        if let Some(res) = op.result {
                            if p0_aliases.contains(s) {
                                p0_aliases.insert(res);
                            }
                            if let Some(&k) = provs.get(s) {
                                provs.insert(res, k);
                            }
                            if let Some(&k) = opt_provs.get(s) {
                                opt_provs.insert(res, k);
                            }
                            if safe_ret_refs.contains(s) {
                                safe_ret_refs.insert(res);
                            }
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        let k = if let CallSemantic::Host(payload) = semantic {
                            decode_extern_descriptor(interns, payload)
                                .and_then(|d| classify_zero_arg_collection_ctor(&d, args.len()))
                        } else if let RCallee::Direct { link_name, .. } = callee {
                            interns
                                .str(*link_name)
                                .and_then(|s| fn_ret_prov.get(s).copied())
                        } else {
                            None
                        };
                        let k = k?;
                        if let Some(prev) = kind_found {
                            if prev != k {
                                return None;
                            }
                        }
                        kind_found = Some(k);
                        if let Some(res) = op.result {
                            provs.insert(res, k);
                        }
                    }
                    OpKind::Host { payload, args } => {
                        let desc = decode_extern_descriptor(interns, payload)?;
                        let k = classify_zero_arg_collection_ctor(&desc, args.len())?;
                        if let Some(prev) = kind_found {
                            if prev != k {
                                return None;
                            }
                        }
                        kind_found = Some(k);
                        if let Some(res) = op.result {
                            provs.insert(res, k);
                        }
                    }
                    OpKind::Aggregate { ty, fields, .. }
                        if is_option_of_host_js_value_ty(types, *ty) =>
                    {
                        if fields.len() == 1 {
                            let &k = provs.get(&fields[0])?;
                            if let Some(res) = op.result {
                                opt_provs.insert(res, k);
                            }
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if !p0_aliases.contains(ptr) {
                            return None;
                        }
                        if !opt_provs.contains_key(v) {
                            return None;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } => {
                        if p0_aliases.contains(r) && matches!(path.as_slice(), [Proj::Deref]) {
                            if let Some(res) = op.result {
                                p0_aliases.insert(res);
                            }
                        } else if p0_aliases.contains(r)
                            && matches!(
                                path.as_slice(),
                                [
                                    Proj::Deref,
                                    Proj::Downcast { .. },
                                    Proj::Field { field: 0, .. }
                                ]
                            )
                        {
                            if let Some(res) = op.result {
                                safe_ret_refs.insert(res);
                            }
                        } else {
                            return None;
                        }
                    }
                    OpKind::Deref(r) | OpKind::Discriminant(r) => {
                        if !p0_aliases.contains(r) {
                            return None;
                        }
                    }
                    OpKind::Intrinsic { name, .. } if interns.str(*name) == Some("unreachable") => {
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                    | OpKind::Const(_) => {}
                    OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Intrinsic { .. }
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
            match &block.term {
                RTerm::Return(Some(v)) => {
                    if !safe_ret_refs.contains(v) {
                        return None;
                    }
                }
                RTerm::Return(None) | RTerm::Throw(_) => return None,
                RTerm::Goto(_)
                | RTerm::Switch { .. }
                | RTerm::Unreachable
                | RTerm::Invoke { .. } => {}
            }
        }
    }
    kind_found
}

fn adt_def_of(types: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    match types.get(types.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, .. }) => Some(*def),
        _ => None,
    }
}

fn place_proj_field_key(
    func: &Func,
    types: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> Option<((DefinitionId, u32), TypeId)> {
    let mut cur = root_ty_of(func, root)?;
    let mut last_field: Option<((DefinitionId, u32), TypeId)> = None;
    let mut after_downcast = false;
    for proj in path {
        match proj {
            Proj::Deref => {
                cur = match types.get(types.peeled(cur)).map(|d| &d.kind) {
                    Some(
                        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                    ) => *pointee,
                    _ => return None,
                };
                last_field = None;
                after_downcast = false;
            }
            Proj::Field { field, ty } => {
                if after_downcast
                    && *field == 0
                    && is_option_of_host_js_value_ty(types, cur)
                    && last_field.is_some()
                {
                    if let Some((key, _)) = last_field {
                        last_field = Some((key, *ty));
                    }
                } else if after_downcast {
                    last_field = None;
                } else {
                    let def = adt_def_of(types, cur);
                    last_field = def.map(|d| ((d, *field), *ty));
                }
                cur = *ty;
                after_downcast = false;
            }
            Proj::Downcast { .. } => {
                after_downcast = true;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                cur = match types.get(types.peeled(cur)).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
                last_field = None;
                after_downcast = false;
            }
        }
    }
    last_field
}

fn mark_all_adt_fields_top(
    types: &TypeTable,
    root_ty: TypeId,
    stop_at_opaque_host_boundary: bool,
    field_prov: &mut BTreeMap<(DefinitionId, u32), CollectionProv>,
) {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = types.get(ty) else {
            continue;
        };
        if stop_at_opaque_host_boundary
            && matches!(
                desc.boundary_kind(),
                BoundaryKind::HostBox | BoundaryKind::Opaque
            )
        {
            continue;
        }
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        match &desc.kind {
            TypeKind::Adt {
                def, args, kind, ..
            } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for (idx, f) in fields.iter().enumerate() {
                            if is_host_js_value_ty(types, f.ty)
                                || is_option_of_host_js_value_ty(types, f.ty)
                            {
                                field_prov.insert((*def, idx as u32), CollectionProv::Top);
                            }
                            stack.push(f.ty);
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(cd) => {
                stack.extend(cd.upvars.iter().copied());
                stack.extend(cd.saved_locals.iter().map(|l| l.ty));
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
}

/// Intra-function monotone provenance inference for `JsValue` / `Option<JsValue>` values and
/// single-level `&JsValue` / `&mut JsValue` references.
#[expect(
    clippy::too_many_lines,
    reason = "monotone intra-function provenance fixpoint over exhaustive OpKind match"
)]
fn infer_func_collection_provs(
    func_name: &str,
    func: &Func,
    interns: &Interns,
    index: &BuiltinCollectionIndex,
) -> HashMap<ValueId, CollectionProv> {
    if index.world_opaque {
        return HashMap::new();
    }
    let types = &interns.types;
    let mut vals: HashMap<ValueId, CollectionProv> = HashMap::new();
    let mut ref_provs: HashMap<ValueId, CollectionProv> = HashMap::new();
    let mut cell_provs: HashMap<CellId, CollectionProv> = HashMap::new();

    // Parameters start conservatively at `Top` unless closed-world interprocedural provenance
    // proved every reachable call site to this non-escaped function passes a single built-in
    // JS collection kind (their inner struct fields are read via `index.field_prov`).
    let param_provs = index.fn_param_prov.get(func_name);
    for (i, &p) in func.params().iter().enumerate() {
        let init = param_provs
            .and_then(|m| m.get(&i).copied())
            .map_or(CollectionProv::Top, CollectionProv::Exact);
        vals.insert(p, init);
    }

    let join_val =
        |map: &mut HashMap<ValueId, CollectionProv>, v: ValueId, p: CollectionProv| -> bool {
            let cur = map.get(&v).copied().unwrap_or(CollectionProv::Bottom);
            let next = cur.join(p);
            if next != cur {
                map.insert(v, next);
                true
            } else {
                false
            }
        };

    for _ in 0..8 {
        let mut changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => {
                        if let Some(res) = op.result {
                            if let Some(&p) = vals.get(s) {
                                changed |= join_val(&mut vals, res, p);
                            }
                            if let Some(&rp) = ref_provs.get(s) {
                                changed |= join_val(&mut ref_provs, res, rp);
                            }
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } => {
                        if let Some(res) = op.result {
                            if let Some(&p) = vals.get(s) {
                                changed |= join_val(&mut vals, res, p);
                            }
                            if let Some(&rp) = ref_provs.get(s) {
                                changed |= join_val(&mut ref_provs, res, rp);
                            }
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        let p = vals.get(v).copied().unwrap_or(CollectionProv::Top);
                        let cur = cell_provs
                            .get(cell)
                            .copied()
                            .unwrap_or(CollectionProv::Bottom);
                        let next = cur.join(p);
                        if next != cur {
                            cell_provs.insert(*cell, next);
                            changed = true;
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        if let Some(res) = op.result {
                            let p = cell_provs.get(cell).copied().unwrap_or(CollectionProv::Top);
                            changed |= join_val(&mut vals, res, p);
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if let Some(res) = op.result {
                            if let CallSemantic::Host(payload) = semantic {
                                let p = decode_extern_descriptor(interns, payload)
                                    .and_then(|d| {
                                        classify_zero_arg_collection_ctor(&d, args.len()).or_else(
                                            || {
                                                (is_dom_nodelist_query_method(&d, args.len())
                                                    && is_readonly_dom_query_method(
                                                        func, types, &d, args,
                                                    ))
                                                .then_some(BuiltinCollectionKind::DomNodeList)
                                            },
                                        )
                                    })
                                    .map_or(CollectionProv::Top, CollectionProv::Exact);
                                changed |= join_val(&mut vals, res, p);
                            } else if let RCallee::Direct { link_name, .. } = callee {
                                if let Some(s) = interns.str(*link_name) {
                                    if let Some(&k) = index.fn_ret_prov.get(s) {
                                        changed |=
                                            join_val(&mut vals, res, CollectionProv::Exact(k));
                                    } else if index.extern_wrappers.get(s).is_some_and(
                                        |(d, arity)| {
                                            *arity == args.len()
                                                && is_dom_nodelist_query_method(d, args.len())
                                                && is_readonly_dom_query_method(
                                                    func, types, d, args,
                                                )
                                        },
                                    ) {
                                        changed |= join_val(
                                            &mut vals,
                                            res,
                                            CollectionProv::Exact(
                                                BuiltinCollectionKind::DomNodeList,
                                            ),
                                        );
                                    } else if let Some(&k) = index.option_init_fns.get(s) {
                                        // Result is `&mut JsValue` guaranteed to hold `k` (provided
                                        // `*args[0]` was also `None` / `Some(k)`).
                                        let arg0_p = args
                                            .first()
                                            .and_then(|a| ref_provs.get(a).copied())
                                            .unwrap_or(CollectionProv::Top);
                                        let merged = arg0_p.join(CollectionProv::Exact(k));
                                        changed |= join_val(&mut ref_provs, res, merged);
                                    } else {
                                        changed |= join_val(&mut vals, res, CollectionProv::Top);
                                    }
                                } else {
                                    changed |= join_val(&mut vals, res, CollectionProv::Top);
                                }
                            } else {
                                changed |= join_val(&mut vals, res, CollectionProv::Top);
                            }
                        }
                    }
                    OpKind::Host { payload, args } => {
                        if let Some(res) = op.result {
                            let p = decode_extern_descriptor(interns, payload)
                                .and_then(|d| {
                                    classify_zero_arg_collection_ctor(&d, args.len()).or_else(
                                        || {
                                            (is_dom_nodelist_query_method(&d, args.len())
                                                && is_readonly_dom_query_method(
                                                    func, types, &d, args,
                                                ))
                                            .then_some(BuiltinCollectionKind::DomNodeList)
                                        },
                                    )
                                })
                                .map_or(CollectionProv::Top, CollectionProv::Exact);
                            changed |= join_val(&mut vals, res, p);
                        }
                    }
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } => {
                        if let Some(res) = op.result {
                            let mut p = CollectionProv::Top;
                            if let Some(base_ty) = func.ty(*base) {
                                if *field == 0
                                    && ((variant.is_some()
                                        && is_option_of_host_js_value_ty(types, base_ty))
                                        || (variant.is_none()
                                            && types
                                                .get(base_ty)
                                                .is_some_and(|d| d.js.transparent.is_some())
                                            && is_host_js_value_ty(types, base_ty)))
                                {
                                    p = vals.get(base).copied().unwrap_or(CollectionProv::Top);
                                } else if variant.is_none() {
                                    if let Some(def) = adt_def_of(types, base_ty) {
                                        if let Some(&fp) = index.field_prov.get(&(def, *field)) {
                                            p = fp;
                                        }
                                    }
                                }
                            }
                            changed |= join_val(&mut vals, res, p);
                        }
                    }
                    OpKind::BorrowView { root, path, .. } => {
                        if let Some(res) = op.result {
                            if path.is_empty() {
                                match root {
                                    Root::Value(v) => {
                                        if let Some(&p) = vals.get(v) {
                                            changed |= join_val(&mut ref_provs, res, p);
                                        }
                                    }
                                    Root::Cell(c) => {
                                        if let Some(&p) = cell_provs.get(c) {
                                            changed |= join_val(&mut ref_provs, res, p);
                                        }
                                    }
                                }
                            } else if matches!(path.as_slice(), [Proj::Deref]) {
                                if let Root::Value(v) = root {
                                    if let Some(&rp) = ref_provs.get(v) {
                                        changed |= join_val(&mut ref_provs, res, rp);
                                    }
                                }
                            } else if let Some((key, fty)) =
                                place_proj_field_key(func, types, root, path)
                            {
                                if is_host_js_value_ty(types, fty)
                                    || is_option_of_host_js_value_ty(types, fty)
                                {
                                    let fp = index
                                        .field_prov
                                        .get(&key)
                                        .copied()
                                        .unwrap_or(CollectionProv::Top);
                                    changed |= join_val(&mut ref_provs, res, fp);
                                }
                            } else if matches!(
                                path.as_slice(),
                                [Proj::Downcast { .. }, Proj::Field { field: 0, .. }]
                            ) && root_ty_of(func, root)
                                .is_some_and(|rt| is_option_of_host_js_value_ty(types, rt))
                            {
                                match root {
                                    Root::Value(v) => {
                                        if let Some(&p) = vals.get(v) {
                                            changed |= join_val(&mut ref_provs, res, p);
                                        }
                                    }
                                    Root::Cell(c) => {
                                        if let Some(&p) = cell_provs.get(c) {
                                            changed |= join_val(&mut ref_provs, res, p);
                                        }
                                    }
                                }
                            } else if let Root::Value(p) = root {
                                // Inlined `Option::get_or_insert_with`: `&mut (*opt_ref as Some).0`
                                // preserves the provenance of `opt_ref`.
                                if matches!(
                                    path.as_slice(),
                                    [
                                        Proj::Deref,
                                        Proj::Downcast { .. },
                                        Proj::Field { field: 0, .. }
                                    ]
                                ) && func
                                    .ty(*p)
                                    .and_then(|t| {
                                        match types.get(types.peeled(t)).map(|d| &d.kind) {
                                            Some(TypeKind::Reference { pointee, .. }) => {
                                                Some(*pointee)
                                            }
                                            _ => None,
                                        }
                                    })
                                    .is_some_and(|pt| is_option_of_host_js_value_ty(types, pt))
                                {
                                    if let Some(&rp) = ref_provs.get(p) {
                                        changed |= join_val(&mut ref_provs, res, rp);
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Deref(ptr) => {
                        if let Some(res) = op.result {
                            let p = ref_provs.get(ptr).copied().unwrap_or(CollectionProv::Top);
                            changed |= join_val(&mut vals, res, p);
                        }
                    }
                    OpKind::Aggregate { ty, fields, .. } => {
                        if let Some(res) = op.result {
                            if is_option_of_host_js_value_ty(types, *ty) {
                                let p = if fields.is_empty() {
                                    CollectionProv::NoneOnly
                                } else if fields.len() == 1 {
                                    vals.get(&fields[0]).copied().unwrap_or(CollectionProv::Top)
                                } else {
                                    CollectionProv::Top
                                };
                                changed |= join_val(&mut vals, res, p);
                            } else if fields.len() == 1
                                && types.get(*ty).is_some_and(|d| d.js.transparent.is_some())
                                && is_host_js_value_ty(types, *ty)
                            {
                                let p =
                                    vals.get(&fields[0]).copied().unwrap_or(CollectionProv::Top);
                                changed |= join_val(&mut vals, res, p);
                            } else {
                                changed |= join_val(&mut vals, res, CollectionProv::Top);
                            }
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Repeat { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {
                        if let Some(res) = op.result {
                            changed |= join_val(&mut vals, res, CollectionProv::Top);
                        }
                    }
                }
            }
            block.term.for_each_target(|t| {
                for (&param, &arg) in func.blocks[t.block].params.iter().zip(&t.args) {
                    if let Some(&p) = vals.get(&arg) {
                        changed |= join_val(&mut vals, param, p);
                    }
                    if let Some(&rp) = ref_provs.get(&arg) {
                        changed |= join_val(&mut ref_provs, param, rp);
                    }
                }
            });
        }
        if !changed {
            break;
        }
    }
    // Expose reference provenances (e.g. `&WeakSet`, `&WeakMap`, `&self.wm`) to `classify_extern_call_effect`.
    for (v, rp) in ref_provs {
        join_val(&mut vals, v, rp);
    }
    vals
}

fn classify_extern_call_effect(
    func: &Func,
    interns: &Interns,
    desc: &Descriptor,
    args: &[ValueId],
    result: Option<ValueId>,
    val_provs: &HashMap<ValueId, CollectionProv>,
) -> HostCallEffect {
    let types = &interns.types;
    if is_pure_zero_arg_builtin_ctor(desc, args.len())
        && result
            .and_then(|r| func.ty(r))
            .is_none_or(|rt| is_simple_extern_boundary_ty(types, rt))
    {
        return HostCallEffect::PureNonReentrant;
    }
    if let JsOp::Get {
        root: MemberRoot::Argument,
        return_kind: ReturnKind::Plain,
    } = &desc.op
    {
        let is_nodelist_len = desc.name == "length"
            && args.len() == 1
            && val_provs.get(&args[0]).copied()
                == Some(CollectionProv::Exact(BuiltinCollectionKind::DomNodeList))
            && result.and_then(|r| func.ty(r)).is_some_and(|rt| {
                matches!(
                    types.get(types.peeled(rt)).map(|d| &d.kind),
                    Some(TypeKind::Integer { .. })
                )
            });
        return if is_nodelist_len {
            HostCallEffect::NonReentrantMayThrow
        } else {
            HostCallEffect::Opaque
        };
    }
    let JsOp::Method {
        root: MemberRoot::Argument,
        return_kind,
        variadic: false,
    } = &desc.op
    else {
        return HostCallEffect::Opaque;
    };
    let ret_ok = match return_kind {
        ReturnKind::Plain => result
            .and_then(|r| func.ty(r))
            .is_none_or(|rt| is_simple_extern_boundary_ty(types, rt)),
        ReturnKind::Nullable => result.and_then(|r| func.ty(r)).is_none_or(|rt| {
            is_simple_extern_boundary_ty(types, rt)
                || is_option_of_ty(types, rt, is_simple_extern_boundary_ty)
        }),
        ReturnKind::Fallible => false,
    };
    if !ret_ok {
        return HostCallEffect::Opaque;
    }
    if is_readonly_dom_query_method(func, types, desc, args) {
        return HostCallEffect::NonReentrantMayThrow;
    }
    let Some(&recv) = args.first() else {
        return HostCallEffect::Opaque;
    };
    let Some(kind) = val_provs
        .get(&recv)
        .copied()
        .and_then(CollectionProv::exact)
    else {
        return HostCallEffect::Opaque;
    };
    if kind == BuiltinCollectionKind::DomNodeList {
        let is_item = desc.name == "item"
            && args.len() == 2
            && func.ty(args[1]).is_some_and(|t| {
                matches!(
                    types.get(types.peeled(t)).map(|d| &d.kind),
                    Some(TypeKind::Integer { .. })
                )
            });
        return if is_item {
            HostCallEffect::NonReentrantMayThrow
        } else {
            HostCallEffect::Opaque
        };
    }
    if !method_is_non_reentrant_for_collection(kind, desc.name.as_str()) {
        return HostCallEffect::Opaque;
    }
    if !args[1..].iter().all(|&a| {
        func.ty(a)
            .is_some_and(|t| is_simple_extern_boundary_ty(types, t))
    }) {
        return HostCallEffect::Opaque;
    }
    HostCallEffect::NonReentrantMayThrow
}

#[expect(
    clippy::too_many_arguments,
    reason = "threads caller function context, extern payload, arguments, result, and lazy provenance cache"
)]
fn classify_host_payload_with_collections(
    func_name: &str,
    func: &Func,
    interns: &Interns,
    collections: &BuiltinCollectionIndex,
    payload: &HostPayload,
    args: &[ValueId],
    result: Option<ValueId>,
    val_provs: &mut Option<HashMap<ValueId, CollectionProv>>,
) -> HostCallEffect {
    match classify_host_payload_effect(payload, interns) {
        HostCallEffect::PureNonReentrant => HostCallEffect::PureNonReentrant,
        HostCallEffect::NonReentrantMayThrow => HostCallEffect::NonReentrantMayThrow,
        HostCallEffect::Opaque => {
            let Some(desc) = decode_extern_descriptor(interns, payload) else {
                return HostCallEffect::Opaque;
            };
            let provs = val_provs.get_or_insert_with(|| {
                infer_func_collection_provs(func_name, func, interns, collections)
            });
            classify_extern_call_effect(func, interns, &desc, args, result, provs)
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "threads caller function context, extern wrapper callee, arguments, result, and lazy provenance cache"
)]
fn classify_extern_wrapper_call(
    func_name: &str,
    func: &Func,
    interns: &Interns,
    collections: &BuiltinCollectionIndex,
    link_name: &str,
    args: &[ValueId],
    result: Option<ValueId>,
    val_provs: &mut Option<HashMap<ValueId, CollectionProv>>,
) -> HostCallEffect {
    let Some((desc, arity)) = collections.extern_wrappers.get(link_name) else {
        return HostCallEffect::Opaque;
    };
    if args.len() != *arity {
        return HostCallEffect::Opaque;
    }
    let provs = val_provs
        .get_or_insert_with(|| infer_func_collection_provs(func_name, func, interns, collections));
    classify_extern_call_effect(func, interns, desc, args, result, provs)
}

#[derive(Default)]
pub(super) struct CallEffects {
    shared: BTreeMap<JsName, BTreeSet<TypeId>>,
    exclusive: BTreeMap<JsName, BTreeSet<TypeId>>,
    opaque: BTreeSet<JsName>,
    may_throw: BTreeSet<JsName>,
    non_opaque_diverging: BTreeSet<JsName>,
    collections: BuiltinCollectionIndex,
    /// Reachable functions proven to return a freshly allocated non-ZST `Rc`/`Arc`/`Box`
    /// heap handle on every return path (e.g. `Rc::new`, `Box::new`, `VNode::duplicate`).
    fresh_heap_return_fns: BTreeSet<JsName>,
    /// Reachable functions proven to be pure `Rc::deref` / `Arc::deref` (or thin forwarding
    /// wrappers thereof) mapping `&Rc<T>` / `&Arc<T>` to `&T`.
    rc_deref_fns: BTreeSet<JsName>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HostCallEffect {
    /// Provably non-reentrant and cannot throw a catchable JS exception.
    PureNonReentrant,
    /// Provably non-reentrant (cannot invoke Rust/JS callbacks or destructors), but may throw
    /// a JS exception (must still trigger unwind-poison checks on `Mutex`/`RwLock`).
    NonReentrantMayThrow,
    /// May invoke arbitrary JS/Rust callbacks, destructors, or unknown host code: fail closed.
    Opaque,
}

fn classify_host_intrinsic_effect(intrinsic: HostIntrinsic) -> HostCallEffect {
    match intrinsic {
        HostIntrinsic::Map(_)
        | HostIntrinsic::Undefined
        | HostIntrinsic::Null
        | HostIntrinsic::IsUndefined
        | HostIntrinsic::IsNull
        | HostIntrinsic::Truthy
        | HostIntrinsic::StrictEq
        | HostIntrinsic::IsBoolean
        | HostIntrinsic::IsNumber
        | HostIntrinsic::IsBigInt
        | HostIntrinsic::IsString
        | HostIntrinsic::IsFunction
        | HostIntrinsic::IsObject
        | HostIntrinsic::IsError
        | HostIntrinsic::IsInteger
        | HostIntrinsic::SameCaptureIdentity
        | HostIntrinsic::Erase
        | HostIntrinsic::Read
        | HostIntrinsic::ObjLit
        | HostIntrinsic::ArrLit
        | HostIntrinsic::Uint8ArrayFromBytes
        | HostIntrinsic::RawToJs
        | HostIntrinsic::RawFromJs
        | HostIntrinsic::OpaqueToJs
        | HostIntrinsic::OpaqueFromJs
        | HostIntrinsic::Abort
        | HostIntrinsic::NoMemo
        // Constructing JS callback closures or host-box wrappers allocates JS objects/functions
        // (plus optional `FinalizationRegistry.register`) and never invokes user Rust/JS code.
        // `CallbackScoped*` synchronously invokes its scope closure and MUST stay `Opaque`.
        | HostIntrinsic::Callback0
        | HostIntrinsic::Callback1
        | HostIntrinsic::Callback2
        | HostIntrinsic::Callback3
        | HostIntrinsic::Callback4
        | HostIntrinsic::CallbackMut
        | HostIntrinsic::CallbackOnce
        | HostIntrinsic::CallbackDisposable
        | HostIntrinsic::BoxNew => HostCallEffect::PureNonReentrant,
        HostIntrinsic::BigIntRange
        | HostIntrinsic::Uint8ArrayLength
        | HostIntrinsic::Uint8ArrayIntoBytes
        | HostIntrinsic::BoxAlive
        | HostIntrinsic::BoxVal
        | HostIntrinsic::BoxTake
        | HostIntrinsic::SlotGet
        | HostIntrinsic::SlotSet
        | HostIntrinsic::PropGet
        | HostIntrinsic::PropSet
        | HostIntrinsic::Throw
        | HostIntrinsic::BadRead => HostCallEffect::NonReentrantMayThrow,
        HostIntrinsic::Add
        | HostIntrinsic::Invoke
        | HostIntrinsic::Construct
        | HostIntrinsic::Try
        | HostIntrinsic::VecArr
        | HostIntrinsic::CallbackScoped
        | HostIntrinsic::CallbackScopedMut
        | HostIntrinsic::CallbackScopedOnce
        | HostIntrinsic::Settled
        | HostIntrinsic::Task
        | HostIntrinsic::Spawn
        | HostIntrinsic::FuturePromise
        | HostIntrinsic::BoxRef
        | HostIntrinsic::BoxMut
        | HostIntrinsic::BoxDrop
        | HostIntrinsic::Init
        | HostIntrinsic::Once
        | HostIntrinsic::ImportChunk => HostCallEffect::Opaque,
    }
}

/// True when `payload` is a representation-opaque host carrier or map intrinsic that never
/// inspects or marshals the internal JS representation of Rust `Rc`/`Arc`/cell values (matching
/// `native_types/audit.rs` and `enum_repr/scan.rs`). `RawToJs`/`RawFromJs` and dynamic JS ops
/// (`Invoke`, `Prop*`, `Slot*`, `ObjLit`, `ArrLit`, `Extern`, `Block`, etc.) MUST return `false`.
fn is_repr_opaque_host_payload(interns: &Interns, payload: &HostPayload) -> bool {
    match payload {
        HostPayload::Map { marker } => interns
            .str(*marker)
            .and_then(MapIntrinsic::from_marker)
            .is_some(),
        HostPayload::Marker { section, .. } => {
            let Some(intrinsic) = interns.str(*section).and_then(HostIntrinsic::from_section)
            else {
                return false;
            };
            match intrinsic {
                HostIntrinsic::OpaqueToJs
                | HostIntrinsic::OpaqueFromJs
                | HostIntrinsic::BoxNew
                | HostIntrinsic::BoxRef
                | HostIntrinsic::BoxMut
                | HostIntrinsic::BoxVal
                | HostIntrinsic::BoxTake
                | HostIntrinsic::BoxDrop
                | HostIntrinsic::BoxAlive
                | HostIntrinsic::Callback0
                | HostIntrinsic::Callback1
                | HostIntrinsic::Callback2
                | HostIntrinsic::Callback3
                | HostIntrinsic::Callback4
                | HostIntrinsic::CallbackMut
                | HostIntrinsic::CallbackOnce
                | HostIntrinsic::CallbackDisposable
                | HostIntrinsic::CallbackScoped
                | HostIntrinsic::CallbackScopedMut
                | HostIntrinsic::CallbackScopedOnce
                | HostIntrinsic::Settled
                | HostIntrinsic::Task
                | HostIntrinsic::Spawn
                | HostIntrinsic::FuturePromise
                | HostIntrinsic::Try
                | HostIntrinsic::Init
                | HostIntrinsic::Once
                | HostIntrinsic::Map(_) => true,
                HostIntrinsic::Undefined
                | HostIntrinsic::Null
                | HostIntrinsic::IsUndefined
                | HostIntrinsic::IsNull
                | HostIntrinsic::Truthy
                | HostIntrinsic::StrictEq
                | HostIntrinsic::SameCaptureIdentity
                | HostIntrinsic::Add
                | HostIntrinsic::IsBoolean
                | HostIntrinsic::IsNumber
                | HostIntrinsic::IsBigInt
                | HostIntrinsic::IsString
                | HostIntrinsic::IsFunction
                | HostIntrinsic::IsObject
                | HostIntrinsic::IsError
                | HostIntrinsic::IsInteger
                | HostIntrinsic::BigIntRange
                | HostIntrinsic::Erase
                | HostIntrinsic::Read
                | HostIntrinsic::BadRead
                | HostIntrinsic::Invoke
                | HostIntrinsic::Construct
                | HostIntrinsic::Throw
                | HostIntrinsic::Abort
                | HostIntrinsic::Uint8ArrayFromBytes
                | HostIntrinsic::Uint8ArrayLength
                | HostIntrinsic::Uint8ArrayIntoBytes
                | HostIntrinsic::ObjLit
                | HostIntrinsic::ArrLit
                | HostIntrinsic::SlotGet
                | HostIntrinsic::SlotSet
                | HostIntrinsic::PropGet
                | HostIntrinsic::PropSet
                | HostIntrinsic::VecArr
                | HostIntrinsic::RawToJs
                | HostIntrinsic::RawFromJs
                | HostIntrinsic::ImportChunk
                | HostIntrinsic::NoMemo => false,
            }
        }
        HostPayload::Extern(_) | HostPayload::Block(_) => false,
    }
}

/// Resolves a statically known `HostIntrinsic::BoxRef` / `HostIntrinsic::BoxMut` call
/// (`mires.host.boxref(cell, closure)` / `mires.host.boxmut(cell, closure)`) to
/// `(callee_link_name, optional_closure_drop_glue)`.
///
/// Fails closed (`None`) whenever `payload` is not a helper-free `BoxRef`/`BoxMut` marker,
/// `args[1]` is not a statically resolved `Closure` or `FnDef` with a unique `ItemId` in
/// `item_id_to_name`, or `closure_ty` needs drop without a resolvable drop glue. Callers MUST
/// still treat `BoxRef`/`BoxMut` as `may_throw = true` (empty/borrowed box throws a JS `Error`).
fn resolve_box_borrow_targets<'a>(
    func: &Func,
    interns: &Interns,
    payload: &HostPayload,
    args: &[ValueId],
    item_id_to_name: &'a BTreeMap<ItemId, Option<JsName>>,
    drop_glue_map: &'a BTreeMap<TypeId, String>,
    df: DropFreeProofCx<'a>,
) -> Option<(&'a str, Option<&'a str>)> {
    let HostPayload::Marker {
        section, helpers, ..
    } = payload
    else {
        return None;
    };
    if !helpers.is_empty() {
        return None;
    }
    let intrinsic = interns
        .str(*section)
        .and_then(HostIntrinsic::from_section)?;
    if !matches!(intrinsic, HostIntrinsic::BoxRef | HostIntrinsic::BoxMut) {
        return None;
    }
    let [_, closure] = args else {
        return None;
    };
    let types = &interns.types;
    let closure_ty = func.ty(*closure)?;
    let closure_peeled = types.peeled(closure_ty);
    let callee_name: &'a str = match types.get(closure_peeled).map(|d| &d.kind) {
        Some(TypeKind::Closure { def, .. }) => {
            let id = ItemId {
                definition: *def,
                instantiation: closure_peeled.0,
            };
            item_id_to_name.get(&id)?.as_ref()?.as_str()
        }
        Some(TypeKind::FnDef { def, instance, .. }) => {
            if let Some(inst) = instance {
                if let Some(s) = interns
                    .str(inst.link_name)
                    .and_then(|sym| df.table.get_key_value(sym).map(|(k, _)| k.as_str()))
                {
                    s
                } else {
                    let id = ItemId {
                        definition: *def,
                        instantiation: closure_peeled.0,
                    };
                    item_id_to_name.get(&id)?.as_ref()?.as_str()
                }
            } else {
                let id = ItemId {
                    definition: *def,
                    instantiation: closure_peeled.0,
                };
                item_id_to_name.get(&id)?.as_ref()?.as_str()
            }
        }
        _ => return None,
    };
    let needs_drop = types.get(closure_ty).is_none_or(|d| d.layout.needs_drop());
    let drop_glue = if !needs_drop
        || payload_is_drop_free_with_dyn(
            types,
            closure_ty,
            df.active_rcfree,
            df.committed_native_types,
            df.default_allocator,
            df.heap,
            df.local_noop_dyn,
            df.local_count_observed_rc,
        ) {
        None
    } else {
        let dg = drop_glue_map
            .get(&closure_ty)
            .or_else(|| drop_glue_map.get(&closure_peeled))?;
        if df.heap.skips_hook(df.table.get(dg.as_str())) {
            None
        } else {
            Some(dg.as_str())
        }
    };
    Some((callee_name, drop_glue))
}

fn classify_host_payload_effect(payload: &HostPayload, interns: &Interns) -> HostCallEffect {
    match payload {
        HostPayload::Map { marker } => interns
            .str(*marker)
            .and_then(MapIntrinsic::from_marker)
            .map_or(HostCallEffect::Opaque, |m| {
                classify_host_intrinsic_effect(HostIntrinsic::Map(m))
            }),
        HostPayload::Marker {
            section, helpers, ..
        } => {
            if !helpers.is_empty() {
                return HostCallEffect::Opaque;
            }
            interns
                .str(*section)
                .and_then(HostIntrinsic::from_section)
                .map_or(HostCallEffect::Opaque, classify_host_intrinsic_effect)
        }
        HostPayload::Extern(_) | HostPayload::Block(_) => HostCallEffect::Opaque,
    }
}

pub(crate) fn func_returns_never(func: &Func, types: &TypeTable) -> bool {
    matches!(
        types.get(types.peeled(func.sig.result)).map(|d| &d.kind),
        Some(TypeKind::Never)
    )
}

/// Computes blocks reachable from `RBlockId(0)` along CFG terminator edges so dead/unreachable
/// post-inlining blocks do not contribute phantom references or false disqualifications.
pub(super) fn cfg_reachable_blocks(func: &Func) -> Vec<bool> {
    let n = func.blocks.len();
    let mut live = vec![false; n];
    if n == 0 {
        return live;
    }
    let mut queue = VecDeque::new();
    live[0] = true;
    queue.push_back(RBlockId(0));
    while let Some(bb) = queue.pop_front() {
        func.blocks[bb].term.for_each_target(|t| {
            let idx = t.block.index();
            if idx < n && !live[idx] {
                live[idx] = true;
                queue.push_back(t.block);
            }
        });
    }
    live
}

/// Computes the blocks reachable from `RBlockId(0)` after pruning unreachable `Switch` arms whose
/// scrutinee is a proven constant:
/// - When `fold_custom_panic_hook_false` is `true`, calls to `StandardOperation::PanicHasCustomHook`
///   fold to `0` (`false`), pruning dead `panic_handler_with_hook` / `invoke_custom_hook` arms.
/// - When `fold_const_scalars` is `true` (used on diverging `-> !` panic functions where
///   `post_dce::fold_unused_custom_panic_hook` has already replaced `has_custom_hook()` calls with
///   `ConstTree::Scalar { bits: 0 }`), `ConstTree::Scalar` values also fold `Switch` arms directly.
#[expect(
    clippy::too_many_lines,
    reason = "propagates constant scalars and PanicHasCustomHook booleans across single-store cells, block params, and switch edges"
)]
pub(crate) fn live_blocks_with_const_switches(
    func: &Func,
    table: &BTreeMap<JsName, LinkItem>,
    interns: &Interns,
    fold_const_scalars: bool,
    fold_custom_panic_hook_false: bool,
) -> Vec<bool> {
    let n = func.blocks.len();
    let mut live = vec![false; n];
    if n == 0 {
        return live;
    }
    if !fold_const_scalars && !fold_custom_panic_hook_false {
        return vec![true; n];
    }
    let types = &interns.types;
    // Pre-scan single-store non-addr-taken cells so constant scalars survive local spill cells.
    let mut cell_store_counts: Vec<u32> = vec![0; func.cells.len()];
    let mut cell_addr_taken: Vec<bool> = vec![false; func.cells.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell, .. } => {
                    cell_store_counts[cell.0 as usize] =
                        cell_store_counts[cell.0 as usize].saturating_add(1);
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    cell_addr_taken[c.0 as usize] = true;
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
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
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    // `Some(k)` = proven constant scalar `k` (from `PanicHasCustomHook`, or also `Const(Scalar)`
    // when `fold_const_scalars` is enabled); `None` (when key present) = conflicted / unknown.
    let mut known_scalar: HashMap<ValueId, Option<u128>> = HashMap::new();
    let mut cell_known_scalar: HashMap<CellId, u128> = HashMap::new();
    // Plain `Const(Scalar)` map used solely for `Eq`/`Ne` comparisons against `known_scalar` when
    // `!fold_const_scalars` (preserves `has_custom_hook() == false` folding without pruning
    // unrelated non-diverging constant switches).
    let mut literal_scalar: HashMap<ValueId, u128> = HashMap::new();
    let mut queue = VecDeque::new();
    live[0] = true;
    queue.push_back(RBlockId(0));
    while let Some(bb) = queue.pop_front() {
        let block = &func.blocks[bb];
        for op in block.all_ops() {
            if let OpKind::CellStore { cell, v } = &op.kind {
                if cell_store_counts[cell.0 as usize] == 1 && !cell_addr_taken[cell.0 as usize] {
                    if let Some(Some(val)) = known_scalar.get(v).copied() {
                        cell_known_scalar.insert(*cell, val);
                    }
                }
                continue;
            }
            let Some(res) = op.result else {
                continue;
            };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                    literal_scalar.insert(res, *bits);
                    if fold_const_scalars {
                        known_scalar.insert(res, Some(*bits));
                    }
                }
                OpKind::Call {
                    callee, semantic, ..
                } if fold_custom_panic_hook_false => {
                    let is_hook_check = matches!(
                        semantic,
                        CallSemantic::Standard(StandardOperation::PanicHasCustomHook)
                    ) || matches!(
                        callee,
                        RCallee::Direct { link_name, .. }
                            if interns
                                .str(*link_name)
                                .and_then(|s| table.get(s))
                                .is_some_and(|item| {
                                    item.jir.semantic()
                                        == Some(BodySemantic::Standard(
                                            StandardOperation::PanicHasCustomHook,
                                        ))
                                })
                    );
                    if is_hook_check {
                        known_scalar.insert(res, Some(0));
                    }
                }
                OpKind::CellLoad(cell) => {
                    if let Some(&val) = cell_known_scalar.get(cell) {
                        known_scalar.insert(res, Some(val));
                    }
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if let Some(val) = known_scalar.get(src).copied() {
                        known_scalar.insert(res, val);
                    }
                    if let Some(&lit) = literal_scalar.get(src) {
                        literal_scalar.insert(res, lit);
                    }
                }
                OpKind::Unary {
                    op: UnaryOp::Not,
                    v,
                    ..
                } => {
                    let is_bool = func.ty(*v).is_some_and(|t| {
                        matches!(
                            types.get(types.peeled(t)).map(|d| &d.kind),
                            Some(TypeKind::Bool)
                        )
                    });
                    if is_bool {
                        if let Some(Some(val)) = known_scalar.get(v).copied() {
                            known_scalar.insert(res, Some(u128::from((val & 1) == 0)));
                        }
                    }
                }
                OpKind::Binary {
                    op: bin_op @ (BinaryOp::Eq | BinaryOp::Ne),
                    l,
                    r,
                    ..
                } => {
                    let resolved = match (
                        known_scalar.get(l).copied().flatten(),
                        known_scalar
                            .get(r)
                            .copied()
                            .flatten()
                            .or_else(|| literal_scalar.get(r).copied()),
                        known_scalar.get(r).copied().flatten(),
                        known_scalar
                            .get(l)
                            .copied()
                            .flatten()
                            .or_else(|| literal_scalar.get(l).copied()),
                    ) {
                        (Some(lv), Some(rv), _, _) | (_, _, Some(rv), Some(lv)) => {
                            Some(u128::from(if *bin_op == BinaryOp::Eq {
                                lv == rv
                            } else {
                                lv != rv
                            }))
                        }
                        _ => None,
                    };
                    if let Some(val) = resolved {
                        known_scalar.insert(res, Some(val));
                    }
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    from,
                    ..
                } => {
                    let from_is_bool = matches!(
                        types.get(types.peeled(*from)).map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    );
                    if let Some(Some(val)) = known_scalar.get(v).copied() {
                        if from_is_bool || val == 0 {
                            known_scalar.insert(res, Some(val));
                        }
                    }
                }
                OpKind::Const(_)
                | OpKind::Call { .. }
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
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
                | OpKind::Unary {
                    op: UnaryOp::Neg | UnaryOp::PtrMetadata,
                    ..
                }
                | OpKind::Cast { .. }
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
                | OpKind::VtableEq { .. } => {}
            }
        }
        let switch_scrut_val = match &block.term {
            RTerm::Switch { scrut, .. } => known_scalar.get(scrut).copied().flatten(),
            RTerm::Goto(_)
            | RTerm::Return(_)
            | RTerm::Unreachable
            | RTerm::Throw(_)
            | RTerm::Invoke { .. } => None,
        };
        let mut push_edge = |target: &BlockTarget| {
            let ti = target.block.index();
            if ti >= n {
                return;
            }
            let target_blk = &func.blocks[target.block];
            let mut param_changed = false;
            for (&arg, &param) in target.args.iter().zip(target_blk.params.iter()) {
                let incoming = known_scalar.get(&arg).copied().flatten();
                match known_scalar.get(&param).copied() {
                    None => {
                        known_scalar.insert(param, incoming);
                    }
                    Some(prev) if prev != incoming => {
                        if prev.is_some() {
                            known_scalar.insert(param, None);
                            param_changed = true;
                        }
                    }
                    Some(_) => {}
                }
            }
            if !live[ti] || param_changed {
                live[ti] = true;
                queue.push_back(target.block);
            }
        };
        match &block.term {
            RTerm::Goto(t) => push_edge(t),
            RTerm::Invoke { normal, unwind, .. } => {
                push_edge(normal);
                push_edge(unwind);
            }
            RTerm::Switch { cases, default, .. } => {
                if let Some(expected) = switch_scrut_val {
                    let chosen = cases
                        .iter()
                        .find(|c| c.value == expected)
                        .map_or(default, |c| &c.target);
                    push_edge(chosen);
                } else {
                    for c in cases {
                        push_edge(&c.target);
                    }
                    push_edge(default);
                }
            }
            RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
        }
    }
    live
}

fn is_pure_non_borrowing_intrinsic(name: &str) -> bool {
    if mires_object::jir::semantic::intrinsic_never_uses_fallback(name) {
        return true;
    }
    let id = IntrinsicId::from_name(name);
    if id.is_atomic() {
        return true;
    }
    match id {
        IntrinsicId::SizeOf
        | IntrinsicId::SizeOfVal
        | IntrinsicId::AlignOf
        | IntrinsicId::PrefAlignOf
        | IntrinsicId::AlignOfVal
        | IntrinsicId::MinAlignOfVal
        | IntrinsicId::VtableSize
        | IntrinsicId::VtableAlign
        | IntrinsicId::NeedsDrop
        | IntrinsicId::DiscriminantValue
        | IntrinsicId::TypeId
        | IntrinsicId::TypeIdEq
        | IntrinsicId::TypeName
        | IntrinsicId::ColdPath
        | IntrinsicId::Prefetch
        | IntrinsicId::RustcPeek
        | IntrinsicId::AssertInhabited
        | IntrinsicId::AssertZeroValid
        | IntrinsicId::AssertMemUninitializedValid
        | IntrinsicId::Likely
        | IntrinsicId::Unlikely
        | IntrinsicId::Assume
        | IntrinsicId::Unreachable
        | IntrinsicId::Abort
        | IntrinsicId::BlackBox
        | IntrinsicId::Forget
        | IntrinsicId::CallerLocation
        | IntrinsicId::Copy
        | IntrinsicId::CopyNonOverlapping
        | IntrinsicId::WriteBytes
        | IntrinsicId::CompareBytes
        | IntrinsicId::RawEq
        | IntrinsicId::Offset
        | IntrinsicId::ArithOffset
        | IntrinsicId::PtrOffsetFrom
        | IntrinsicId::PtrOffsetFromUnsigned
        | IntrinsicId::SubPtr
        | IntrinsicId::WriteViaMove
        | IntrinsicId::ReadViaCopy
        | IntrinsicId::TypedSwapNonOverlapping
        | IntrinsicId::BitOp(_)
        | IntrinsicId::WrappingArith(_)
        | IntrinsicId::SaturatingArith(_)
        | IntrinsicId::UncheckedArith(_)
        | IntrinsicId::ExactDiv
        | IntrinsicId::ThreeWayCompare
        | IntrinsicId::CarryingMulAdd
        | IntrinsicId::OverflowingArith(_)
        | IntrinsicId::SelectUnpredictable
        | IntrinsicId::FloatOp(_)
        | IntrinsicId::SliceGetUnchecked
        | IntrinsicId::VolatileLoad
        | IntrinsicId::VolatileStore
        | IntrinsicId::VolatileMemOp
        | IntrinsicId::NontemporalStore => true,
        IntrinsicId::Unknown => {
            matches!(name, "minnumf32" | "minnumf64" | "maxnumf32" | "maxnumf64")
        }
        IntrinsicId::Breakpoint
        | IntrinsicId::Transmute
        | IntrinsicId::TransmuteUnchecked
        | IntrinsicId::PtrGuaranteedCmp
        | IntrinsicId::PtrMetadata
        | IntrinsicId::PtrMask
        | IntrinsicId::AggregateRawPtr
        | IntrinsicId::AtomicLoad
        | IntrinsicId::AtomicStore
        | IntrinsicId::AtomicRmw(_)
        | IntrinsicId::AtomicCmpXchg { .. }
        | IntrinsicId::AtomicFence
        | IntrinsicId::AtomicSingleThreadFence
        | IntrinsicId::AtomicOther
        | IntrinsicId::IsValStaticallyKnown
        | IntrinsicId::UbChecks
        | IntrinsicId::ContractChecks
        | IntrinsicId::OverflowChecks
        | IntrinsicId::CatchUnwind
        | IntrinsicId::ConstEvalSelect
        | IntrinsicId::VariantCount => matches!(id.mem_effect(), MemEffect::Pure),
    }
}

fn resolve_const_eval_select_runtime_callee<'a>(
    func: &Func,
    args: &[ValueId],
    interns: &'a Interns,
) -> Option<&'a str> {
    let rt_arg = *args.get(2)?;
    let ty = func.ty(rt_arg)?;
    let peeled = interns.types.peeled(ty);
    let Some(TypeKind::FnDef {
        instance: Some(d), ..
    }) = interns.types.get(peeled).map(|desc| &desc.kind)
    else {
        return None;
    };
    interns.str(d.link_name)
}

fn drop_op_is_skipped_noop(
    func: &Func,
    interns: &Interns,
    heap: &crate::analysis::heap::HeapPlan,
    table: &BTreeMap<JsName, LinkItem>,
    root: &Root,
    path: &[Proj],
    target_name: &str,
) -> bool {
    (heap.native_string_enabled()
        && crate::analysis::heap::drop_targets_native_string(func, &interns.types, root, path))
        || crate::analysis::heap::drop_targets_noop_native_vec_for_heap(
            func,
            &interns.types,
            interns,
            root,
            path,
            heap,
        )
        || crate::analysis::heap::drop_targets_unboxed_box(func, &interns.types, heap, root, path)
        || table
            .get(target_name)
            .is_some_and(|item| heap.skips_hook(Some(item)))
}

enum InterceptedStdCallEffect<'a> {
    /// Natively lowered with zero user-Rust callbacks and zero panic paths.
    PureNonReentrant,
    /// Natively lowered with zero user-Rust callbacks, but may panic (bounds/capacity/UTF-16).
    NonReentrantMayThrow,
    /// Natively lowered `VecClear`/`VecTruncate`/`VecInsert` or `NativeRcDrop`/`NativeRcDecStrong`
    /// whose only potential re-entrant Rust execution is `drop_glue` on dropped elements (plus
    /// bounds/capacity panic when `may_throw` is set).
    ElemDrop { drop_glue: &'a str, may_throw: bool },
    /// Natively lowered `Rc<dyn Trait>` / `Arc<dyn Trait>` drop whose concrete `drop_in_place`
    /// targets can be resolved via the closed-world [`CellVtableIndex`].
    DynElemDrop { dyn_ty: TypeId },
    /// Natively lowered op that may invoke dynamic or unresolved user destructors (missing drop
    /// glue): fail closed as opaque.
    Opaque,
}

#[expect(
    clippy::too_many_arguments,
    reason = "classifies call-site native interceptions against heap plan, drop-glue index, drop-free facts, and panic-hook flag"
)]
fn classify_intercepted_std_call_effect<'a>(
    func: &Func,
    interns: &Interns,
    df: DropFreeProofCx<'_>,
    drop_glue_map: &'a BTreeMap<TypeId, String>,
    op_result: Option<ValueId>,
    std_op: StandardOperation,
    args: &[ValueId],
    has_custom_panic_hook: bool,
) -> Option<InterceptedStdCallEffect<'a>> {
    use crate::analysis::heap::{
        global_vec_elem_ty, ty_effectively_needs_drop_for_heap, vec_method_intercept,
        VecMethodIntercept,
    };
    use StandardOperation as SO;

    let heap = df.heap;
    let types = &interns.types;
    if let Some((peeled_vec_ty, guard)) =
        vec_method_intercept(func, types, interns, op_result, std_op, args)
    {
        let guard_ok = heap.native_vec_enabled()
            && heap.is_native_vec_ty(types, peeled_vec_ty)
            && match guard {
                VecMethodIntercept::NativeVec => true,
                VecMethodIntercept::NativeVecAndString => heap.native_string_enabled(),
            };
        if guard_ok {
            if matches!(std_op, SO::VecLen | SO::VecIsEmpty) {
                return Some(InterceptedStdCallEffect::PureNonReentrant);
            }
            if matches!(
                std_op,
                SO::VecShrinkToFit
                    | SO::VecFromElem
                    | SO::VecRemove
                    | SO::VecSwapRemove
                    | SO::VecSplitOff
                    | SO::VecAppend
                    | SO::VecResize
                    | SO::VecClone
                    | SO::SliceToVec
                    | SO::VecExtendFromSlice
            ) {
                return Some(InterceptedStdCallEffect::NonReentrantMayThrow);
            }
            if matches!(std_op, SO::VecClear | SO::VecTruncate | SO::VecInsert) {
                let vec_ty = args
                    .first()
                    .and_then(|&a| func.ty(a))
                    .and_then(|t| crate::lower::js::value::pointee_of(types, t))?;
                let elem_ty = global_vec_elem_ty(types, vec_ty)?;
                let may_throw = std_op == SO::VecInsert;
                if !ty_effectively_needs_drop_for_heap(types, elem_ty, heap, df.active_rcfree)
                    || payload_is_drop_free_with_dyn(
                        types,
                        elem_ty,
                        df.active_rcfree,
                        df.committed_native_types,
                        df.default_allocator,
                        heap,
                        df.local_noop_dyn,
                        df.local_count_observed_rc,
                    )
                {
                    return Some(if may_throw {
                        InterceptedStdCallEffect::NonReentrantMayThrow
                    } else {
                        InterceptedStdCallEffect::PureNonReentrant
                    });
                }
                if let Some(glue) = drop_glue_map.get(&elem_ty) {
                    return Some(InterceptedStdCallEffect::ElemDrop {
                        drop_glue: glue.as_str(),
                        may_throw,
                    });
                }
                return None;
            }
        }
    }

    if matches!(
        std_op,
        SO::F64FromStr
            | SO::F32FromStr
            | SO::BstrEq
            | SO::BstrCmp
            | SO::BstrStartsWith
            | SO::BstrEndsWith
            | SO::BstrContains
            | SO::BstrFindChar
            | SO::BstrRfindChar
            | SO::BstrFindStr
            | SO::BstrRfindStr
            | SO::StrLen
            | SO::StrIsCharBoundary
            | SO::StrStartsWith
            | SO::StrEndsWith
            | SO::StrFind
            | SO::StrRFind
            | SO::StrContains
            | SO::StrEq
            | SO::StrCmp
            | SO::StrStripPrefix
            | SO::StrStripSuffix
            | SO::StrTrim
            | SO::StrTrimStart
            | SO::StrTrimEnd
            | SO::StrGet
            | SO::StrPartialCmp
            | SO::StrIsAscii
            | SO::SliceIsAscii
            | SO::StrByteAt
            | SO::StrSliceUnchecked
    ) {
        return Some(InterceptedStdCallEffect::PureNonReentrant);
    }
    if std_op == SO::StrIndex {
        return Some(InterceptedStdCallEffect::NonReentrantMayThrow);
    }
    if heap.native_string_enabled() {
        if matches!(
            std_op,
            SO::StringAsStr | SO::StrToLowercase | SO::StrToUppercase
        ) {
            return Some(InterceptedStdCallEffect::PureNonReentrant);
        }
        if matches!(std_op, SO::StrFromUtf16 | SO::StrFromUtf16Lossy) {
            return Some(InterceptedStdCallEffect::NonReentrantMayThrow);
        }
    }
    if std_op == SO::VecAsSlice
        && heap.native_vec_enabled()
        && args
            .first()
            .and_then(|&a| func.ty(a))
            .and_then(|t| crate::lower::js::value::pointee_of(types, t))
            .is_some_and(|vt| heap.is_native_vec_ty(types, vt))
    {
        return Some(InterceptedStdCallEffect::PureNonReentrant);
    }
    if std_op == SO::BoxDrop
        && args
            .first()
            .and_then(|&a| func.ty(a))
            .and_then(|t| crate::lower::js::value::pointee_of(types, t))
            .is_some_and(|pt| heap.is_unboxed_box_ty(types, pt))
    {
        return Some(InterceptedStdCallEffect::PureNonReentrant);
    }
    if std_op.is_native_rc_or_weak() && heap.native_rc_enabled() {
        let active_native_rc = crate::analysis::heap::native_rc::classify_native_rc_call_target(
            func, types, op_result, std_op, args,
        )
        .is_some_and(|target| heap.is_native_rc_hook_target_active(types, target));
        if active_native_rc {
            if matches!(std_op, SO::NativeRcDrop | SO::NativeRcDecStrong) {
                let Some((pointee, slice_elem)) =
                    crate::analysis::heap::native_rc::native_rc_drop_elem_tys(
                        types,
                        std_op,
                        args.first().and_then(|&a| func.ty(a)),
                    )
                else {
                    return Some(InterceptedStdCallEffect::Opaque);
                };
                if matches!(
                    types.get(types.peeled(pointee)).map(|d| &d.kind),
                    Some(TypeKind::Dynamic { .. })
                ) {
                    if !ty_effectively_needs_drop_for_heap(types, pointee, heap, df.active_rcfree)
                        || payload_is_drop_free_with_dyn(
                            types,
                            pointee,
                            df.active_rcfree,
                            df.committed_native_types,
                            df.default_allocator,
                            heap,
                            df.local_noop_dyn,
                            df.local_count_observed_rc,
                        )
                    {
                        return Some(InterceptedStdCallEffect::PureNonReentrant);
                    }
                    return Some(InterceptedStdCallEffect::DynElemDrop { dyn_ty: pointee });
                }
                let check_ty = slice_elem.unwrap_or(pointee);
                if !ty_effectively_needs_drop_for_heap(types, check_ty, heap, df.active_rcfree)
                    || payload_is_drop_free_with_dyn(
                        types,
                        check_ty,
                        df.active_rcfree,
                        df.committed_native_types,
                        df.default_allocator,
                        heap,
                        df.local_noop_dyn,
                        df.local_count_observed_rc,
                    )
                {
                    return Some(InterceptedStdCallEffect::PureNonReentrant);
                }
                if let Some(glue) = drop_glue_map
                    .get(&pointee)
                    .or_else(|| slice_elem.and_then(|e| drop_glue_map.get(&e)))
                    .or_else(|| drop_glue_map.get(&types.peeled(check_ty)))
                {
                    return Some(InterceptedStdCallEffect::ElemDrop {
                        drop_glue: glue.as_str(),
                        may_throw: false,
                    });
                }
                return Some(InterceptedStdCallEffect::Opaque);
            }
            if matches!(
                std_op,
                SO::NativeRcDeref
                    | SO::NativeRcStrongCount
                    | SO::NativeRcWeakCount
                    | SO::NativeRcGetMutUnchecked
                    | SO::NativeRcIsUnique
                    | SO::NativeRcTryTake
                    | SO::NativeRcAsPtr
                    | SO::NativeRcIntoRaw
                    | SO::NativeRcFromRaw
                    | SO::NativeRcNewCyclicInit
                    | SO::NativeRcDowncastUnchecked
                    | SO::NativeWeakNew
                    | SO::NativeWeakDrop
                    | SO::NativeWeakStrongCount
                    | SO::NativeWeakWeakCount
                    | SO::NativeWeakPtrEq
                    | SO::NativeWeakAsPtr
                    | SO::NativeWeakIntoRaw
                    | SO::NativeWeakFromRaw
            ) {
                return Some(InterceptedStdCallEffect::PureNonReentrant);
            }
            return Some(InterceptedStdCallEffect::NonReentrantMayThrow);
        }
    }
    if std_op == SO::PanicHasCustomHook && !has_custom_panic_hook {
        return Some(InterceptedStdCallEffect::PureNonReentrant);
    }
    if std_op == SO::NoAllocShimMarker {
        return Some(InterceptedStdCallEffect::PureNonReentrant);
    }
    None
}

/// Classifies a foreign allocator shim / OOM error handler symbol under `default_allocator` and
/// `has_custom_panic_hook`. Handles both synthesized [`mires_object::item::SynthesizedItem::AllocShim`]
/// items (`Empty` / `Runtime` / `Forward`) and v0-mangled `__rust_alloc*` / `__rust_realloc` /
/// `__rust_dealloc` / `__rust_no_alloc_shim_is_unstable*` / `__rust_alloc_error_handler` symbols
/// emitted by `RawVec::grow_one` / `VecDeque::push_back_mut` under `Global` allocator.
///
/// Fails closed to [`HostCallEffect::Opaque`] for custom allocators (`!default_allocator` or
/// `AllocShimBody::Forward`) and for OOM handlers when `has_custom_panic_hook` is true.
fn classify_default_alloc_foreign_symbol(
    default_allocator: bool,
    has_custom_panic_hook: bool,
    table: &BTreeMap<JsName, LinkItem>,
    symbol: Option<&str>,
) -> HostCallEffect {
    let Some(s) = symbol else {
        return HostCallEffect::Opaque;
    };
    if let Some(item) = table.get(s) {
        if let Some(mires_object::item::SynthesizedItem::AllocShim { body, .. }) = &item.synthesized
        {
            return match body {
                mires_object::item::AllocShimBody::Empty => HostCallEffect::PureNonReentrant,
                mires_object::item::AllocShimBody::Runtime { member, .. } => {
                    if !default_allocator {
                        HostCallEffect::Opaque
                    } else if member == "alloc_error" {
                        if has_custom_panic_hook {
                            HostCallEffect::Opaque
                        } else {
                            HostCallEffect::NonReentrantMayThrow
                        }
                    } else if matches!(
                        member.as_str(),
                        "alloc" | "alloc_zeroed" | "realloc" | "dealloc"
                    ) {
                        HostCallEffect::PureNonReentrant
                    } else {
                        HostCallEffect::Opaque
                    }
                }
                mires_object::item::AllocShimBody::Forward { .. } => HostCallEffect::Opaque,
            };
        }
    }
    if !default_allocator {
        return HostCallEffect::Opaque;
    }
    if crate::analysis::ptr_world::is_raw_alloc_shim_name(s)
        || s.contains("__rust_no_alloc_shim_is_unstable")
    {
        HostCallEffect::PureNonReentrant
    } else if !has_custom_panic_hook && s.contains("__rust_alloc_error_handler") {
        HostCallEffect::NonReentrantMayThrow
    } else {
        HostCallEffect::Opaque
    }
}

/// Dense node index into the reachable call-effect graph for [`WorklistSolver`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct EffectFnIdx(u32);

impl Idx for EffectFnIdx {
    #[inline]
    fn new(idx: usize) -> Self {
        Self(idx as u32)
    }

    #[inline]
    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Join-semilattice element tracking transitive cell borrow effects of one reachable item.
#[derive(Clone, Default, Eq, PartialEq)]
struct FnBorrowEffect {
    opaque: bool,
    may_throw: bool,
    shared: BTreeSet<TypeId>,
    exclusive: BTreeSet<TypeId>,
}

impl FnBorrowEffect {
    fn is_non_bottom(&self) -> bool {
        self.opaque || self.may_throw || !self.shared.is_empty() || !self.exclusive.is_empty()
    }
}

impl Lattice for FnBorrowEffect {
    fn bottom() -> Self {
        Self::default()
    }

    fn join(&mut self, other: &Self) -> bool {
        let mut changed = false;
        if other.opaque && !self.opaque {
            self.opaque = true;
            changed = true;
        }
        if other.may_throw && !self.may_throw {
            self.may_throw = true;
            changed = true;
        }
        for &c in &other.shared {
            if self.shared.insert(c) {
                changed = true;
            }
        }
        for &c in &other.exclusive {
            if self.exclusive.insert(c) {
                changed = true;
            }
        }
        changed
    }
}

struct CallEffectGraphBuilder<'a, F> {
    reach: &'a ReachabilityCx<'a, F>,
    default_allocator: bool,
    has_custom_panic_hook: bool,
    has_unwinding_panic: bool,
    vtable_idx: &'a CellVtableIndex,
    fn_ptr_idx: &'a CellFnPtrIndex,
    collections: &'a BuiltinCollectionIndex,
    name_to_idx: HashMap<&'a str, EffectFnIdx>,
    callees: IndexVec<EffectFnIdx, Vec<EffectFnIdx>>,
    rev_callers: IndexVec<EffectFnIdx, Vec<EffectFnIdx>>,
    initial: IndexVec<EffectFnIdx, FnBorrowEffect>,
    non_opaque_diverging: BTreeSet<JsName>,
    diverging_panic_cache: HashMap<JsName, bool>,
}

fn is_known_native_js_global(name: &str) -> bool {
    matches!(
        name,
        "__rt"
            | "Map"
            | "Set"
            | "Array"
            | "Object"
            | "Reflect"
            | "Math"
            | "Number"
            | "BigInt"
            | "String"
            | "Boolean"
            | "Error"
            | "TypeError"
            | "RangeError"
            | "Uint8Array"
            | "Int8Array"
            | "Uint16Array"
            | "Int16Array"
            | "Uint32Array"
            | "Int32Array"
            | "Float32Array"
            | "Float64Array"
            | "BigInt64Array"
            | "BigUint64Array"
            | "Symbol"
            | "undefined"
            | "NaN"
            | "Infinity"
    )
}

/// Returns `true` for non-callable JS value bindings (`arguments`) or compiler-synthesized
/// module-scope immutable sentinel symbols (`$sn`, `$se`, `$er`, or collision-suffixed `$sn$N` /
/// `$se$N` / `$er$N`) that are not shadowed by any `LinkItem` in `table`.
fn is_known_native_value_ident(name: &str, table: &BTreeMap<JsName, LinkItem>) -> bool {
    if name == "arguments" {
        return true;
    }
    let is_sentinel = matches!(name, "$sn" | "$se" | "$er")
        || name
            .strip_prefix("$sn$")
            .or_else(|| name.strip_prefix("$se$"))
            .or_else(|| name.strip_prefix("$er$"))
            .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()));
    is_sentinel && !table.contains_key(name)
}

fn is_pure_native_js_ctor(name: &str) -> bool {
    matches!(
        name,
        "Map"
            | "Set"
            | "Array"
            | "Object"
            | "Error"
            | "TypeError"
            | "RangeError"
            | "Uint8Array"
            | "Int8Array"
            | "Uint16Array"
            | "Int16Array"
            | "Uint32Array"
            | "Int32Array"
            | "Float32Array"
            | "Float64Array"
            | "BigInt64Array"
            | "BigUint64Array"
    )
}

fn is_object_prototype_has_own_property_call(obj: &jsast::Expr, prop: &str) -> bool {
    if prop != "call" {
        return false;
    }
    let jsast::Expr::Member(proto, has_own) = obj else {
        return false;
    };
    if has_own != "hasOwnProperty" {
        return false;
    }
    let jsast::Expr::Member(root, proto_prop) = proto.as_ref() else {
        return false;
    };
    proto_prop == "prototype" && matches!(root.as_ref(), jsast::Expr::Ident(id) if id == "Object")
}

fn is_pure_native_js_static_method(ns: &str, prop: &str) -> bool {
    match ns {
        "Object" => matches!(
            prop,
            "create" | "keys" | "values" | "entries" | "assign" | "defineProperty" | "is"
        ),
        "Array" => matches!(prop, "from" | "isArray"),
        "Reflect" => prop == "deleteProperty",
        "Math" => true,
        "Number" => matches!(prop, "isNaN" | "isFinite" | "isInteger" | "isSafeInteger"),
        "BigInt" => matches!(prop, "asIntN" | "asUintN"),
        "String" => matches!(prop, "fromCharCode" | "fromCodePoint"),
        _ => false,
    }
}

fn is_pure_native_js_instance_method(prop: &str) -> bool {
    matches!(
        prop,
        "get"
            | "set"
            | "has"
            | "add"
            | "delete"
            | "clear"
            | "keys"
            | "values"
            | "entries"
            | "next"
            | "push"
            | "pop"
            | "slice"
            | "subarray"
            | "fill"
            | "copyWithin"
            | "charCodeAt"
            | "codePointAt"
            | "indexOf"
            | "includes"
            | "startsWith"
            | "endsWith"
            | "hasOwnProperty"
    )
}

fn native_rt_callback_arg_indices(helper: ShimHelper) -> &'static [usize] {
    if matches!(
        helper,
        ShimHelper::BtHas | ShimHelper::BtFind | ShimHelper::BtGet | ShimHelper::BtDel
    ) {
        &[2]
    } else if matches!(
        helper,
        ShimHelper::BtSet | ShimHelper::BtRange | ShimHelper::T1Clone
    ) {
        &[3]
    } else if matches!(
        helper,
        ShimHelper::BtClear | ShimHelper::BtClone | ShimHelper::BtIterDrop
    ) {
        &[1, 2]
    } else {
        &[]
    }
}

/// Classifies an `RCallee::Runtime { member, .. }` call for borrow-overlap / re-entrancy
/// analysis. Callback-invoking helpers and unknown members fail closed to `Opaque`; throwing
/// helpers propagate `NonReentrantMayThrow` for `Mutex`/`RwLock` poisoning; pure/non-reentrant
/// runtime helpers are `PureNonReentrant`.
fn classify_runtime_callee_effect(
    member: Option<&str>,
    has_custom_panic_hook: bool,
) -> HostCallEffect {
    let Some(m) = member else {
        return HostCallEffect::Opaque;
    };
    if m == ShimHelper::AllocError.js_name() {
        return if has_custom_panic_hook {
            HostCallEffect::Opaque
        } else {
            HostCallEffect::NonReentrantMayThrow
        };
    }
    if m == ShimHelper::JsPanicError.js_name() {
        return HostCallEffect::NonReentrantMayThrow;
    }
    let Some(helper) = ShimHelper::from_name(m) else {
        if mires_runtime::rt_helper::MathHelper::from_name(m).is_some() {
            return HostCallEffect::PureNonReentrant;
        }
        return HostCallEffect::Opaque;
    };
    if matches!(
        helper,
        ShimHelper::JsCatchUnwind
            | ShimHelper::HostAdd
            | ShimHelper::HostSpawn
            | ShimHelper::HostTry
            | ShimHelper::HostFuturePromise
            | ShimHelper::CbScoped
            | ShimHelper::CbScopedMut
            | ShimHelper::CbScopedOnce
            | ShimHelper::BoxRef
            | ShimHelper::BoxMut
            | ShimHelper::BoxDrop
            | ShimHelper::BoxReplace
            | ShimHelper::CbReplace
            | ShimHelper::ArrRepeatFn
            | ShimHelper::SliceSortVal
            | ShimHelper::SliceSortInd
            | ShimHelper::BtHas
            | ShimHelper::BtFind
            | ShimHelper::BtGet
            | ShimHelper::BtSet
            | ShimHelper::BtDel
            | ShimHelper::BtRange
            | ShimHelper::BtClear
            | ShimHelper::BtClone
            | ShimHelper::BtIterDrop
            | ShimHelper::T1Clone
    ) {
        HostCallEffect::Opaque
    } else if helper.effects().may_throw() {
        HostCallEffect::NonReentrantMayThrow
    } else {
        HostCallEffect::PureNonReentrant
    }
}

fn item_returns_never(item: &LinkItem) -> bool {
    let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) else {
        return false;
    };
    matches!(
        interns
            .types
            .get(interns.types.peeled(sig.result))
            .map(|d| &d.kind),
        Some(TypeKind::Never)
    )
}

impl<'a, F: Borrow<Func>> CallEffectGraphBuilder<'a, F> {
    fn add_edge(&mut self, caller: EffectFnIdx, callee: EffectFnIdx) {
        if caller == callee {
            return;
        }
        let rev = &mut self.rev_callers[callee];
        if rev.last().copied() != Some(caller) {
            rev.push(caller);
        }
        let fwd = &mut self.callees[caller];
        if !fwd.contains(&callee) {
            fwd.push(callee);
        }
    }

    fn check_diverging_panic_op(
        &self,
        callee_func: &Func,
        interns: &Interns,
        op: &mires_jir_ssa::repr::Op,
        visited: &mut BTreeSet<&'a str>,
        work: &mut VecDeque<&'a str>,
    ) -> bool {
        match &op.kind {
            OpKind::Host { payload, .. } => {
                classify_host_payload_effect(payload, interns) != HostCallEffect::Opaque
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                if let CallSemantic::Host(payload) = semantic {
                    return classify_host_payload_effect(payload, interns)
                        != HostCallEffect::Opaque;
                }
                if let CallSemantic::Standard(std_op) = semantic {
                    if let Some(eff) = classify_intercepted_std_call_effect(
                        callee_func,
                        interns,
                        self.reach.drop_free_cx(),
                        self.reach.cx.drop_glue,
                        op.result,
                        *std_op,
                        args,
                        self.has_custom_panic_hook,
                    ) {
                        return match eff {
                            InterceptedStdCallEffect::PureNonReentrant
                            | InterceptedStdCallEffect::NonReentrantMayThrow => true,
                            InterceptedStdCallEffect::Opaque
                            | InterceptedStdCallEffect::DynElemDrop { .. } => false,
                            InterceptedStdCallEffect::ElemDrop { drop_glue, .. } => {
                                if self
                                    .reach
                                    .table
                                    .get(drop_glue)
                                    .is_some_and(|it| self.reach.cx.heap.skips_hook(Some(it)))
                                {
                                    return true;
                                }
                                let Some((target_key, _)) =
                                    self.reach.table.get_key_value(drop_glue)
                                else {
                                    return false;
                                };
                                if visited.insert(target_key.as_str()) {
                                    work.push_back(target_key.as_str());
                                }
                                true
                            }
                        };
                    }
                }
                match callee {
                    RCallee::Runtime { member, .. } => {
                        interns.str(*member) != Some(ShimHelper::JsPanicError.js_name())
                    }
                    RCallee::Nop => true,
                    RCallee::Foreign { symbol, .. }
                        if matches!(
                            classify_default_alloc_foreign_symbol(
                                self.default_allocator,
                                self.has_custom_panic_hook,
                                self.reach.table,
                                interns.str(*symbol),
                            ),
                            HostCallEffect::PureNonReentrant | HostCallEffect::NonReentrantMayThrow
                        ) =>
                    {
                        true
                    }
                    RCallee::Foreign { symbol, .. } => {
                        let Some((target_key, target_item)) = interns
                            .str(*symbol)
                            .and_then(|sym| self.reach.table.get_key_value(sym))
                        else {
                            return false;
                        };
                        if target_item.kind != ItemKind::Fn {
                            return false;
                        }
                        if visited.insert(target_key.as_str()) {
                            work.push_back(target_key.as_str());
                        }
                        true
                    }
                    RCallee::Direct { link_name, .. } => {
                        let Some((target_key, _)) = interns
                            .str(*link_name)
                            .and_then(|sym| self.reach.table.get_key_value(sym))
                        else {
                            return false;
                        };
                        if visited.insert(target_key.as_str()) {
                            work.push_back(target_key.as_str());
                        }
                        true
                    }
                    RCallee::Virtual { .. } | RCallee::Indirect { .. } => false,
                }
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            OpKind::Drop {
                root,
                path,
                glue: DropGlue::Direct(d),
            } => interns.str(d.link_name).is_some_and(|s| {
                drop_op_is_skipped_noop(
                    callee_func,
                    interns,
                    self.reach.cx.heap,
                    self.reach.table,
                    root,
                    path,
                    s,
                )
            }),
            OpKind::Drop {
                glue: DropGlue::Dynamic,
                ..
            } => false,
            OpKind::Intrinsic { name, args, .. } => {
                let iname = interns.str(*name).unwrap_or("");
                if iname == "const_eval_select" {
                    let Some(target_str) =
                        resolve_const_eval_select_runtime_callee(callee_func, args, interns)
                    else {
                        return false;
                    };
                    let Some((target_key, _)) = self.reach.table.get_key_value(target_str) else {
                        return false;
                    };
                    if visited.insert(target_key.as_str()) {
                        work.push_back(target_key.as_str());
                    }
                    true
                } else {
                    is_pure_non_borrowing_intrinsic(iname)
                }
            }
            OpKind::NativeRc(_) => false,
            OpKind::NativeVec(_) => false,
            OpKind::SoaVec(_) => false,
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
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
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => true,
        }
    }

    fn is_non_opaque_diverging_panic_callee(&mut self, s: &str) -> bool {
        // Under a custom panic hook or unwinding panics, an unanalyzed diverging callee could
        // invoke arbitrary user callbacks or unwind through destructors whose borrow effects
        // were not scanned into the effect graph.
        if self.has_custom_panic_hook || self.has_unwinding_panic {
            return false;
        }
        if let Some(&cached) = self.diverging_panic_cache.get(s) {
            return cached;
        }
        let Some((root_key, root_item)) = self.reach.table.get_key_value(s) else {
            return false;
        };
        if root_item.kind != ItemKind::Fn || !item_returns_never(root_item) {
            return false;
        }

        // Coinductive transitive fixpoint over direct (and internal table-fn foreign) callees
        // starting from `root_key`: every transitively reachable callee must be borrow-free,
        // non-opaque, and drop-free (no virtual/indirect calls, no external non-alloc foreign
        // calls, no non-noop drops, no opaque host/intrinsics, no active cell/rc ops, and no
        // unwinding `js_panic_error`). Call sites still record `may_throw = true` so
        // `Mutex`/`RwLock` unwind-poisoning remains sound.
        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut work: VecDeque<&str> = VecDeque::new();
        visited.insert(root_key.as_str());
        work.push_back(root_key.as_str());
        let mut ok = true;

        'bfs: while let Some(cur) = work.pop_front() {
            if let Some(&cached) = self.diverging_panic_cache.get(cur) {
                if cached {
                    continue;
                }
                ok = false;
                break;
            }
            let view = self.reach.view;
            if view
                .discovery
                .supported_cell_items
                .get(cur)
                .is_some_and(|info| view.active_cell.contains(&info.cell_ty))
                || view
                    .discovery
                    .supported_rc_items
                    .get(cur)
                    .is_some_and(|info| view.active_rc.contains(&info.rc_ty))
                || self.reach.existing_bodies.contains_key(cur)
            {
                ok = false;
                break;
            }
            let Some(item) = self.reach.table.get(cur) else {
                ok = false;
                break;
            };
            if item.kind != ItemKind::Fn {
                ok = false;
                break;
            }
            if crate::analysis::heap::is_dead_native_hook_item(self.reach.cx.heap, item)
                || item.jir.semantic()
                    == Some(BodySemantic::Standard(
                        StandardOperation::PanicHasCustomHook,
                    ))
            {
                continue;
            }
            if item.jir.semantic()
                == Some(BodySemantic::Standard(StandardOperation::PanicHookInstall))
            {
                ok = false;
                break;
            }
            let Some(interns) = item.jir.interns() else {
                ok = false;
                break;
            };
            let callee_func: Option<&Func> = self
                .reach
                .existing_ssa_bodies
                .get(cur)
                .map(VerifiedFunc::as_func)
                .or_else(|| {
                    self.reach
                        .funcs
                        .get(cur)
                        .and_then(|r| r.as_ref().ok().map(Borrow::borrow))
                });
            let Some(callee_func) = callee_func else {
                if item.jir.semantic() == Some(BodySemantic::PanicImpl)
                    && item.refs.is_empty()
                    && item_returns_never(item)
                {
                    continue;
                }
                ok = false;
                break;
            };
            let live_blocks = live_blocks_with_const_switches(
                callee_func,
                self.reach.table,
                interns,
                func_returns_never(callee_func, &interns.types),
                true,
            );
            for (bi, block) in callee_func.blocks.iter().enumerate() {
                if !live_blocks[bi] {
                    continue;
                }
                for op in block.all_ops() {
                    if !self.check_diverging_panic_op(
                        callee_func,
                        interns,
                        op,
                        &mut visited,
                        &mut work,
                    ) {
                        ok = false;
                        break 'bfs;
                    }
                }
            }
        }

        self.diverging_panic_cache.insert(root_key.clone(), ok);
        if ok {
            self.non_opaque_diverging.insert(root_key.clone());
            for v in visited {
                if let Some((k, v_item)) = self.reach.table.get_key_value(v) {
                    if item_returns_never(v_item) {
                        self.diverging_panic_cache.insert(k.clone(), true);
                        self.non_opaque_diverging.insert(k.clone());
                    }
                }
            }
        }
        ok
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive OpKind/RCallee call-effect scanner for borrow-overlap graph"
    )]
    fn scan_func_ops(
        &mut self,
        idx: EffectFnIdx,
        func_name: &str,
        func: &Func,
        interns: &Interns,
    ) -> (bool, bool) {
        let heap = self.reach.cx.heap;
        let table = self.reach.table;
        let live_blocks = live_blocks_with_const_switches(
            func,
            table,
            interns,
            func_returns_never(func, &interns.types),
            !self.has_custom_panic_hook,
        );
        let mut val_provs: Option<HashMap<ValueId, CollectionProv>> = None;
        let mut is_opaque = false;
        let mut may_throw = false;
        for (bi, block) in func.blocks.iter().enumerate() {
            if !live_blocks[bi] {
                continue;
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if let CallSemantic::Host(payload) = semantic {
                            if let Some((callee_name, drop_glue)) = resolve_box_borrow_targets(
                                func,
                                interns,
                                payload,
                                args,
                                self.reach.item_id_to_name,
                                self.reach.cx.drop_glue,
                                self.reach.drop_free_cx(),
                            ) {
                                may_throw = true;
                                if let Some(&target_idx) = self.name_to_idx.get(callee_name) {
                                    self.add_edge(idx, target_idx);
                                } else if !table.get(callee_name).is_some_and(|it| {
                                    crate::analysis::heap::is_dead_native_hook_item(heap, it)
                                }) {
                                    is_opaque = true;
                                }
                                if let Some(dg) = drop_glue {
                                    if let Some(&dg_idx) = self.name_to_idx.get(dg) {
                                        self.add_edge(idx, dg_idx);
                                    } else if !table
                                        .get(dg)
                                        .is_some_and(|it| heap.skips_hook(Some(it)))
                                    {
                                        is_opaque = true;
                                    }
                                }
                                continue;
                            }
                            match classify_host_payload_with_collections(
                                func_name,
                                func,
                                interns,
                                self.collections,
                                payload,
                                args,
                                op.result,
                                &mut val_provs,
                            ) {
                                HostCallEffect::PureNonReentrant => {}
                                HostCallEffect::NonReentrantMayThrow => may_throw = true,
                                HostCallEffect::Opaque => is_opaque = true,
                            }
                            continue;
                        }
                        if let CallSemantic::Standard(std_op) = semantic {
                            if let Some(eff) = classify_intercepted_std_call_effect(
                                func,
                                interns,
                                self.reach.drop_free_cx(),
                                self.reach.cx.drop_glue,
                                op.result,
                                *std_op,
                                args,
                                self.has_custom_panic_hook,
                            ) {
                                match eff {
                                    InterceptedStdCallEffect::PureNonReentrant => {}
                                    InterceptedStdCallEffect::NonReentrantMayThrow => {
                                        may_throw = true;
                                    }
                                    InterceptedStdCallEffect::Opaque => {
                                        is_opaque = true;
                                    }
                                    InterceptedStdCallEffect::ElemDrop {
                                        drop_glue,
                                        may_throw: op_may_throw,
                                    } => {
                                        if op_may_throw {
                                            may_throw = true;
                                        }
                                        if let Some(&target_idx) = self.name_to_idx.get(drop_glue) {
                                            self.add_edge(idx, target_idx);
                                        } else if !table
                                            .get(drop_glue)
                                            .is_some_and(|it| heap.skips_hook(Some(it)))
                                        {
                                            is_opaque = true;
                                        }
                                    }
                                    InterceptedStdCallEffect::DynElemDrop { dyn_ty } => {
                                        if let Some(targets) = self.vtable_idx.resolve_drop_targets(
                                            table,
                                            &interns.types,
                                            dyn_ty,
                                        ) {
                                            for s in targets {
                                                if let Some(&target_idx) = self.name_to_idx.get(s) {
                                                    self.add_edge(idx, target_idx);
                                                } else if !table
                                                    .get(s)
                                                    .is_some_and(|it| heap.skips_hook(Some(it)))
                                                {
                                                    is_opaque = true;
                                                }
                                            }
                                        } else {
                                            is_opaque = true;
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                        match callee {
                            RCallee::Direct { link_name, .. } => {
                                let Some(s) = interns.str(*link_name) else {
                                    is_opaque = true;
                                    continue;
                                };
                                match classify_extern_wrapper_call(
                                    func_name,
                                    func,
                                    interns,
                                    self.collections,
                                    s,
                                    args,
                                    op.result,
                                    &mut val_provs,
                                ) {
                                    HostCallEffect::PureNonReentrant => continue,
                                    HostCallEffect::NonReentrantMayThrow => {
                                        may_throw = true;
                                        continue;
                                    }
                                    HostCallEffect::Opaque => {}
                                }
                                if let Some(&target_idx) = self.name_to_idx.get(s) {
                                    self.add_edge(idx, target_idx);
                                } else if table.get(s).is_some_and(|callee_item| {
                                    crate::analysis::heap::is_dead_native_hook_item(
                                        heap,
                                        callee_item,
                                    )
                                }) {
                                    // Dead native hook is never called at runtime.
                                } else if self.is_non_opaque_diverging_panic_callee(s) {
                                    may_throw = true;
                                } else {
                                    is_opaque = true;
                                }
                            }
                            RCallee::Virtual { slot, receiver } => {
                                if let Some(targets) = self.vtable_idx.resolve_targets(
                                    table,
                                    &interns.types,
                                    *slot,
                                    *receiver,
                                ) {
                                    for s in targets {
                                        if let Some(&target_idx) = self.name_to_idx.get(s) {
                                            self.add_edge(idx, target_idx);
                                        } else if !table.get(s).is_some_and(|callee_item| {
                                            crate::analysis::heap::is_dead_native_hook_item(
                                                heap,
                                                callee_item,
                                            )
                                        }) {
                                            is_opaque = true;
                                        }
                                    }
                                } else {
                                    is_opaque = true;
                                }
                            }
                            RCallee::Runtime { member, .. } => {
                                match classify_runtime_callee_effect(
                                    interns.str(*member),
                                    self.has_custom_panic_hook,
                                ) {
                                    HostCallEffect::PureNonReentrant => {}
                                    HostCallEffect::NonReentrantMayThrow => may_throw = true,
                                    HostCallEffect::Opaque => is_opaque = true,
                                }
                            }
                            RCallee::Nop => {}
                            RCallee::Foreign { symbol, .. } => {
                                let sym = interns.str(*symbol);
                                match classify_default_alloc_foreign_symbol(
                                    self.default_allocator,
                                    self.has_custom_panic_hook,
                                    table,
                                    sym,
                                ) {
                                    HostCallEffect::PureNonReentrant => {}
                                    HostCallEffect::NonReentrantMayThrow => {
                                        may_throw = true;
                                    }
                                    HostCallEffect::Opaque => {
                                        let Some(s) = sym else {
                                            is_opaque = true;
                                            continue;
                                        };
                                        if let Some(&target_idx) = self.name_to_idx.get(s) {
                                            if table.get(s).is_some_and(|i| i.kind == ItemKind::Fn)
                                            {
                                                self.add_edge(idx, target_idx);
                                            } else {
                                                is_opaque = true;
                                            }
                                        } else if self.is_non_opaque_diverging_panic_callee(s) {
                                            may_throw = true;
                                        } else {
                                            is_opaque = true;
                                        }
                                    }
                                }
                            }
                            RCallee::Indirect {
                                function,
                                signature,
                            } => {
                                if let Some(s) =
                                    resolve_local_const_fn_callee(func, interns, table, *function)
                                {
                                    if let Some(&target_idx) = self.name_to_idx.get(s) {
                                        self.add_edge(idx, target_idx);
                                    } else if table.get(s).is_some_and(|callee_item| {
                                        crate::analysis::heap::is_dead_native_hook_item(
                                            heap,
                                            callee_item,
                                        )
                                    }) {
                                    } else if self.is_non_opaque_diverging_panic_callee(s) {
                                        may_throw = true;
                                    } else {
                                        is_opaque = true;
                                    }
                                } else if let Some(targets) = self.fn_ptr_idx.resolve_targets(
                                    &interns.types,
                                    interns,
                                    *signature,
                                ) {
                                    for s in targets {
                                        if let Some(&target_idx) = self.name_to_idx.get(s) {
                                            self.add_edge(idx, target_idx);
                                        } else if table.get(s).is_some_and(|callee_item| {
                                            crate::analysis::heap::is_dead_native_hook_item(
                                                heap,
                                                callee_item,
                                            )
                                        }) {
                                        } else if self.is_non_opaque_diverging_panic_callee(s) {
                                            may_throw = true;
                                        } else {
                                            is_opaque = true;
                                        }
                                    }
                                } else {
                                    is_opaque = true;
                                }
                            }
                        }
                    }
                    OpKind::Drop { root, path, glue } => {
                        is_opaque |= self.scan_drop_op(idx, func, interns, root, path, glue);
                    }
                    OpKind::Host { payload, args } => {
                        if let Some((callee_name, drop_glue)) = resolve_box_borrow_targets(
                            func,
                            interns,
                            payload,
                            args,
                            self.reach.item_id_to_name,
                            self.reach.cx.drop_glue,
                            self.reach.drop_free_cx(),
                        ) {
                            may_throw = true;
                            if let Some(&target_idx) = self.name_to_idx.get(callee_name) {
                                self.add_edge(idx, target_idx);
                            } else if !table.get(callee_name).is_some_and(|it| {
                                crate::analysis::heap::is_dead_native_hook_item(heap, it)
                            }) {
                                is_opaque = true;
                            }
                            if let Some(dg) = drop_glue {
                                if let Some(&dg_idx) = self.name_to_idx.get(dg) {
                                    self.add_edge(idx, dg_idx);
                                } else if !table.get(dg).is_some_and(|it| heap.skips_hook(Some(it)))
                                {
                                    is_opaque = true;
                                }
                            }
                            continue;
                        }
                        match classify_host_payload_with_collections(
                            func_name,
                            func,
                            interns,
                            self.collections,
                            payload,
                            args,
                            op.result,
                            &mut val_provs,
                        ) {
                            HostCallEffect::PureNonReentrant => {}
                            HostCallEffect::NonReentrantMayThrow => may_throw = true,
                            HostCallEffect::Opaque => is_opaque = true,
                        }
                    }
                    OpKind::Assert { .. } => {
                        may_throw = true;
                    }
                    OpKind::Intrinsic {
                        name: iname,
                        args,
                        fallback,
                        ..
                    } => {
                        let (intr_opaque, intr_throw) = self.scan_intrinsic_op(
                            idx,
                            func,
                            interns,
                            *iname,
                            args,
                            fallback.as_ref(),
                        );
                        is_opaque |= intr_opaque;
                        may_throw |= intr_throw;
                    }
                    OpKind::NativeRc(rc) => {
                        if rc.effects().calls_unknown() {
                            is_opaque = true;
                        }
                        if rc.may_unwind() {
                            may_throw = true;
                        }
                    }
                    OpKind::NativeVec(nv) => {
                        if nv.effects().calls_unknown() {
                            is_opaque = true;
                        }
                        if nv.may_unwind() {
                            may_throw = true;
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        if soa.effects().calls_unknown() {
                            is_opaque = true;
                        }
                        if soa.may_unwind() {
                            may_throw = true;
                        }
                    }
                    // Local SSA ops cannot invoke arbitrary callees or acquire cell borrows.
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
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
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
        }
        (is_opaque, may_throw)
    }

    fn scan_drop_op(
        &mut self,
        idx: EffectFnIdx,
        func: &Func,
        interns: &Interns,
        root: &Root,
        path: &[Proj],
        glue: &DropGlue,
    ) -> bool {
        let heap = self.reach.cx.heap;
        let table = self.reach.table;
        match glue {
            DropGlue::None => false,
            DropGlue::Direct(d) => {
                let Some(s) = interns.str(d.link_name) else {
                    return true;
                };
                if drop_op_is_skipped_noop(func, interns, heap, table, root, path, s) {
                    return false;
                }
                if let Some(&target_idx) = self.name_to_idx.get(s) {
                    self.add_edge(idx, target_idx);
                    false
                } else {
                    true
                }
            }
            DropGlue::Dynamic => {
                let Some(dyn_ty) = extract_dropped_dyn_ty(func, &interns.types, root, path) else {
                    return true;
                };
                let Some(targets) =
                    self.vtable_idx
                        .resolve_drop_targets(table, &interns.types, dyn_ty)
                else {
                    return true;
                };
                let mut any_opaque = false;
                for s in targets {
                    if let Some(&target_idx) = self.name_to_idx.get(s) {
                        self.add_edge(idx, target_idx);
                    } else if !table.get(s).is_some_and(|it| heap.skips_hook(Some(it))) {
                        any_opaque = true;
                    }
                }
                any_opaque
            }
        }
    }

    fn scan_intrinsic_op(
        &mut self,
        idx: EffectFnIdx,
        func: &Func,
        interns: &Interns,
        iname: mires_object::jir::interns::StrId,
        args: &[ValueId],
        fallback: Option<&mires_object::jir::semantic::DirectItemRef>,
    ) -> (bool, bool) {
        let heap = self.reach.cx.heap;
        let table = self.reach.table;
        let iname_str = interns.str(iname).unwrap_or("");
        if iname_str == "const_eval_select" {
            let Some(target_str) = resolve_const_eval_select_runtime_callee(func, args, interns)
            else {
                return (true, false);
            };
            if let Some(&target_idx) = self.name_to_idx.get(target_str) {
                self.add_edge(idx, target_idx);
                return (false, false);
            }
            if table.get(target_str).is_some_and(|callee_item| {
                crate::analysis::heap::is_dead_native_hook_item(heap, callee_item)
            }) {
                return (false, false);
            }
            if self.is_non_opaque_diverging_panic_callee(target_str) {
                return (false, true);
            }
            return (true, false);
        }
        if is_pure_non_borrowing_intrinsic(iname_str) {
            return (false, false);
        }
        if let Some(d) = fallback {
            if let Some(&target_idx) = interns
                .str(d.link_name)
                .and_then(|s| self.name_to_idx.get(s))
            {
                self.add_edge(idx, target_idx);
                return (false, false);
            }
        }
        (true, false)
    }

    fn record_native_rust_ident(
        &mut self,
        idx: EffectFnIdx,
        ident: &str,
        require_known: bool,
    ) -> (bool, bool) {
        if let Some(&target_idx) = self.name_to_idx.get(ident) {
            self.add_edge(idx, target_idx);
            return (false, false);
        }
        if self.reach.table.get(ident).is_some_and(|callee_item| {
            crate::analysis::heap::is_dead_native_hook_item(self.reach.cx.heap, callee_item)
        }) {
            return (false, false);
        }
        if self.is_non_opaque_diverging_panic_callee(ident) {
            return (false, true);
        }
        if require_known || self.reach.table.contains_key(ident) {
            return (true, false);
        }
        (false, false)
    }

    /// Exhaustive, iterative JS AST call-effect scanner for committed [`NativeBody`] items.
    ///
    /// - Pure JS collection/array/object/math/typed-array ops and non-callback `__rt.*` helpers
    ///   have zero `RefCell` borrow effects (while propagating `may_throw` for `Stmt::Throw` and
    ///   throwing runtime helpers such as `__rt._cap_overflow` so `Mutex`/`RwLock` unwind
    ///   poisoning remains sound).
    /// - Any Rust callee referenced directly or via `.forEach(...)` / `__rt.bt_*` / `__rt.t1_clone`
    ///   (such as `drop_glue` or `V::clone`) is added as an exact edge in the call-effect graph.
    /// - Dynamic calls (parameters, local variables, computed callees, `Expr::Raw`, unknown
    ///   methods/runtime helpers, or callback-invoking host helpers) fail closed to `opaque = true`.
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive iterative JS AST scanner over Stmt and Expr variants without wildcard fallthrough"
    )]
    fn scan_native_body_effects(&mut self, idx: EffectFnIdx, native: &NativeBody) {
        let mut local_bindings: BTreeSet<&str> =
            native.parameters.iter().map(String::as_str).collect();
        // Pass 1: collect all lexical bindings (let/const/params/catch/arrow) iteratively so
        // local JS variables never collide with Rust item names and dynamic calls to locals/params
        // fail closed.
        {
            let mut b_stmts: Vec<&jsast::Stmt> = native.statements.iter().collect();
            let mut b_exprs: Vec<&jsast::Expr> = Vec::new();
            while let Some(stmt) = b_stmts.pop() {
                match stmt {
                    jsast::Stmt::ExprStmt(e) | jsast::Stmt::Throw(e) => b_exprs.push(e),
                    jsast::Stmt::Let(name, init) => {
                        local_bindings.insert(name.as_str());
                        if let Some(e) = init {
                            b_exprs.push(e);
                        }
                    }
                    jsast::Stmt::Lets(decls) => {
                        for (name, init) in decls {
                            local_bindings.insert(name.as_str());
                            if let Some(e) = init {
                                b_exprs.push(e);
                            }
                        }
                    }
                    jsast::Stmt::Const(name, init) => {
                        local_bindings.insert(name.as_str());
                        b_exprs.push(init);
                    }
                    jsast::Stmt::Return(expr) => {
                        if let Some(e) = expr {
                            b_exprs.push(e);
                        }
                    }
                    jsast::Stmt::If(cond, then_b, else_b) => {
                        b_exprs.push(cond);
                        b_stmts.extend(then_b.iter());
                        if let Some(eb) = else_b {
                            b_stmts.extend(eb.iter());
                        }
                    }
                    jsast::Stmt::Switch(disc, cases) => {
                        b_exprs.push(disc);
                        for case in cases {
                            b_exprs.extend(case.tests());
                            b_stmts.extend(case.body().iter());
                        }
                    }
                    jsast::Stmt::Labeled(_, inner) => b_stmts.push(inner),
                    jsast::Stmt::LoopForever(body) | jsast::Stmt::Block(body) => {
                        b_stmts.extend(body.iter());
                    }
                    jsast::Stmt::While(cond, body) => {
                        b_exprs.push(cond);
                        b_stmts.extend(body.iter());
                    }
                    jsast::Stmt::TryCatch {
                        body,
                        binding,
                        handler,
                    } => {
                        local_bindings.insert(binding.as_str());
                        b_stmts.extend(body.iter());
                        b_stmts.extend(handler.iter());
                    }
                    jsast::Stmt::FunctionDecl { name, params, body } => {
                        local_bindings.insert(name.as_str());
                        local_bindings.extend(params.iter().map(String::as_str));
                        b_stmts.extend(body.iter());
                    }
                    jsast::Stmt::Continue(_)
                    | jsast::Stmt::Break(_)
                    | jsast::Stmt::Import { .. }
                    | jsast::Stmt::Comment(_)
                    | jsast::Stmt::Loc(_) => {}
                }
                while let Some(expr) = b_exprs.pop() {
                    match expr {
                        jsast::Expr::Arrow(params, body) => {
                            local_bindings.extend(params.iter().map(String::as_str));
                            match body {
                                jsast::ArrowBody::Expr(e) => b_exprs.push(e),
                                jsast::ArrowBody::Block(stmts) => b_stmts.extend(stmts.iter()),
                            }
                        }
                        jsast::Expr::Member(obj, _) | jsast::Expr::Unary(_, obj) => {
                            b_exprs.push(obj);
                        }
                        jsast::Expr::Index(a, b) | jsast::Expr::Binary(_, a, b) => {
                            b_exprs.push(a);
                            b_exprs.push(b);
                        }
                        jsast::Expr::Call(callee, args) | jsast::Expr::New(callee, args) => {
                            b_exprs.push(callee);
                            for a in args {
                                b_exprs.push(a.expr());
                            }
                        }
                        jsast::Expr::Assign(target, val)
                        | jsast::Expr::CompoundAssign(_, target, val) => {
                            match target {
                                jsast::AssignTarget::Ident(_) => {}
                                jsast::AssignTarget::Member { object, .. } => b_exprs.push(object),
                                jsast::AssignTarget::Index(obj, ix) => {
                                    b_exprs.push(obj);
                                    b_exprs.push(ix);
                                }
                            }
                            b_exprs.push(val);
                        }
                        jsast::Expr::Cond(c, t, e) => {
                            b_exprs.push(c);
                            b_exprs.push(t);
                            b_exprs.push(e);
                        }
                        jsast::Expr::Object(entries) => {
                            for (_, v) in entries {
                                b_exprs.push(v);
                            }
                        }
                        jsast::Expr::Array(elems) => {
                            for el in elems {
                                b_exprs.push(el.expr());
                            }
                        }
                        jsast::Expr::Seq(xs) => b_exprs.extend(xs.iter()),
                        jsast::Expr::Num(_)
                        | jsast::Expr::BigInt(_)
                        | jsast::Expr::Str(_)
                        | jsast::Expr::Bool(_)
                        | jsast::Expr::Undefined
                        | jsast::Expr::Null
                        | jsast::Expr::Ident(_)
                        | jsast::Expr::Raw(_) => {}
                    }
                }
            }
        }

        // Pass 2: verify every statement and expression iteratively.
        let mut is_opaque = false;
        let mut may_throw = false;
        let mut stmt_stack: Vec<&jsast::Stmt> = native.statements.iter().collect();
        let mut expr_stack: Vec<&jsast::Expr> = Vec::new();
        while let Some(stmt) = stmt_stack.pop() {
            match stmt {
                jsast::Stmt::ExprStmt(e) => expr_stack.push(e),
                jsast::Stmt::Throw(e) => {
                    may_throw = true;
                    expr_stack.push(e);
                }
                jsast::Stmt::Let(_, init) => {
                    if let Some(e) = init {
                        expr_stack.push(e);
                    }
                }
                jsast::Stmt::Lets(decls) => {
                    for (_, init) in decls {
                        if let Some(e) = init {
                            expr_stack.push(e);
                        }
                    }
                }
                jsast::Stmt::Const(_, init) => expr_stack.push(init),
                jsast::Stmt::Return(expr) => {
                    if let Some(e) = expr {
                        expr_stack.push(e);
                    }
                }
                jsast::Stmt::If(cond, then_b, else_b) => {
                    expr_stack.push(cond);
                    stmt_stack.extend(then_b.iter());
                    if let Some(eb) = else_b {
                        stmt_stack.extend(eb.iter());
                    }
                }
                jsast::Stmt::Switch(disc, cases) => {
                    expr_stack.push(disc);
                    for case in cases {
                        expr_stack.extend(case.tests());
                        stmt_stack.extend(case.body().iter());
                    }
                }
                jsast::Stmt::Labeled(_, inner) => stmt_stack.push(inner),
                jsast::Stmt::LoopForever(body) | jsast::Stmt::Block(body) => {
                    stmt_stack.extend(body.iter());
                }
                jsast::Stmt::While(cond, body) => {
                    expr_stack.push(cond);
                    stmt_stack.extend(body.iter());
                }
                jsast::Stmt::TryCatch { body, handler, .. } => {
                    stmt_stack.extend(body.iter());
                    stmt_stack.extend(handler.iter());
                }
                jsast::Stmt::FunctionDecl { .. } | jsast::Stmt::Import { .. } => {
                    is_opaque = true;
                }
                jsast::Stmt::Continue(_)
                | jsast::Stmt::Break(_)
                | jsast::Stmt::Comment(_)
                | jsast::Stmt::Loc(_) => {}
            }

            while let Some(expr) = expr_stack.pop() {
                match expr {
                    jsast::Expr::Raw(_) => {
                        is_opaque = true;
                    }
                    jsast::Expr::Ident(id) => {
                        let name = id.as_str();
                        if !local_bindings.contains(name)
                            && !is_known_native_js_global(name)
                            && !is_known_native_value_ident(name, self.reach.table)
                        {
                            let (opq, thr) = self.record_native_rust_ident(idx, name, false);
                            is_opaque |= opq;
                            may_throw |= thr;
                        }
                    }
                    jsast::Expr::New(callee, args) => {
                        for a in args {
                            expr_stack.push(a.expr());
                        }
                        let ctor_ok = matches!(
                            callee.as_ref(),
                            jsast::Expr::Ident(ctor)
                                if !local_bindings.contains(ctor.as_str())
                                    && is_pure_native_js_ctor(ctor.as_str())
                        );
                        if !ctor_ok {
                            is_opaque = true;
                        }
                    }
                    jsast::Expr::Call(callee, args) => {
                        for a in args {
                            expr_stack.push(a.expr());
                        }
                        match callee.as_ref() {
                            jsast::Expr::Member(obj, prop) if matches!(obj.as_ref(), jsast::Expr::Ident(id) if id == "__rt") =>
                            {
                                match ShimHelper::from_name(prop.as_str()) {
                                    None => is_opaque = true,
                                    Some(ShimHelper::AllocError) => {
                                        if self.has_custom_panic_hook {
                                            is_opaque = true;
                                        } else {
                                            may_throw = true;
                                        }
                                    }
                                    Some(
                                        ShimHelper::JsCatchUnwind
                                        | ShimHelper::HostAdd
                                        | ShimHelper::HostSpawn
                                        | ShimHelper::HostTry
                                        | ShimHelper::HostFuturePromise
                                        | ShimHelper::CbScoped
                                        | ShimHelper::CbScopedMut
                                        | ShimHelper::CbScopedOnce
                                        | ShimHelper::BoxRef
                                        | ShimHelper::BoxMut
                                        | ShimHelper::BoxDrop
                                        | ShimHelper::BoxReplace
                                        | ShimHelper::CbReplace
                                        | ShimHelper::ArrRepeatFn
                                        | ShimHelper::SliceSortVal
                                        | ShimHelper::SliceSortInd,
                                    ) => {
                                        is_opaque = true;
                                    }
                                    Some(h) if !native_rt_callback_arg_indices(h).is_empty() => {
                                        for &cb_idx in native_rt_callback_arg_indices(h) {
                                            let Some(cb_arg) = args.get(cb_idx) else {
                                                continue;
                                            };
                                            if matches!(
                                                cb_arg,
                                                jsast::ArgOrElem::Value(
                                                    jsast::Expr::Null
                                                        | jsast::Expr::Undefined
                                                        | jsast::Expr::Num(_)
                                                        | jsast::Expr::Bool(_)
                                                        | jsast::Expr::Str(_)
                                                        | jsast::Expr::Arrow(_, _)
                                                )
                                            ) {
                                                // Safe literal or inline arrow (arrow body walked via `args`).
                                            } else if let jsast::ArgOrElem::Value(
                                                jsast::Expr::Ident(cb_id),
                                            ) = cb_arg
                                            {
                                                if local_bindings.contains(cb_id.as_str()) {
                                                    is_opaque = true;
                                                } else {
                                                    let (opq, thr) = self.record_native_rust_ident(
                                                        idx,
                                                        cb_id.as_str(),
                                                        true,
                                                    );
                                                    is_opaque |= opq;
                                                    may_throw |= thr;
                                                }
                                            } else {
                                                is_opaque = true;
                                            }
                                        }
                                        if h.effects().may_throw() {
                                            may_throw = true;
                                        }
                                    }
                                    Some(h) => {
                                        if h.effects().may_throw() {
                                            may_throw = true;
                                        }
                                    }
                                }
                            }
                            jsast::Expr::Member(obj, prop)
                                if is_object_prototype_has_own_property_call(obj, prop) => {}
                            jsast::Expr::Member(obj, prop)
                                if matches!(
                                    obj.as_ref(),
                                    jsast::Expr::Ident(ns)
                                        if !local_bindings.contains(ns.as_str())
                                            && is_pure_native_js_static_method(
                                                ns.as_str(),
                                                prop.as_str(),
                                            )
                                ) => {}
                            jsast::Expr::Member(obj, prop) => {
                                expr_stack.push(obj);
                                if prop == "forEach" {
                                    match args.as_slice() {
                                        [jsast::ArgOrElem::Value(jsast::Expr::Arrow(_, _))] => {}
                                        [jsast::ArgOrElem::Value(jsast::Expr::Ident(cb_id))]
                                            if !local_bindings.contains(cb_id.as_str()) =>
                                        {
                                            let (opq, thr) = self.record_native_rust_ident(
                                                idx,
                                                cb_id.as_str(),
                                                true,
                                            );
                                            is_opaque |= opq;
                                            may_throw |= thr;
                                        }
                                        _ => is_opaque = true,
                                    }
                                } else if !is_pure_native_js_instance_method(prop.as_str()) {
                                    is_opaque = true;
                                }
                            }
                            jsast::Expr::Ident(callee_id) => {
                                let name = callee_id.as_str();
                                if local_bindings.contains(name) {
                                    is_opaque = true;
                                } else if !matches!(
                                    name,
                                    "Number" | "BigInt" | "String" | "Boolean"
                                ) {
                                    let (opq, thr) = self.record_native_rust_ident(idx, name, true);
                                    is_opaque |= opq;
                                    may_throw |= thr;
                                }
                            }
                            jsast::Expr::Num(_)
                            | jsast::Expr::BigInt(_)
                            | jsast::Expr::Str(_)
                            | jsast::Expr::Bool(_)
                            | jsast::Expr::Undefined
                            | jsast::Expr::Null
                            | jsast::Expr::Index(_, _)
                            | jsast::Expr::Call(_, _)
                            | jsast::Expr::New(_, _)
                            | jsast::Expr::Unary(_, _)
                            | jsast::Expr::Binary(_, _, _)
                            | jsast::Expr::Assign(_, _)
                            | jsast::Expr::CompoundAssign(_, _, _)
                            | jsast::Expr::Cond(_, _, _)
                            | jsast::Expr::Object(_)
                            | jsast::Expr::Array(_)
                            | jsast::Expr::Arrow(_, _)
                            | jsast::Expr::Seq(_)
                            | jsast::Expr::Raw(_) => {
                                is_opaque = true;
                            }
                        }
                    }
                    jsast::Expr::Arrow(_, body) => match body {
                        jsast::ArrowBody::Expr(e) => expr_stack.push(e),
                        jsast::ArrowBody::Block(stmts) => stmt_stack.extend(stmts.iter()),
                    },
                    jsast::Expr::Member(obj, _) | jsast::Expr::Unary(_, obj) => {
                        expr_stack.push(obj);
                    }
                    jsast::Expr::Index(a, b) | jsast::Expr::Binary(_, a, b) => {
                        expr_stack.push(a);
                        expr_stack.push(b);
                    }
                    jsast::Expr::Assign(target, val)
                    | jsast::Expr::CompoundAssign(_, target, val) => {
                        match target {
                            jsast::AssignTarget::Ident(_) => {}
                            jsast::AssignTarget::Member { object, .. } => expr_stack.push(object),
                            jsast::AssignTarget::Index(obj, ix) => {
                                expr_stack.push(obj);
                                expr_stack.push(ix);
                            }
                        }
                        expr_stack.push(val);
                    }
                    jsast::Expr::Cond(c, t, e) => {
                        expr_stack.push(c);
                        expr_stack.push(t);
                        expr_stack.push(e);
                    }
                    jsast::Expr::Object(entries) => {
                        for (_, v) in entries {
                            expr_stack.push(v);
                        }
                    }
                    jsast::Expr::Array(elems) => {
                        for el in elems {
                            expr_stack.push(el.expr());
                        }
                    }
                    jsast::Expr::Seq(xs) => expr_stack.extend(xs.iter()),
                    jsast::Expr::Num(_)
                    | jsast::Expr::BigInt(_)
                    | jsast::Expr::Str(_)
                    | jsast::Expr::Bool(_)
                    | jsast::Expr::Undefined
                    | jsast::Expr::Null => {}
                }
            }
        }
        if is_opaque {
            self.initial[idx].opaque = true;
        }
        if may_throw {
            self.initial[idx].may_throw = true;
        }
    }

    fn scan_item(&mut self, idx: EffectFnIdx, name: &JsName) {
        let view = self.reach.view;
        let discovery = view.discovery;
        if let Some(info) = discovery.supported_rc_items.get(name) {
            if view.active_rc.contains(&info.rc_ty) {
                if view.active_rc_counted.contains(&info.rc_ty) {
                    if matches!(
                        info.op,
                        RcOpKind::Drop | RcOpKind::DropGlue | RcOpKind::MakeMut
                    ) && !self.reach.rc_counted_drop_is_noop.contains(&info.rc_ty)
                    {
                        if let Some(glue) = discovery
                            .rc_candidates
                            .get(&info.rc_ty)
                            .and_then(|c| c.elem_drop_glue.as_ref())
                        {
                            if let Some(&target_idx) = self.name_to_idx.get(glue.as_str()) {
                                self.add_edge(idx, target_idx);
                            } else {
                                self.initial[idx].opaque = true;
                            }
                        } else {
                            self.initial[idx].opaque = true;
                        }
                    }
                    if info.op == RcOpKind::MakeMut {
                        if let Some(RcMakeMutClone::Call(clone_fn)) = &info.make_mut_clone {
                            if let Some(&target_idx) = self.name_to_idx.get(clone_fn.as_str()) {
                                self.add_edge(idx, target_idx);
                            } else {
                                self.initial[idx].opaque = true;
                            }
                        }
                    }
                }
                return;
            }
        }
        if let Some(info) = discovery.supported_cell_items.get(name) {
            if view.active_cell.contains(&info.cell_ty) {
                match info.op {
                    CellOpKind::Borrow | CellOpKind::TryBorrow => {
                        self.initial[idx].shared.insert(info.cell_ty);
                    }
                    CellOpKind::BorrowMut | CellOpKind::TryBorrowMut | CellOpKind::Replace => {
                        self.initial[idx].exclusive.insert(info.cell_ty);
                    }
                    CellOpKind::DropGlue
                        if !self.reach.cell_drop_is_noop.contains(&info.cell_ty) =>
                    {
                        if let Some(glue) = discovery
                            .cell_candidates
                            .get(&info.cell_ty)
                            .and_then(|c| c.elem_drop_glue.as_ref())
                        {
                            if let Some(&target_idx) = self.name_to_idx.get(glue.as_str()) {
                                self.add_edge(idx, target_idx);
                            } else {
                                self.initial[idx].opaque = true;
                            }
                        }
                    }
                    // Non-borrowing cell/guard ops and no-op cell drop glues have no borrow effect.
                    CellOpKind::New
                    | CellOpKind::IntoInner
                    | CellOpKind::GetMut
                    | CellOpKind::IsPoisoned
                    | CellOpKind::ClearPoison
                    | CellOpKind::RefDeref
                    | CellOpKind::RefMutDeref
                    | CellOpKind::RefMutDerefMut
                    | CellOpKind::GuardDropGlue
                    | CellOpKind::GuardResultDropGlue
                    | CellOpKind::DropGlue => {}
                }
                return;
            }
        }
        if let Some(native) = self.reach.existing_bodies.get(name) {
            self.scan_native_body_effects(idx, native);
            return;
        }
        let Some(item) = self.reach.table.get(name) else {
            self.initial[idx].opaque = true;
            return;
        };
        if matches!(
            item.synthesized,
            Some(mires_object::item::SynthesizedItem::AllocShim { .. })
        ) {
            match classify_default_alloc_foreign_symbol(
                self.default_allocator,
                self.has_custom_panic_hook,
                self.reach.table,
                Some(name.as_str()),
            ) {
                HostCallEffect::PureNonReentrant => {}
                HostCallEffect::NonReentrantMayThrow => self.initial[idx].may_throw = true,
                HostCallEffect::Opaque => self.initial[idx].opaque = true,
            }
            return;
        }
        let heap = self.reach.cx.heap;
        if crate::analysis::heap::is_dead_native_hook_item(heap, item) {
            return;
        }
        if let Some(elem_ty) = crate::analysis::heap::native_vec_drop_glue_elem(heap, item) {
            if let Some(interns) = item.jir.interns() {
                if let Some(&target_idx) = self
                    .reach
                    .cx
                    .drop_glue
                    .get(&elem_ty)
                    .or_else(|| self.reach.cx.drop_glue.get(&interns.types.peeled(elem_ty)))
                    .and_then(|g| self.name_to_idx.get(g.as_str()))
                {
                    self.add_edge(idx, target_idx);
                }
            }
            return;
        }
        let Some(func): Option<&Func> = self
            .reach
            .existing_ssa_bodies
            .get(name)
            .map(VerifiedFunc::as_func)
            .or_else(|| {
                self.reach
                    .funcs
                    .get(name)
                    .and_then(|r| r.as_ref().ok().map(Borrow::borrow))
            })
        else {
            if item.jir.body_ref().and_then(|b| b.fn_signature()).is_some() {
                if item.jir.semantic() == Some(BodySemantic::PanicImpl)
                    && item.refs.is_empty()
                    && !self.has_custom_panic_hook
                    && !self.has_unwinding_panic
                {
                    self.initial[idx].may_throw = true;
                } else {
                    self.initial[idx].opaque = true;
                }
            }
            return;
        };
        let Some(interns) = item.jir.interns() else {
            self.initial[idx].opaque = true;
            return;
        };
        let (is_opaque, may_throw) = self.scan_func_ops(idx, item.name.as_str(), func, interns);
        if is_opaque {
            self.initial[idx].opaque = true;
        }
        if may_throw {
            self.initial[idx].may_throw = true;
        }
    }
}

impl<F: Borrow<Func>> ReachabilityCx<'_, F> {
    fn build_builtin_collection_index(
        &self,
        reachable: &BTreeSet<JsName>,
        vtable_idx: &CellVtableIndex,
        fn_ptr_idx: &CellFnPtrIndex,
    ) -> BuiltinCollectionIndex {
        let mut index = BuiltinCollectionIndex::default();
        let mut ssa_funcs: Vec<(&JsName, &LinkItem, &Func, &Interns)> = Vec::new();
        let mut escaped_fns: BTreeSet<JsName> = BTreeSet::new();
        for seed in crate::analysis::reach::root_seeds(self.table, self.cx.opts.roots(), false) {
            escaped_fns.insert(seed);
        }

        for name in reachable {
            let Some(item) = self.table.get(name) else {
                index.world_opaque = true;
                return index;
            };
            if item.linkage.is_exported() || item.linkage.is_root() {
                escaped_fns.insert(name.clone());
            }
            if let Some(native) = self.existing_bodies.get(name) {
                for ident in crate::analysis::reach::native_body_idents(native) {
                    if self.table.contains_key(ident.as_str()) {
                        escaped_fns.insert(JsName::new(ident));
                    }
                }
                for r in &item.refs {
                    escaped_fns.insert(r.clone());
                }
                continue;
            }
            if crate::analysis::heap::is_dead_native_hook_item(self.cx.heap, item)
                || crate::analysis::heap::native_vec_drop_glue_elem(self.cx.heap, item).is_some()
                || self
                    .view
                    .discovery
                    .supported_rc_items
                    .get(name)
                    .is_some_and(|i| self.view.active_rc.contains(&i.rc_ty))
                || self
                    .view
                    .discovery
                    .supported_cell_items
                    .get(name)
                    .is_some_and(|i| self.view.active_cell.contains(&i.cell_ty))
            {
                for r in &item.refs {
                    escaped_fns.insert(r.clone());
                }
                continue;
            }
            let func_opt: Option<&Func> = self
                .existing_ssa_bodies
                .get(name)
                .map(VerifiedFunc::as_func)
                .or_else(|| {
                    self.funcs
                        .get(name)
                        .and_then(|r| r.as_ref().ok().map(Borrow::borrow))
                });
            match (func_opt, item.jir.interns()) {
                (Some(func), Some(interns)) => {
                    ssa_funcs.push((name, item, func, interns));
                }
                (None, Some(interns)) => {
                    for r in &item.refs {
                        escaped_fns.insert(r.clone());
                    }
                    if let Some(body) = item.jir.body() {
                        match body {
                            Body::Static(st) => {
                                let mut links = BTreeSet::new();
                                collect_const_tree_links(&st.init, interns, &mut links);
                                for target in links {
                                    escaped_fns.insert(JsName::new(target.to_owned()));
                                }
                                mark_all_adt_fields_top(
                                    &interns.types,
                                    st.ty,
                                    false,
                                    &mut index.field_prov,
                                );
                            }
                            Body::Vtable(vt) => {
                                if let Some(dg) = &vt.drop_in_place {
                                    if let Some(s) = interns.str(dg.link_name) {
                                        escaped_fns.insert(JsName::new(s.to_owned()));
                                    }
                                }
                                for m in &vt.methods {
                                    if let VtableMethod::Method(r) = m {
                                        if let Some(s) = interns.str(r.link_name) {
                                            escaped_fns.insert(JsName::new(s.to_owned()));
                                        }
                                    }
                                }
                            }
                            Body::Function(fn_body) => {
                                for &ty in fn_body
                                    .signature
                                    .arguments
                                    .iter()
                                    .chain(std::iter::once(&fn_body.signature.result))
                                {
                                    mark_all_adt_fields_top(
                                        &interns.types,
                                        ty,
                                        item.linkage.is_exported() || item.linkage.is_root(),
                                        &mut index.field_prov,
                                    );
                                }
                            }
                        }
                    }
                }
                _ => {
                    if item.kind == ItemKind::Fn {
                        index.world_opaque = true;
                        return index;
                    }
                }
            }
        }

        // Pass 1: identify thin `#[js_extern]` wrappers and 0-arg built-in collection ctors
        // (plus up to 4 hops of pure Rust forwarding wrappers around 0-arg ctors).
        for &(name, _, func, interns) in &ssa_funcs {
            if let Some((desc, arity)) = match_single_extern_wrapper(func, interns) {
                if let Some(kind) = classify_zero_arg_collection_ctor(&desc, arity) {
                    index.fn_ret_prov.insert(name.clone(), kind);
                }
                index.extern_wrappers.insert(name.clone(), (desc, arity));
            }
        }
        for _ in 0..4 {
            let mut added = Vec::new();
            for &(name, _, func, interns) in &ssa_funcs {
                if index.fn_ret_prov.contains_key(name)
                    || !func
                        .sig
                        .arguments
                        .iter()
                        .all(|&ty| interns.types.is_zst(ty))
                {
                    continue;
                }
                if let Some(kind) = match_zero_arg_ctor_forwarder(func, interns, &index.fn_ret_prov)
                {
                    added.push((name.clone(), kind));
                }
            }
            if added.is_empty() {
                break;
            }
            for (n, k) in added {
                index.fn_ret_prov.insert(n, k);
            }
        }

        // Pass 2: identify monomorphized `Option::get_or_insert_with`-shaped lazy initializers.
        for &(name, _, func, interns) in &ssa_funcs {
            if let Some(kind) = match_option_collection_init_fn(func, interns, &index.fn_ret_prov) {
                index.option_init_fns.insert(name.clone(), kind);
            }
        }

        // Pass 3: closed-world struct-field provenance scan for `JsValue` / `Option<JsValue>` fields.
        for &(_, item, func, interns) in &ssa_funcs {
            scan_func_collection_field_provs(
                item,
                func,
                interns,
                &index.fn_ret_prov,
                &index.option_init_fns,
                &mut index.field_prov,
            );
        }

        // Pass 4: closed-world interprocedural parameter provenance for strictly internal,
        // non-escaped functions (e.g. `elements(nodes: NodeList)` called solely with results of
        // `querySelectorAll`). Fails closed whenever any indirect/virtual/foreign/const/boundary
        // escape is possible.
        if !vtable_idx.world_opaque && !fn_ptr_idx.world_opaque {
            compute_builtin_collection_param_prov(
                &ssa_funcs,
                fn_ptr_idx,
                &mut escaped_fns,
                &mut index,
            );
        }
        index
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "closed-world escape filter plus 2-round monotone parameter provenance join"
)]
fn compute_builtin_collection_param_prov(
    ssa_funcs: &[(&JsName, &LinkItem, &Func, &Interns)],
    fn_ptr_idx: &CellFnPtrIndex,
    escaped_fns: &mut BTreeSet<JsName>,
    index: &mut BuiltinCollectionIndex,
) {
    for targets in fn_ptr_idx.targets.values() {
        for t in targets {
            escaped_fns.insert(t.clone());
        }
    }
    let mut ssa_arities: BTreeMap<&str, usize> = BTreeMap::new();
    let mut ssa_js_val_params: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for &(name, _, func, interns) in ssa_funcs {
        if func.sig.abi.spread.is_some() {
            escaped_fns.insert(name.clone());
        }
        ssa_arities.insert(name.as_str(), func.sig.arguments.len());
        let js_params: Vec<usize> = func
            .sig
            .arguments
            .iter()
            .enumerate()
            .filter_map(|(i, &ty)| is_host_js_value_ty(&interns.types, ty).then_some(i))
            .collect();
        if !js_params.is_empty() {
            ssa_js_val_params.insert(name.as_str(), js_params);
        }
    }
    for &(_, _, func, interns) in ssa_funcs {
        let cfg_live = cfg_reachable_blocks(func);
        for (bi, block) in func.blocks.iter().enumerate() {
            if !cfg_live[bi] {
                continue;
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Const(c) => {
                        let mut links = BTreeSet::new();
                        collect_const_tree_links(c, interns, &mut links);
                        for target in links {
                            escaped_fns.insert(JsName::new(target.to_owned()));
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion | CastKind::Transmute,
                        from,
                        to,
                        ..
                    } => {
                        let from_kind = interns
                            .types
                            .get(interns.types.peeled(*from))
                            .map(|d| &d.kind);
                        match from_kind {
                            Some(TypeKind::FnDef { instance, .. }) => {
                                if let Some(sym) =
                                    instance.as_ref().and_then(|r| interns.str(r.link_name))
                                {
                                    escaped_fns.insert(JsName::new(sym.to_owned()));
                                } else {
                                    return;
                                }
                            }
                            Some(TypeKind::Closure {
                                fn_pointer_shim, ..
                            }) => {
                                if let Some(r) = fn_pointer_shim {
                                    if let Some(sym) = interns.str(r.link_name) {
                                        escaped_fns.insert(JsName::new(sym.to_owned()));
                                    } else {
                                        return;
                                    }
                                } else if fn_ptr_key_of(&interns.types, interns, *to).is_some() {
                                    return;
                                }
                            }
                            Some(
                                TypeKind::Bool
                                | TypeKind::Char
                                | TypeKind::Integer { .. }
                                | TypeKind::Float(_)
                                | TypeKind::Str
                                | TypeKind::Never
                                | TypeKind::Tuple(_)
                                | TypeKind::Array { .. }
                                | TypeKind::Slice(_)
                                | TypeKind::Reference { .. }
                                | TypeKind::RawPointer { .. }
                                | TypeKind::FnPtr { .. }
                                | TypeKind::Dynamic { .. }
                                | TypeKind::Adt { .. }
                                | TypeKind::Coroutine(_)
                                | TypeKind::CoroutineClosure { .. }
                                | TypeKind::Foreign(_)
                                | TypeKind::Pattern(_)
                                | TypeKind::Opaque,
                            )
                            | None => {
                                if matches!(
                                    op.kind,
                                    OpKind::Cast {
                                        kind: CastKind::PointerCoercion,
                                        ..
                                    }
                                ) && fn_ptr_key_of(&interns.types, interns, *to).is_some()
                                    && fn_ptr_key_of(&interns.types, interns, *from).is_none()
                                {
                                    return;
                                }
                            }
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct(d),
                        ..
                    } => {
                        if let Some(s) = interns.str(d.link_name) {
                            escaped_fns.insert(JsName::new(s.to_owned()));
                        }
                    }
                    OpKind::Host {
                        payload: HostPayload::Marker { helpers, .. },
                        ..
                    } => {
                        for (_, helper_ref) in helpers {
                            if let Some(s) = interns.str(helper_ref.link_name) {
                                escaped_fns.insert(JsName::new(s.to_owned()));
                            }
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Foreign { symbol, .. },
                        ..
                    } => {
                        if let Some(s) = interns.str(*symbol) {
                            escaped_fns.insert(JsName::new(s.to_owned()));
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic,
                        ..
                    } => {
                        if let CallSemantic::Host(HostPayload::Marker { helpers, .. }) = semantic {
                            for (_, helper_ref) in helpers {
                                if let Some(s) = interns.str(helper_ref.link_name) {
                                    escaped_fns.insert(JsName::new(s.to_owned()));
                                }
                            }
                        }
                        if let Some(s) = interns.str(*link_name) {
                            if matches!(semantic, CallSemantic::Host(_))
                                || ssa_arities.get(s).is_some_and(|&arity| arity != args.len())
                            {
                                escaped_fns.insert(JsName::new(s.to_owned()));
                            }
                        }
                    }
                    OpKind::Copy(_)
                    | OpKind::Move(_)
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
                    | OpKind::VtableEq { .. } => {}
                }
            }
        }
    }
    // Compute the exact set of SSA functions reachable via live direct calls from `escaped_fns`
    // (exports, roots, vtables, fn-ptrs, statics, consts, drop glues, host markers, and non-SSA
    // items). Stale pre-inlining `item.refs` entries with zero live callers cannot execute and
    // must not spuriously poison internal callees' parameter provenance.
    let ssa_by_name: BTreeMap<&str, (&Func, &Interns)> = ssa_funcs
        .iter()
        .map(|&(name, _, func, interns)| (name.as_str(), (func, interns)))
        .collect();
    let mut live_ssa_callers: BTreeSet<&str> = BTreeSet::new();
    let mut bfs: VecDeque<&str> = VecDeque::new();
    for esc in escaped_fns.iter() {
        if let Some((&k, _)) = ssa_by_name.get_key_value(esc.as_str()) {
            if live_ssa_callers.insert(k) {
                bfs.push_back(k);
            }
        }
    }
    while let Some(cur) = bfs.pop_front() {
        let Some(&(func, interns)) = ssa_by_name.get(cur) else {
            continue;
        };
        let cfg_live = cfg_reachable_blocks(func);
        for (bi, block) in func.blocks.iter().enumerate() {
            if !cfg_live[bi] {
                continue;
            }
            for op in block.all_ops() {
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } = &op.kind
                {
                    if let Some(target_str) = interns.str(*link_name) {
                        if let Some((&k, _)) = ssa_by_name.get_key_value(target_str) {
                            if live_ssa_callers.insert(k) {
                                bfs.push_back(k);
                            }
                        }
                    }
                }
            }
        }
    }

    for _ in 0..2 {
        let mut param_accum: BTreeMap<(JsName, usize), CollectionProv> = BTreeMap::new();
        for &(caller_name, _, caller_func, caller_interns) in ssa_funcs {
            if !live_ssa_callers.contains(caller_name.as_str()) {
                continue;
            }
            let cfg_live = cfg_reachable_blocks(caller_func);
            let mut caller_provs: Option<HashMap<ValueId, CollectionProv>> = None;
            for (bi, block) in caller_func.blocks.iter().enumerate() {
                if !cfg_live[bi] {
                    continue;
                }
                for op in block.all_ops() {
                    let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic,
                        ..
                    } = &op.kind
                    else {
                        continue;
                    };
                    if matches!(semantic, CallSemantic::Host(_)) {
                        continue;
                    }
                    let Some(callee_str) = caller_interns.str(*link_name) else {
                        continue;
                    };
                    if escaped_fns.contains(callee_str) {
                        continue;
                    }
                    let Some(js_params) = ssa_js_val_params.get(callee_str) else {
                        continue;
                    };
                    let provs = caller_provs.get_or_insert_with(|| {
                        infer_func_collection_provs(
                            caller_name.as_str(),
                            caller_func,
                            caller_interns,
                            index,
                        )
                    });
                    for &param_idx in js_params {
                        let p = args
                            .get(param_idx)
                            .and_then(|arg| provs.get(arg).copied())
                            .unwrap_or(CollectionProv::Top);
                        let key = (JsName::new(callee_str.to_owned()), param_idx);
                        let cur = param_accum
                            .get(&key)
                            .copied()
                            .unwrap_or(CollectionProv::Bottom);
                        param_accum.insert(key, cur.join(p));
                    }
                }
            }
        }
        let mut next_param_prov: BTreeMap<JsName, BTreeMap<usize, BuiltinCollectionKind>> =
            BTreeMap::new();
        for ((fn_name, param_idx), prov) in param_accum {
            if let CollectionProv::Exact(kind) = prov {
                next_param_prov
                    .entry(fn_name)
                    .or_default()
                    .insert(param_idx, kind);
            }
        }
        if next_param_prov == index.fn_param_prov {
            break;
        }
        index.fn_param_prov = next_param_prov;
    }
}

fn join_field_prov(
    field_prov: &mut BTreeMap<(DefinitionId, u32), CollectionProv>,
    key: (DefinitionId, u32),
    p: CollectionProv,
) {
    let cur = field_prov
        .get(&key)
        .copied()
        .unwrap_or(CollectionProv::Bottom);
    field_prov.insert(key, cur.join(p));
}

fn match_zero_arg_ctor_forwarder(
    func: &Func,
    interns: &Interns,
    fn_ret_prov: &BTreeMap<JsName, BuiltinCollectionKind>,
) -> Option<BuiltinCollectionKind> {
    let types = &interns.types;
    if func.blocks.is_empty()
        || func.blocks.len() > 4
        || !func.sig.arguments.iter().all(|&ty| types.is_zst(ty))
    {
        return None;
    }
    let mut vals: HashMap<ValueId, BuiltinCollectionKind> = HashMap::new();
    let mut cur_bb = RBlockId(0);
    let mut visited: BTreeSet<RBlockId> = BTreeSet::new();
    let ret_v = loop {
        if !visited.insert(cur_bb) {
            return None;
        }
        let block = &func.blocks[cur_bb];
        for op in &block.plain_ops {
            match &op.kind {
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: s,
                    ..
                } => {
                    if let (Some(r), Some(&k)) = (op.result, vals.get(s)) {
                        vals.insert(r, k);
                    }
                }
                OpKind::Aggregate { ty, fields, .. }
                    if fields.len() == 1
                        && types.get(*ty).is_some_and(|d| d.js.transparent.is_some())
                        && is_host_js_value_ty(types, *ty) =>
                {
                    if let (Some(r), Some(&k)) = (op.result, vals.get(&fields[0])) {
                        vals.insert(r, k);
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } if args
                    .iter()
                    .all(|&a| func.ty(a).is_some_and(|t| types.is_zst(t))) =>
                {
                    let kind = if let CallSemantic::Host(payload) = semantic {
                        if !args.is_empty() {
                            return None;
                        }
                        decode_extern_descriptor(interns, payload)
                            .and_then(|d| classify_zero_arg_collection_ctor(&d, 0))?
                    } else if let RCallee::Direct { link_name, .. } = callee {
                        *interns.str(*link_name).and_then(|s| fn_ret_prov.get(s))?
                    } else {
                        return None;
                    };
                    if let Some(r) = op.result {
                        vals.insert(r, kind);
                    }
                }
                OpKind::Host { payload, args } if args.is_empty() => {
                    let kind = decode_extern_descriptor(interns, payload)
                        .and_then(|d| classify_zero_arg_collection_ctor(&d, 0))?;
                    if let Some(r) = op.result {
                        vals.insert(r, kind);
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
        match &block.term {
            RTerm::Return(Some(v)) => break *v,
            RTerm::Goto(next) => {
                let next_params = &func.blocks[next.block].params;
                if next.args.len() != next_params.len() {
                    return None;
                }
                for (&arg, &param) in next.args.iter().zip(next_params) {
                    if let Some(&k) = vals.get(&arg) {
                        vals.insert(param, k);
                    }
                }
                cur_bb = next.block;
            }
            RTerm::Invoke { op, normal, unwind } => {
                if !is_pure_unwind_block(func, unwind.block) {
                    return None;
                }
                let raw_op = op.as_op();
                let kind = if let OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } = &raw_op.kind
                {
                    if !args.is_empty() {
                        return None;
                    }
                    if let CallSemantic::Host(payload) = semantic {
                        decode_extern_descriptor(interns, payload)
                            .and_then(|d| classify_zero_arg_collection_ctor(&d, 0))?
                    } else if let RCallee::Direct { link_name, .. } = callee {
                        *interns.str(*link_name).and_then(|s| fn_ret_prov.get(s))?
                    } else {
                        return None;
                    }
                } else if let OpKind::Host { payload, args } = &raw_op.kind {
                    if !args.is_empty() {
                        return None;
                    }
                    decode_extern_descriptor(interns, payload)
                        .and_then(|d| classify_zero_arg_collection_ctor(&d, 0))?
                } else {
                    return None;
                };
                if let Some(r) = raw_op.result {
                    vals.insert(r, kind);
                }
                let next_params = &func.blocks[normal.block].params;
                if normal.args.len() != next_params.len() {
                    return None;
                }
                for (&arg, &param) in normal.args.iter().zip(next_params) {
                    if let Some(&k) = vals.get(&arg) {
                        vals.insert(param, k);
                    }
                }
                cur_bb = normal.block;
            }
            RTerm::Return(None) | RTerm::Switch { .. } | RTerm::Throw(_) | RTerm::Unreachable => {
                return None
            }
        }
    };
    vals.get(&ret_v).copied()
}

/// True when a `Transmute` or `PtrToPtr` cast cannot forge or overwrite any `JsValue` /
/// `Option<JsValue>` struct field (same-element pointer/niche wrapper cast, cast to ZST pointer,
/// pointer-to-address integer cast, dangling alignment-to-`NonNull`, or allocator/dealloc byte
/// pointer casts).
fn is_harmless_collection_field_cast(
    func: &Func,
    interns: &Interns,
    op_result: Option<ValueId>,
    kind: &CastKind,
    (from, to): (TypeId, TypeId),
    alloc_non_zeroed: bool,
) -> bool {
    let types = &interns.types;
    if !matches!(kind, CastKind::Transmute | CastKind::PtrToPtr) {
        return false;
    }
    if let (Some((ea, a_raw)), Some((eb, b_raw))) = (
        ptr_or_niche_option_elem(types, from),
        ptr_or_niche_option_elem(types, to),
    ) {
        if ea == eb
            || (a_raw && b_raw && same_struct_up_to_maybe_uninit(types, ea, eb))
            || (a_raw == b_raw && same_struct_layout_up_to_zst_markers(types, ea, eb, 0))
        {
            return true;
        }
        if a_raw && b_raw && types.is_zst(eb) && !types.is_zst(ea) {
            return true;
        }
        if a_raw && b_raw {
            if types.byte_element(eb)
                && !types.byte_element(ea)
                && (alloc_non_zeroed || u8_ptr_only_flows_to_dealloc(func, interns, op_result))
            {
                return true;
            }
            if alloc_non_zeroed && types.byte_element(ea) && !types.byte_element(eb) {
                return true;
            }
        }
    }
    if *kind == CastKind::Transmute
        && matches!(
            types.get(peel_pattern_ty(types, to)).map(|d| &d.kind),
            Some(TypeKind::Integer { signed: false, .. })
        )
        && ptr_or_niche_option_elem(types, from).is_some_and(|(_, is_raw)| is_raw)
    {
        return true;
    }
    if *kind == CastKind::Transmute
        && types.get(peel_pattern_ty(types, from)).is_some_and(|d| {
            matches!(d.kind, TypeKind::Integer { signed: false, .. })
                || matches!(
                    d.js.enum_repr(),
                    Some(mires_object::jir::WireEnumRepr::Number { .. })
                )
        })
        && ptr_or_niche_option_elem(types, to).is_some_and(|(_, is_raw)| is_raw)
    {
        return true;
    }
    if *kind == CastKind::Transmute && same_struct_layout_up_to_zst_markers(types, from, to, 0) {
        return true;
    }
    false
}

fn collect_local_ctor_provs(
    func: &Func,
    interns: &Interns,
    fn_ret_prov: &BTreeMap<JsName, BuiltinCollectionKind>,
) -> HashMap<ValueId, CollectionProv> {
    let types = &interns.types;
    let mut local_vals: HashMap<ValueId, CollectionProv> = HashMap::new();
    let mut cell_stores: HashMap<CellId, u32> = HashMap::new();
    let mut cell_addr_taken: BTreeSet<CellId> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell, .. } => {
                    *cell_stores.entry(*cell).or_default() += 1;
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    cell_addr_taken.insert(*c);
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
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
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    let mut cell_provs: HashMap<CellId, CollectionProv> = HashMap::new();
    let join_local =
        |map: &mut HashMap<ValueId, CollectionProv>, v: ValueId, p: CollectionProv| -> bool {
            let cur = map.get(&v).copied().unwrap_or(CollectionProv::Bottom);
            let next = cur.join(p);
            if next != cur {
                map.insert(v, next);
                true
            } else {
                false
            }
        };
    for _ in 0..6 {
        let mut changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if let Some(res) = op.result {
                            if let CallSemantic::Host(payload) = semantic {
                                if let Some(kind) = decode_extern_descriptor(interns, payload)
                                    .and_then(|d| classify_zero_arg_collection_ctor(&d, args.len()))
                                {
                                    changed |= join_local(
                                        &mut local_vals,
                                        res,
                                        CollectionProv::Exact(kind),
                                    );
                                }
                            } else if let RCallee::Direct { link_name, .. } = callee {
                                if let Some(&kind) =
                                    interns.str(*link_name).and_then(|s| fn_ret_prov.get(s))
                                {
                                    changed |= join_local(
                                        &mut local_vals,
                                        res,
                                        CollectionProv::Exact(kind),
                                    );
                                }
                            }
                        }
                    }
                    OpKind::Host { payload, args } => {
                        if let Some(res) = op.result {
                            if let Some(kind) = decode_extern_descriptor(interns, payload)
                                .and_then(|d| classify_zero_arg_collection_ctor(&d, args.len()))
                            {
                                changed |=
                                    join_local(&mut local_vals, res, CollectionProv::Exact(kind));
                            }
                        }
                    }
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } => {
                        if let (Some(res), Some(&p)) = (op.result, local_vals.get(s)) {
                            changed |= join_local(&mut local_vals, res, p);
                        }
                    }
                    OpKind::CellStore { cell, v }
                        if cell_stores.get(cell).copied() == Some(1)
                            && !cell_addr_taken.contains(cell) =>
                    {
                        if let Some(&p) = local_vals.get(v) {
                            let cur = cell_provs
                                .get(cell)
                                .copied()
                                .unwrap_or(CollectionProv::Bottom);
                            let next = cur.join(p);
                            if next != cur {
                                cell_provs.insert(*cell, next);
                                changed = true;
                            }
                        }
                    }
                    OpKind::CellLoad(cell)
                        if cell_stores.get(cell).copied() == Some(1)
                            && !cell_addr_taken.contains(cell) =>
                    {
                        if let (Some(res), Some(&p)) = (op.result, cell_provs.get(cell)) {
                            changed |= join_local(&mut local_vals, res, p);
                        }
                    }
                    OpKind::Aggregate { ty, fields, .. }
                        if is_option_of_host_js_value_ty(types, *ty) =>
                    {
                        if let Some(res) = op.result {
                            if fields.is_empty() {
                                changed |=
                                    join_local(&mut local_vals, res, CollectionProv::NoneOnly);
                            } else if fields.len() == 1 {
                                if let Some(&p) = local_vals.get(&fields[0]) {
                                    changed |= join_local(&mut local_vals, res, p);
                                }
                            }
                        }
                    }
                    OpKind::Aggregate { ty, fields, .. }
                        if fields.len() == 1
                            && types.get(*ty).is_some_and(|d| d.js.transparent.is_some())
                            && is_host_js_value_ty(types, *ty) =>
                    {
                        if let (Some(res), Some(&p)) = (op.result, local_vals.get(&fields[0])) {
                            changed |= join_local(&mut local_vals, res, p);
                        }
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
                    | OpKind::Intrinsic { .. }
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
            block.term.for_each_target(|t| {
                for (&param, &arg) in func.blocks[t.block].params.iter().zip(&t.args) {
                    let p = local_vals.get(&arg).copied().unwrap_or(CollectionProv::Top);
                    changed |= join_local(&mut local_vals, param, p);
                }
            });
        }
        if !changed {
            break;
        }
    }
    local_vals
}

fn scan_func_collection_field_provs(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    fn_ret_prov: &BTreeMap<JsName, BuiltinCollectionKind>,
    option_init_fns: &BTreeMap<JsName, BuiltinCollectionKind>,
    field_prov: &mut BTreeMap<(DefinitionId, u32), CollectionProv>,
) {
    let types = &interns.types;
    if item.linkage.is_exported() || item.linkage.is_root() {
        for &ty in func
            .sig
            .arguments
            .iter()
            .chain(std::iter::once(&func.sig.result))
        {
            mark_all_adt_fields_top(types, ty, true, field_prov);
        }
    }
    let (item_crate_name, item_path) = crate::lower::semantic_ops::item_origin_info(item, interns);
    let is_alloc_std_op = matches!(
        item.jir.body_ref().and_then(|b| b.semantic()),
        Some(BodySemantic::Standard(
            StandardOperation::BoxNew
                | StandardOperation::TypedAlloc
                | StandardOperation::TypedRealloc
                | StandardOperation::TypedDealloc
        ))
    );
    let alloc_non_zeroed = (is_alloc_std_op
        || item_crate_name == "alloc"
        || item_path.starts_with("alloc::")
        || item_path.starts_with("<alloc::"))
        && !func_calls_zeroed_alloc(func, interns);
    let local_vals = collect_local_ctor_provs(func, interns, fn_ret_prov);
    let mut value_uses: HashMap<ValueId, Vec<&Op>> = HashMap::new();
    let mut val_edge_targets: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    let mut non_edge_term_used: BTreeSet<ValueId> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            op.kind.for_each_use(|u| {
                value_uses.entry(u).or_default().push(op);
            });
        }
        match &block.term {
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) | RTerm::Switch { scrut: v, .. } => {
                non_edge_term_used.insert(*v);
            }
            RTerm::Return(None)
            | RTerm::Throw(None)
            | RTerm::Goto(_)
            | RTerm::Unreachable
            | RTerm::Invoke { .. } => {}
        }
        block.term.for_each_target(|t| {
            for (&param, &arg) in func.blocks[t.block].params.iter().zip(&t.args) {
                val_edge_targets.entry(arg).or_default().push(param);
            }
        });
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    fields,
                    ..
                } => {
                    if let Some(TypeKind::Adt {
                        def,
                        kind:
                            AdtKind::Struct {
                                fields: sfields, ..
                            },
                        ..
                    }) = types.get(types.peeled(*ty)).map(|d| &d.kind)
                    {
                        for (idx, (&fv, fdesc)) in fields.iter().zip(sfields.iter()).enumerate() {
                            if is_host_js_value_ty(types, fdesc.ty)
                                || is_option_of_host_js_value_ty(types, fdesc.ty)
                            {
                                let p = local_vals.get(&fv).copied().unwrap_or(CollectionProv::Top);
                                join_field_prov(field_prov, (*def, idx as u32), p);
                            }
                        }
                    }
                }
                OpKind::SetField {
                    base,
                    variant: None,
                    field,
                    v,
                } => {
                    if let Some(base_ty) = func.ty(*base) {
                        if let Some(def) = adt_def_of(types, base_ty) {
                            let fty = func.ty(*v);
                            if fty.is_some_and(|t| {
                                is_host_js_value_ty(types, t)
                                    || is_option_of_host_js_value_ty(types, t)
                            }) {
                                let p = local_vals.get(v).copied().unwrap_or(CollectionProv::Top);
                                join_field_prov(field_prov, (def, *field), p);
                            }
                        }
                    }
                }
                OpKind::BorrowView {
                    root,
                    path,
                    mutable: true,
                } => {
                    if let Some((key, fty)) = place_proj_field_key(func, types, root, path) {
                        if is_host_js_value_ty(types, fty)
                            || is_option_of_host_js_value_ty(types, fty)
                        {
                            let prov = classify_mut_field_borrow_writes(
                                op.result,
                                interns,
                                option_init_fns,
                                &local_vals,
                                &value_uses,
                                &val_edge_targets,
                                &non_edge_term_used,
                            );
                            join_field_prov(field_prov, key, prov);
                        }
                    }
                }
                OpKind::RawView { root, path, .. } => {
                    if let Some((key, fty)) = place_proj_field_key(func, types, root, path) {
                        if is_host_js_value_ty(types, fty)
                            || is_option_of_host_js_value_ty(types, fty)
                        {
                            join_field_prov(field_prov, key, CollectionProv::Top);
                        }
                    }
                }
                OpKind::Cast {
                    kind:
                        kind @ (CastKind::Transmute
                        | CastKind::PtrToPtr
                        | CastKind::PointerWithExposedProvenance),
                    from,
                    to,
                    ..
                } => {
                    if !is_harmless_collection_field_cast(
                        func,
                        interns,
                        op.result,
                        kind,
                        (*from, *to),
                        alloc_non_zeroed,
                    ) {
                        mark_all_adt_fields_top(types, *from, false, field_prov);
                        mark_all_adt_fields_top(types, *to, false, field_prov);
                    }
                }
                OpKind::Call {
                    callee: RCallee::Foreign { .. } | RCallee::Runtime { .. },
                    args,
                    ..
                } => {
                    for &a in args {
                        if let Some(t) = func.ty(a) {
                            mark_all_adt_fields_top(types, t, false, field_prov);
                        }
                    }
                    if let Some(rt) = op.result.and_then(|r| func.ty(r)) {
                        mark_all_adt_fields_top(types, rt, false, field_prov);
                    }
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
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
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
}

fn classify_mut_field_borrow_writes(
    borrow_res: Option<ValueId>,
    interns: &Interns,
    option_init_fns: &BTreeMap<JsName, BuiltinCollectionKind>,
    local_vals: &HashMap<ValueId, CollectionProv>,
    value_uses: &HashMap<ValueId, Vec<&Op>>,
    val_edge_targets: &HashMap<ValueId, Vec<ValueId>>,
    non_edge_term_used: &BTreeSet<ValueId>,
) -> CollectionProv {
    let Some(res) = borrow_res else {
        return CollectionProv::Bottom;
    };
    let only_derefed = |start: ValueId| {
        let mut stack = vec![start];
        let mut seen = BTreeSet::new();
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 32 || non_edge_term_used.contains(&v) {
                return false;
            }
            if let Some(params) = val_edge_targets.get(&v) {
                stack.extend(params.iter().copied());
            }
            if let Some(rus) = value_uses.get(&v) {
                for u in rus {
                    match &u.kind {
                        OpKind::Deref(p) | OpKind::Discriminant(p) if *p == v => {}
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        OpKind::Copy(p)
                        | OpKind::Move(p)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: p,
                            ..
                        } if *p == v => {
                            let Some(r) = u.result else { return false };
                            stack.push(r);
                        }
                        OpKind::BorrowView {
                            root: Root::Value(p),
                            path,
                            ..
                        } if *p == v && matches!(path.as_slice(), [Proj::Deref]) => {
                            let Some(r) = u.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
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
                        | OpKind::VtableEq { .. } => return false,
                    }
                }
            }
        }
        true
    };

    let mut acc = CollectionProv::Bottom;
    let mut ptr_stack = vec![res];
    let mut seen_ptrs = BTreeSet::new();
    while let Some(cur) = ptr_stack.pop() {
        if !seen_ptrs.insert(cur) {
            continue;
        }
        if seen_ptrs.len() > 32 || non_edge_term_used.contains(&cur) {
            return CollectionProv::Top;
        }
        if let Some(params) = val_edge_targets.get(&cur) {
            ptr_stack.extend(params.iter().copied());
        }
        let Some(uses) = value_uses.get(&cur) else {
            continue;
        };
        for u in uses {
            let u_prov = match &u.kind {
                OpKind::Deref(p) | OpKind::Discriminant(p) if *p == cur => CollectionProv::Bottom,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => CollectionProv::Bottom,
                OpKind::Copy(p)
                | OpKind::Move(p)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: p,
                    ..
                } if *p == cur => {
                    let Some(r) = u.result else {
                        return CollectionProv::Top;
                    };
                    ptr_stack.push(r);
                    CollectionProv::Bottom
                }
                OpKind::BorrowView {
                    root: Root::Value(p),
                    path,
                    ..
                } if *p == cur => {
                    if matches!(path.as_slice(), [Proj::Deref]) {
                        let Some(r) = u.result else {
                            return CollectionProv::Top;
                        };
                        ptr_stack.push(r);
                        CollectionProv::Bottom
                    } else if u.result.is_none_or(only_derefed) {
                        CollectionProv::Bottom
                    } else {
                        CollectionProv::Top
                    }
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    ..
                } if args.first() == Some(&cur)
                    && args[1..].iter().all(|&a| a != cur)
                    && u.result.is_none_or(only_derefed) =>
                {
                    interns
                        .str(*link_name)
                        .and_then(|s| option_init_fns.get(s))
                        .copied()
                        .map_or(CollectionProv::Top, CollectionProv::Exact)
                }
                OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {
                    local_vals.get(v).copied().unwrap_or(CollectionProv::Top)
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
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
                | OpKind::VtableEq { .. } => CollectionProv::Top,
            };
            acc = acc.join(u_prov);
            if acc == CollectionProv::Top {
                return CollectionProv::Top;
            }
        }
    }
    acc
}

impl<F: Borrow<Func>> ReachabilityCx<'_, F> {
    pub(super) fn compute_call_effects(
        &self,
        reachable: &BTreeSet<JsName>,
        default_allocator: bool,
        vtable_idx: &CellVtableIndex,
        fn_ptr_idx: &CellFnPtrIndex,
        has_custom_panic_hook: bool,
        has_unwinding_panic: bool,
    ) -> CallEffects {
        let collections = self.build_builtin_collection_index(reachable, vtable_idx, fn_ptr_idx);
        let names: Vec<&JsName> = reachable.iter().collect();
        let n = names.len();
        let name_to_idx: HashMap<&str, EffectFnIdx> = names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.as_str(), EffectFnIdx::new(i)))
            .collect();
        let mut builder = CallEffectGraphBuilder {
            reach: self,
            default_allocator,
            has_custom_panic_hook,
            has_unwinding_panic,
            vtable_idx,
            fn_ptr_idx,
            collections: &collections,
            name_to_idx,
            callees: IndexVec::from_elem(Vec::new(), n),
            rev_callers: IndexVec::from_elem(Vec::new(), n),
            initial: IndexVec::from_elem(FnBorrowEffect::bottom(), n),
            non_opaque_diverging: BTreeSet::new(),
            diverging_panic_cache: HashMap::new(),
        };
        for (i, &name) in names.iter().enumerate() {
            builder.scan_item(EffectFnIdx::new(i), name);
        }

        let CallEffectGraphBuilder {
            callees,
            rev_callers,
            initial,
            non_opaque_diverging,
            ..
        } = builder;
        let seeded: Vec<EffectFnIdx> = initial
            .iter_enumerated()
            .filter_map(|(idx, eff)| eff.is_non_bottom().then_some(idx))
            .collect();
        let mut solver = WorklistSolver::with_states(initial);
        for callee in seeded {
            for &caller in &rev_callers[callee] {
                solver.enqueue(caller);
            }
        }
        solver.solve(
            |caller, states| {
                let mut acc = FnBorrowEffect::bottom();
                for &callee in &callees[caller] {
                    acc.join(&states[callee]);
                }
                acc
            },
            |node, push| {
                for &caller in &rev_callers[node] {
                    push(caller);
                }
            },
        );

        let mut effects = CallEffects {
            non_opaque_diverging,
            collections,
            ..CallEffects::default()
        };
        let (fresh_heap_return_fns, rc_deref_fns) =
            self.compute_fresh_heap_and_rc_deref_fns(reachable);
        effects.fresh_heap_return_fns = fresh_heap_return_fns;
        effects.rc_deref_fns = rc_deref_fns;
        for (idx, eff) in solver.into_states().into_iter().enumerate() {
            let name = names[idx];
            if eff.opaque {
                effects.opaque.insert(name.clone());
            }
            if eff.may_throw {
                effects.may_throw.insert(name.clone());
            }
            if !eff.shared.is_empty() {
                effects.shared.insert(name.clone(), eff.shared);
            }
            if !eff.exclusive.is_empty() {
                effects.exclusive.insert(name.clone(), eff.exclusive);
            }
        }
        effects
    }

    /// Computes interprocedural sets of reachable functions proven to:
    /// 1. Always return a freshly allocated non-ZST `Rc`/`Arc`/`Box` heap handle on every return
    ///    path (`fresh_heap_return_fns`), and
    /// 2. Purely forward `Rc::deref` / `Arc::deref` from `&Rc<T>` / `&Arc<T>` to `&T`
    ///    (`rc_deref_fns`).
    ///
    /// Used by `GuardOverlapChecker` to prove that a freshly allocated object (e.g. `new =
    /// old.duplicate()` or `Rc::new(...)`) is strictly disjoint from a pre-existing entry
    /// parameter (`old: &Rc<VNode>`). Always fails closed on any ambiguous/mutably-aliased path.
    fn compute_fresh_heap_and_rc_deref_fns(
        &self,
        reachable: &BTreeSet<JsName>,
    ) -> (BTreeSet<JsName>, BTreeSet<JsName>) {
        let mut rc_deref_fns: BTreeSet<JsName> = BTreeSet::new();
        let mut fresh_heap_return_fns: BTreeSet<JsName> = BTreeSet::new();
        let mut ssa_funcs: Vec<(&JsName, &Func, &Interns)> = Vec::new();

        for name in reachable {
            let Some(item) = self.table.get(name) else {
                continue;
            };
            if let Some(info) = self.view.discovery.supported_rc_items.get(name) {
                match info.op {
                    RcOpKind::Deref => {
                        rc_deref_fns.insert(name.clone());
                    }
                    RcOpKind::New => {
                        if let Some(interns) = item.jir.interns() {
                            if is_non_zst_smart_ptr_ty(&interns.types, info.rc_ty) {
                                fresh_heap_return_fns.insert(name.clone());
                            }
                        }
                    }
                    RcOpKind::Clone
                    | RcOpKind::Drop
                    | RcOpKind::DropGlue
                    | RcOpKind::FromVec
                    | RcOpKind::FromSliceCopy
                    | RcOpKind::FromBox
                    | RcOpKind::FromStr
                    | RcOpKind::FromString
                    | RcOpKind::SameAlloc
                    | RcOpKind::PtrEq
                    | RcOpKind::AsPtr
                    | RcOpKind::StrongCount
                    | RcOpKind::WeakCount
                    | RcOpKind::GetMut
                    | RcOpKind::MakeMut
                    | RcOpKind::TryUnwrap => {}
                }
            }
            if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
                if matches!(
                    op,
                    StandardOperation::RcDeref | StandardOperation::NativeRcDeref
                ) {
                    rc_deref_fns.insert(name.clone());
                } else if matches!(
                    op,
                    StandardOperation::RcNew
                        | StandardOperation::NativeRcNew
                        | StandardOperation::BoxNew
                ) {
                    if let (Some(sig), Some(interns)) =
                        (item.jir.fn_signature(), item.jir.interns())
                    {
                        if is_non_zst_smart_ptr_ty(&interns.types, sig.result) {
                            fresh_heap_return_fns.insert(name.clone());
                        }
                    }
                }
            }
            if item.kind != ItemKind::Fn {
                continue;
            }
            let func_opt: Option<&Func> = self
                .existing_ssa_bodies
                .get(name)
                .map(VerifiedFunc::as_func)
                .or_else(|| {
                    self.funcs
                        .get(name)
                        .and_then(|r| r.as_ref().ok().map(Borrow::borrow))
                });
            if let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) {
                ssa_funcs.push((name, func, interns));
            }
        }

        // Propagate thin 1-arg `Rc::deref` forwarding wrappers (e.g. `Deref::deref` ->
        // `NativeRcOps::rc_deref` -> `mires_rc_deref`) up to 4 hops.
        for _ in 0..4 {
            let mut added = Vec::new();
            for &(name, func, interns) in &ssa_funcs {
                if rc_deref_fns.contains(name) {
                    continue;
                }
                if is_thin_rc_deref_forwarder(func, interns, self.table, &rc_deref_fns) {
                    added.push(name.clone());
                }
            }
            if added.is_empty() {
                break;
            }
            rc_deref_fns.extend(added);
        }

        // Propagate functions proven to return a fresh non-ZST `Rc`/`Arc`/`Box` on every return
        // path (e.g. `Rc::new` wrappers, `VNode::new`, `VNode::duplicate`) up to 6 hops.
        for _ in 0..6 {
            let mut added = Vec::new();
            for &(name, func, interns) in &ssa_funcs {
                if fresh_heap_return_fns.contains(name) {
                    continue;
                }
                if !is_non_zst_smart_ptr_ty(&interns.types, func.sig.result) {
                    continue;
                }
                if func_always_returns_fresh_heap(func, interns, self.table, &fresh_heap_return_fns)
                {
                    added.push(name.clone());
                }
            }
            if added.is_empty() {
                break;
            }
            fresh_heap_return_fns.extend(added);
        }

        (fresh_heap_return_fns, rc_deref_fns)
    }
}

fn is_non_zst_smart_ptr_ty(types: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if !matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc | RepresentationCandidate::Box
    ) {
        return false;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return false;
    };
    args.first().is_some_and(|&elem| {
        types
            .get(elem)
            .is_some_and(|d| d.layout.is_sized() && !types.is_zst(elem))
    })
}

fn is_ref_to_immut_smart_ptr_ty(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if is_non_zst_smart_ptr_ty(types, *pointee)
    )
}

fn call_is_fresh_heap_ctor(
    callee: &RCallee,
    semantic: &CallSemantic,
    res_ty: TypeId,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    fresh_heap_return_fns: &BTreeSet<JsName>,
) -> bool {
    if !is_non_zst_smart_ptr_ty(&interns.types, res_ty) {
        return false;
    }
    if matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::RcNew | StandardOperation::NativeRcNew | StandardOperation::BoxNew
        )
    ) {
        return true;
    }
    let RCallee::Direct { link_name, .. } = callee else {
        return false;
    };
    let Some(sym) = interns.str(*link_name) else {
        return false;
    };
    if fresh_heap_return_fns.contains(sym) {
        return true;
    }
    table.get(sym).is_some_and(|item| {
        matches!(
            item.jir.semantic(),
            Some(BodySemantic::Standard(
                StandardOperation::RcNew
                    | StandardOperation::NativeRcNew
                    | StandardOperation::BoxNew
            ))
        )
    })
}

fn call_is_rc_deref(
    callee: &RCallee,
    semantic: &CallSemantic,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    rc_deref_fns: &BTreeSet<JsName>,
) -> bool {
    if matches!(
        semantic,
        CallSemantic::Standard(StandardOperation::RcDeref | StandardOperation::NativeRcDeref)
    ) {
        return true;
    }
    let RCallee::Direct { link_name, .. } = callee else {
        return false;
    };
    let Some(sym) = interns.str(*link_name) else {
        return false;
    };
    if rc_deref_fns.contains(sym) {
        return true;
    }
    table.get(sym).is_some_and(|item| {
        matches!(
            item.jir.semantic(),
            Some(BodySemantic::Standard(
                StandardOperation::RcDeref | StandardOperation::NativeRcDeref
            ))
        )
    })
}

fn is_thin_rc_deref_forwarder(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    rc_deref_fns: &BTreeSet<JsName>,
) -> bool {
    if func.blocks.is_empty()
        || func.blocks.len() > 4
        || func.sig.arguments.len() != 1
        || func.sig.abi.spread.is_some()
        || !is_ref_to_immut_smart_ptr_ty(&interns.types, func.sig.arguments[0])
    {
        return false;
    }
    let Some(&p0) = func.params().first() else {
        return false;
    };
    let mut arg0_aliases: BTreeSet<ValueId> = BTreeSet::from([p0]);
    let mut deref_results: BTreeSet<ValueId> = BTreeSet::new();
    let cfg_live = cfg_reachable_blocks(func);
    let mut saw_return = false;
    for (bi, block) in func.blocks.iter().enumerate() {
        if !cfg_live[bi] {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: s,
                    ..
                } => {
                    if let Some(res) = op.result {
                        if arg0_aliases.contains(s) {
                            arg0_aliases.insert(res);
                        }
                        if deref_results.contains(s) {
                            deref_results.insert(res);
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    mutable: false,
                } if matches!(path.as_slice(), [Proj::Deref]) => {
                    if let Some(res) = op.result {
                        if arg0_aliases.contains(s) {
                            arg0_aliases.insert(res);
                        }
                        if deref_results.contains(s) {
                            deref_results.insert(res);
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } if args.len() == 1
                    && arg0_aliases.contains(&args[0])
                    && call_is_rc_deref(callee, semantic, interns, table, rc_deref_fns) =>
                {
                    if let Some(res) = op.result {
                        deref_results.insert(res);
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
        match &block.term {
            RTerm::Return(Some(v)) => {
                if !deref_results.contains(v) {
                    return false;
                }
                saw_return = true;
            }
            RTerm::Return(None) => return false,
            RTerm::Goto(t) => {
                for (&param, &arg) in func.blocks[t.block].params.iter().zip(&t.args) {
                    if arg0_aliases.contains(&arg) {
                        arg0_aliases.insert(param);
                    }
                    if deref_results.contains(&arg) {
                        deref_results.insert(param);
                    }
                }
            }
            RTerm::Invoke { normal, unwind, .. } => {
                if !is_pure_unwind_block(func, unwind.block) {
                    return false;
                }
                for (&param, &arg) in func.blocks[normal.block].params.iter().zip(&normal.args) {
                    if arg0_aliases.contains(&arg) {
                        arg0_aliases.insert(param);
                    }
                    if deref_results.contains(&arg) {
                        deref_results.insert(param);
                    }
                }
            }
            RTerm::Switch { .. } | RTerm::Throw(_) | RTerm::Unreachable => return false,
        }
    }
    saw_return
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum Freshness {
    #[default]
    Bottom,
    Fresh,
    NotFresh,
}

impl Freshness {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bottom, x) | (x, Self::Bottom) => x,
            (Self::Fresh, Self::Fresh) => Self::Fresh,
            _ => Self::NotFresh,
        }
    }
}

/// Collects all `CellId`s that are raw-address-taken or mutably borrowed for any purpose other
/// than an end-of-life smart-pointer drop (`RcDrop` / `NativeRcDrop` / `BoxDrop` or matching
/// smart-pointer `DropGlue`).
///
/// A `BorrowView { root: Cell(c), path: [], mutable: true }` on a non-ZST `Rc`/`Arc`/`Box` cell
/// whose SSA result has exact total use count `1` across all reachable blocks and whose sole use
/// is the single argument to a smart-pointer drop call cannot overwrite `c` with a different
/// allocation, so it does not taint `mut_addr_taken`.
fn collect_non_drop_mut_addr_taken(
    func: &Func,
    cfg_live: &[bool],
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeSet<CellId> {
    let types = &interns.types;
    let mut use_counts: HashMap<ValueId, u32> = HashMap::new();
    let mut drop_only_arg_vals: BTreeSet<ValueId> = BTreeSet::new();

    for (bi, block) in func.blocks.iter().enumerate() {
        if !cfg_live[bi] {
            continue;
        }
        block.for_each_use(|v| {
            let e = use_counts.entry(v).or_insert(0);
            *e = e.saturating_add(1);
        });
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
            if args.len() != 1 {
                continue;
            }
            let is_smart_ptr_drop = matches!(
                semantic,
                CallSemantic::Standard(
                    StandardOperation::RcDrop
                        | StandardOperation::NativeRcDrop
                        | StandardOperation::BoxDrop
                )
            ) || match callee {
                RCallee::Direct { link_name, .. } => interns
                    .str(*link_name)
                    .and_then(|s| table.get(s))
                    .is_some_and(|it| match it.jir.semantic() {
                        Some(BodySemantic::Standard(
                            StandardOperation::RcDrop
                            | StandardOperation::NativeRcDrop
                            | StandardOperation::BoxDrop,
                        )) => true,
                        Some(BodySemantic::DropGlue { ty, .. }) => it
                            .jir
                            .interns()
                            .is_some_and(|ii| is_non_zst_smart_ptr_ty(&ii.types, ty)),
                        Some(
                            BodySemantic::Ordinary
                            | BodySemantic::Standard(_)
                            | BodySemantic::PanicImpl
                            | BodySemantic::JsExport
                            | BodySemantic::JsExportUnchecked
                            | BodySemantic::JsExportOut
                            | BodySemantic::JsMarshalToJs
                            | BodySemantic::JsMarshalFromJs
                            | BodySemantic::JsCodecToJs
                            | BodySemantic::JsCodecFromJs
                            | BodySemantic::StdContainerDrop,
                        )
                        | None => false,
                    }),
                RCallee::Nop
                | RCallee::Virtual { .. }
                | RCallee::Indirect { .. }
                | RCallee::Foreign { .. }
                | RCallee::Runtime { .. } => false,
            };
            if is_smart_ptr_drop {
                drop_only_arg_vals.insert(args[0]);
            }
        }
    }

    let mut mut_addr_taken: BTreeSet<CellId> = BTreeSet::new();
    for (bi, block) in func.blocks.iter().enumerate() {
        if !cfg_live[bi] {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    mutable: true,
                } => {
                    let is_drop_only = path.is_empty()
                        && func
                            .cells
                            .get(*c)
                            .is_some_and(|cd| is_non_zst_smart_ptr_ty(types, cd.ty))
                        && op.result.is_some_and(|res| {
                            use_counts.get(&res).copied() == Some(1)
                                && drop_only_arg_vals.contains(&res)
                        });
                    if !is_drop_only {
                        mut_addr_taken.insert(*c);
                    }
                }
                OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    mut_addr_taken.insert(*c);
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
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
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    mut_addr_taken
}

/// Returns `true` iff every reachable `RTerm::Return(Some(v))` in `func` returns a freshly
/// allocated non-ZST `Rc`/`Arc`/`Box` handle created inside `func` (never a parameter, clone,
/// global, or mutably-aliased cell).
fn func_always_returns_fresh_heap(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    fresh_heap_return_fns: &BTreeSet<JsName>,
) -> bool {
    let types = &interns.types;
    let cfg_live = cfg_reachable_blocks(func);
    let mut_addr_taken = collect_non_drop_mut_addr_taken(func, &cfg_live, interns, table);

    let mut vals: HashMap<ValueId, Freshness> = HashMap::new();
    let mut cells: HashMap<CellId, Freshness> = HashMap::new();
    for &p in func.params() {
        vals.insert(p, Freshness::NotFresh);
    }

    let join_val = |map: &mut HashMap<ValueId, Freshness>, v: ValueId, f: Freshness| -> bool {
        let cur = map.get(&v).copied().unwrap_or(Freshness::Bottom);
        let next = cur.join(f);
        if next != cur {
            map.insert(v, next);
            true
        } else {
            false
        }
    };

    for _ in 0..8 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter().enumerate() {
            if !cfg_live[bi] {
                continue;
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee, semantic, ..
                    } => {
                        if let Some(res) = op.result {
                            let f = if func.ty(res).is_some_and(|rt| {
                                call_is_fresh_heap_ctor(
                                    callee,
                                    semantic,
                                    rt,
                                    interns,
                                    table,
                                    fresh_heap_return_fns,
                                )
                            }) {
                                Freshness::Fresh
                            } else {
                                Freshness::NotFresh
                            };
                            changed |= join_val(&mut vals, res, f);
                        }
                    }
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } => {
                        if let Some(res) = op.result {
                            let f = vals.get(s).copied().unwrap_or(Freshness::Bottom);
                            changed |= join_val(&mut vals, res, f);
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        let cell_ok = !mut_addr_taken.contains(cell)
                            && func
                                .cells
                                .get(*cell)
                                .is_some_and(|cd| is_non_zst_smart_ptr_ty(types, cd.ty));
                        let f = if cell_ok {
                            vals.get(v).copied().unwrap_or(Freshness::NotFresh)
                        } else {
                            Freshness::NotFresh
                        };
                        let cur = cells.get(cell).copied().unwrap_or(Freshness::Bottom);
                        let next = cur.join(f);
                        if next != cur {
                            cells.insert(*cell, next);
                            changed = true;
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        if let Some(res) = op.result {
                            let f = if !mut_addr_taken.contains(cell) {
                                cells.get(cell).copied().unwrap_or(Freshness::NotFresh)
                            } else {
                                Freshness::NotFresh
                            };
                            changed |= join_val(&mut vals, res, f);
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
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
                    | OpKind::VtableEq { .. } => {
                        if let Some(res) = op.result {
                            changed |= join_val(&mut vals, res, Freshness::NotFresh);
                        }
                    }
                }
            }
            block.term.for_each_target(|t| {
                for (&param, &arg) in func.blocks[t.block].params.iter().zip(&t.args) {
                    let f = vals.get(&arg).copied().unwrap_or(Freshness::Bottom);
                    changed |= join_val(&mut vals, param, f);
                }
            });
        }
        if !changed {
            break;
        }
    }

    let mut saw_return = false;
    for (bi, block) in func.blocks.iter().enumerate() {
        if !cfg_live[bi] {
            continue;
        }
        match &block.term {
            RTerm::Return(Some(v)) => {
                if vals.get(v).copied() != Some(Freshness::Fresh) {
                    return false;
                }
                saw_return = true;
            }
            RTerm::Return(None) => return false,
            RTerm::Goto(_)
            | RTerm::Switch { .. }
            | RTerm::Invoke { .. }
            | RTerm::Throw(_)
            | RTerm::Unreachable => {}
        }
    }
    saw_return
}

/// Immutable per-iteration audit context shared by every [`RcCellAuditor`] and
/// [`GuardOverlapChecker`].
pub(super) struct RcCellAuditCx<'a> {
    pub(super) default_allocator: bool,
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) reachable: &'a BTreeSet<JsName>,
    pub(super) audited_ssa_fns: &'a BTreeSet<JsName>,
    pub(super) active_rcfree: &'a BTreeSet<TypeId>,
    pub(super) committed_native_types: &'a BTreeSet<TypeId>,
    pub(super) committed_map_bodies: &'a BTreeMap<JsName, NativeBody>,
    pub(super) committed_map_proofs:
        &'a BTreeMap<TypeId, crate::lower::semantic_ops::map::MapProofs>,
    pub(super) heap: &'a crate::analysis::heap::HeapPlan,
    pub(super) drop_glue: &'a BTreeMap<TypeId, String>,
    pub(super) item_id_to_name: &'a BTreeMap<ItemId, Option<JsName>>,
    pub(super) has_custom_panic_hook: bool,
    pub(super) view: ActivePlanView<'a>,
    pub(super) rc_counted_drop_is_noop: &'a BTreeSet<TypeId>,
    pub(super) constructed_weaks: &'a super::discover::ConstructedWeaks,
    pub(super) effects: &'a CallEffects,
    pub(super) vtable_idx: &'a CellVtableIndex,
    pub(super) fn_ptr_idx: &'a CellFnPtrIndex,
    pub(super) explain: bool,
}

impl RcCellAuditCx<'_> {
    fn drop_free_cx(&self) -> DropFreeProofCx<'_> {
        DropFreeProofCx {
            table: self.table,
            active_rcfree: self.active_rcfree,
            committed_native_types: self.committed_native_types,
            default_allocator: self.default_allocator,
            heap: self.heap,
            local_noop_dyn: &self.view.discovery.local_noop_drop_dyn,
            local_count_observed_rc: &self.view.discovery.local_count_observed_rc,
        }
    }
}

/// Stateful per-function auditor checking structural legality of `active_rc` and `active_cell`,
/// guard non-escape, and (via [`GuardOverlapChecker`]) non-overlapping borrows.
pub(super) struct RcCellAuditor<'a, 'b> {
    cx: &'b RcCellAuditCx<'a>,
    func_name: &'b str,
    alloc_non_zeroed: bool,
    func: &'b Func,
    interns: &'a Interns,
    type_memo: &'b mut RcCellTypeMemo<'a>,
    disq: &'b mut AuditDisqualifications,
    prev_disq: BTreeSet<TypeId>,
    has_active_cell_borrow: bool,
}

impl<'a, 'b> RcCellAuditor<'a, 'b> {
    pub(super) fn new(
        cx: &'b RcCellAuditCx<'a>,
        func_name: &'b str,
        alloc_non_zeroed: bool,
        func: &'b Func,
        interns: &'a Interns,
        type_memo: &'b mut RcCellTypeMemo<'a>,
        disq: &'b mut AuditDisqualifications,
    ) -> Self {
        let prev_disq = if cx.explain {
            disq.cell.clone()
        } else {
            BTreeSet::new()
        };
        Self {
            cx,
            func_name,
            alloc_non_zeroed,
            func,
            interns,
            type_memo,
            disq,
            prev_disq,
            has_active_cell_borrow: false,
        }
    }

    #[inline]
    fn types(&self) -> &'a TypeTable {
        &self.interns.types
    }

    #[inline]
    fn check_guards(&self) -> bool {
        !self.cx.view.active_cell.is_empty() && !self.cx.view.discovery.guard_to_cell.is_empty()
    }

    fn val_guard(&self, v: ValueId) -> GuardValClass {
        if !self.check_guards() {
            return GuardValClass::None;
        }
        self.func.ty(v).map_or(GuardValClass::None, |ty| {
            classify_guard_ty(
                self.types(),
                ty,
                self.cx.view.active_cell,
                self.cx.view.discovery,
            )
        })
    }

    fn cell_guard(&self, c: CellId) -> GuardValClass {
        if !self.check_guards() {
            return GuardValClass::None;
        }
        self.func.cells.get(c).map_or(GuardValClass::None, |cell| {
            classify_guard_ty(
                self.types(),
                cell.ty,
                self.cx.view.active_cell,
                self.cx.view.discovery,
            )
        })
    }

    fn disq_any_guard(&mut self, g: GuardValClass) {
        match g {
            GuardValClass::Guard(c)
            | GuardValClass::GuardRef(c, _)
            | GuardValClass::GuardResult(c)
            | GuardValClass::GuardOption(c, _)
            | GuardValClass::GuardRefOption(c, _)
            | GuardValClass::GuardBothResult(c)
            | GuardValClass::GuardErr(c)
            | GuardValClass::GuardErrRef(c) => {
                self.disq.cell.insert(c);
            }
            GuardValClass::GuardMixedResult(owners) => {
                for c in owners.into_iter().flatten() {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::None => {}
        }
    }

    fn disq_non_shared_ref_guard(&mut self, g: GuardValClass) {
        if !matches!(g, GuardValClass::GuardRef(_, false)) {
            self.disq_any_guard(g);
        }
    }

    fn disq_direct_base_ty(&mut self, base: ValueId) {
        let Some(b_ty) = self.func.ty(base) else {
            return;
        };
        if self.cx.view.active_rc.contains(&b_ty) {
            self.disq.rc.insert(b_ty);
        }
        if self.cx.view.active_cell.contains(&b_ty) {
            self.disq.cell.insert(b_ty);
        }
        if let Some(&owner) = self.cx.view.discovery.guard_to_cell.get(&b_ty) {
            if self.cx.view.active_cell.contains(&owner) {
                self.disq.cell.insert(owner);
            }
        }
    }

    fn trace_new(&mut self, before: usize, tag: &str) {
        if self.cx.explain && self.disq.cell.len() > before {
            for &c in &self.disq.cell {
                if self.prev_disq.insert(c) {
                    eprintln!(
                        "[rc_cell.disq] cell#{:016x} in {}: {tag}",
                        c.0 as u64, self.func_name
                    );
                }
            }
        }
    }

    pub(super) fn run(mut self) {
        // 0. Verified `DropGlue(Result<Ref/RefMut<U>, Ref/RefMut<T>>)` for a mixed guard Result
        //    only switches on the discriminant and invokes each variant's `Ref`/`RefMut` drop glue
        //    (keeping the real MIR body so any non-committed variant still releases its borrow
        //    flag). When exhaustively verified, skip `sig_guards` and normal op checks.
        if self.is_pure_mixed_guard_result_drop_glue() {
            return;
        }

        // 1. Signature guard non-escape.
        self.audit_signature_guards();

        // 2. Structural & guard-escape audit over every reachable op and terminator.
        let func = self.func;
        let cfg_live = cfg_reachable_blocks(func);
        for (bi, block) in func.blocks.iter().enumerate() {
            if !cfg_live[bi] {
                continue;
            }
            for op in block.all_ops() {
                let b_op = self.disq.cell.len();
                self.audit_op(op);
                if self.cx.explain && self.disq.cell.len() > b_op {
                    let tag = self.format_op_trace_tag(op);
                    self.trace_new(b_op, &tag);
                }
            }
            let b_term = self.disq.cell.len();
            self.audit_term(&block.term);
            self.trace_new(b_term, "term:guard");
        }

        // 3. Forward CFG worklist for guard-overlap / re-entrancy / unwind-poisoning checking
        //    (only when this function actually borrows an active cell).
        if self.has_active_cell_borrow {
            let b_ov = self.disq.cell.len();
            GuardOverlapChecker::new(
                self.cx,
                self.func_name,
                self.func,
                self.interns,
                &mut self.disq.cell,
            )
            .run();
            self.trace_new(b_ov, "guard_overlap");
        }
    }

    /// Guards (`Ref`/`RefMut`/`MutexGuard`/`RwLock*Guard`) and `LockResult`/`TryLockResult`
    /// wrappers may never cross ordinary function boundaries by value or `&mut` (shared `&Guard`
    /// references are allowed across internal audited Rust functions, and `&PoisonError<G>` /
    /// `&TryLockError<G>` parameters are allowed in dead `Err` arms).
    fn audit_signature_guards(&mut self) {
        if !self.check_guards() {
            return;
        }
        let b = self.disq.cell.len();
        let types = self.types();
        let view = self.cx.view;
        for &arg_ty in &self.func.sig.arguments {
            self.type_memo.collect_internal_sig_guards(
                types,
                arg_ty,
                view,
                true,
                &mut self.disq.cell,
            );
        }
        self.type_memo.collect_internal_sig_guards(
            types,
            self.func.sig.result,
            view,
            false,
            &mut self.disq.cell,
        );
        self.trace_new(b, "sig_guards");
    }

    fn audit_op(&mut self, op: &Op) {
        match &op.kind {
            OpKind::Const(tree) => {
                if let Some(res_ty) = op.result.and_then(|res| self.func.ty(res)) {
                    audit_const_tree(
                        tree,
                        res_ty,
                        self.interns,
                        self.cx.reachable,
                        self.cx.view,
                        false,
                        self.type_memo,
                        self.disq,
                    );
                }
            }
            OpKind::Copy(_) | OpKind::Move(_) => {}
            OpKind::Field {
                base,
                variant,
                field,
            } => self.audit_field(*base, *variant, *field),
            OpKind::Discriminant(base) => self.audit_discriminant(*base),
            OpKind::SetDiscriminant { base, .. } => {
                self.disq_direct_base_ty(*base);
                self.disq_any_guard(self.val_guard(*base));
            }
            OpKind::SetField { base, v, .. } => {
                self.disq_direct_base_ty(*base);
                self.disq_any_guard(self.val_guard(*base));
                self.disq_non_shared_ref_guard(self.val_guard(*v));
            }
            OpKind::Aggregate {
                ty,
                variant,
                fields,
                ..
            } => self.audit_aggregate(*ty, *variant, fields),
            OpKind::Deref(v) => self.audit_deref(*v),
            OpKind::Repeat { v, .. }
            | OpKind::Unary { v, .. }
            | OpKind::VtableEq { fat: v, .. }
            | OpKind::SpillWrite { v, .. } => {
                self.disq_any_guard(self.val_guard(*v));
            }
            OpKind::StoreThrough { ptr, v } => {
                self.disq_any_guard(self.val_guard(*ptr));
                self.disq_non_shared_ref_guard(self.val_guard(*v));
            }
            OpKind::Binary { l, r, .. } => {
                self.disq_any_guard(self.val_guard(*l));
                self.disq_any_guard(self.val_guard(*r));
            }
            OpKind::SliceView { ptr, len } => {
                self.disq_any_guard(self.val_guard(*ptr));
                self.disq_any_guard(self.val_guard(*len));
            }
            OpKind::CellAlloc(_) | OpKind::CellLoad(_) | OpKind::SpillRead(_) => {}
            OpKind::NativeMap(map_op) => {
                let mut used = Vec::new();
                map_op.action.for_each_use(|val| used.push(val));
                for val in used {
                    self.disq_any_guard(self.val_guard(val));
                }
            }
            OpKind::NativeRc(rc) => {
                // Fail closed: an `Rc`/`Arc` already committed to `OpKind::NativeRc` must never
                // also be claimed by `rc_cell` Tier-0/Tier-1, and any guard operand escapes.
                let mut used = Vec::new();
                rc.for_each_use(|val| used.push(val));
                let mut rc_tys = Vec::new();
                rc.for_each_type(|ty| rc_tys.push(ty));
                for val in used {
                    self.disq_any_guard(self.val_guard(val));
                    if let Some(ty) = self.func.ty(val) {
                        rc_tys.push(ty);
                        if let Some(pt) = self.types().pointee(ty) {
                            rc_tys.push(pt);
                        }
                    }
                }
                if let Some(res_ty) = op.result.and_then(|r| self.func.ty(r)) {
                    rc_tys.push(res_ty);
                }
                for ty in rc_tys {
                    if self.cx.view.active_rc.contains(&ty) {
                        self.disq.rc.insert(ty);
                    }
                    let peeled = self.types().peeled(ty);
                    if self.cx.view.active_rc.contains(&peeled) {
                        self.disq.rc.insert(peeled);
                    }
                }
            }
            OpKind::NativeVec(nv) => {
                let mut used = Vec::new();
                nv.action.for_each_use(|val| used.push(val));
                for val in used {
                    self.disq_any_guard(self.val_guard(val));
                }
            }
            OpKind::SoaVec(soa) => {
                let mut used = Vec::new();
                soa.action.for_each_use(|val| used.push(val));
                for val in used {
                    self.disq_any_guard(self.val_guard(val));
                }
            }
            OpKind::CellStore { cell, v } => self.audit_cell_store(*cell, *v),
            OpKind::BorrowView {
                root,
                path,
                mutable,
            } => self.audit_borrow_view(root, path, *mutable),
            OpKind::RawView { root, path, .. } => self.audit_raw_view(op.result, root, path),
            OpKind::Cast { kind, v, from, to } => self.audit_cast(op, kind, *v, *from, *to),
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => self.audit_call(op, callee, args, semantic),
            OpKind::Intrinsic {
                name: iname,
                types: itypes,
                args,
                ..
            } => self.audit_intrinsic(op, *iname, itypes, args),
            OpKind::Host { payload, args } => self.audit_host(op, payload, args),
            OpKind::Drop { root, path, glue } => self.audit_drop(root, path, glue),
            OpKind::Assert { cond, .. } => self.disq_any_guard(self.val_guard(*cond)),
        }
    }

    fn is_drop_glue_fn(&self) -> bool {
        self.cx
            .table
            .get(self.func_name)
            .is_some_and(|it| matches!(it.jir.semantic(), Some(BodySemantic::DropGlue { .. })))
    }

    fn val_is_const_zero_borrow_flag(&self, start: ValueId) -> bool {
        fn const_tree_is_zero_borrow(tree: &ConstTree) -> bool {
            match tree {
                ConstTree::Scalar { bits: 0, .. } => true,
                ConstTree::Aggregate(fields) => {
                    let mut saw_zero = false;
                    for f in fields {
                        if matches!(f, ConstTree::Unit) {
                            continue;
                        }
                        if saw_zero || !const_tree_is_zero_borrow(f) {
                            return false;
                        }
                        saw_zero = true;
                    }
                    saw_zero
                }
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Variant { .. }
                | ConstTree::Reference(_)
                | ConstTree::Slice(_)
                | ConstTree::Global { .. }
                | ConstTree::Address(_)
                | ConstTree::Dyn { .. }
                | ConstTree::SliceAddress { .. }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. }
                | ConstTree::ConstSlot { .. } => false,
            }
        }
        let mut cur = start;
        for _ in 0..8 {
            let mut def_op: Option<&Op> = None;
            'search: for block in &self.func.blocks {
                for op in block.all_ops() {
                    if op.result == Some(cur) {
                        def_op = Some(op);
                        break 'search;
                    }
                }
            }
            let Some(op) = def_op else {
                return false;
            };
            match &op.kind {
                OpKind::Const(tree) => return const_tree_is_zero_borrow(tree),
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => cur = *src,
                OpKind::Aggregate {
                    variant: 0, fields, ..
                } => {
                    let mut non_zst = fields
                        .iter()
                        .copied()
                        .filter(|&f| self.func.ty(f).is_some_and(|t| !self.types().is_zst(t)));
                    let Some(only) = non_zst.next() else {
                        return false;
                    };
                    if non_zst.next().is_some() {
                        return false;
                    }
                    cur = only;
                }
                OpKind::Aggregate { .. }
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
                | OpKind::VtableEq { .. } => return false,
            }
        }
        false
    }

    fn is_zero_init_refcell_aggregate(&self, ty: TypeId, variant: u32, fields: &[ValueId]) -> bool {
        let view = self.cx.view;
        if variant != 0 || fields.len() != 2 || !view.active_cell.contains(&ty) {
            return false;
        }
        if !view
            .discovery
            .cell_candidates
            .get(&ty)
            .is_some_and(|c| c.kind == CellKind::RefCell)
        {
            return false;
        }
        let Some(TypeKind::Adt {
            kind: AdtKind::Struct {
                fields: sfields, ..
            },
            ..
        }) = self.types().get(ty).map(|d| &d.kind)
        else {
            return false;
        };
        if sfields.len() != 2 {
            return false;
        }
        let f0_is_borrow = matches!(
            sfields[FieldIdx(0)].key,
            FieldKey::Name(k) if self.interns.str(k) == Some("borrow")
        );
        let f1_is_value = matches!(
            sfields[FieldIdx(1)].key,
            FieldKey::Name(k) if self.interns.str(k) == Some("value")
        );
        f0_is_borrow
            && f1_is_value
            && self.val_guard(fields[0]) == GuardValClass::None
            && self.val_guard(fields[1]) == GuardValClass::None
            && self.val_is_const_zero_borrow_flag(fields[0])
    }

    fn audit_field(&mut self, base: ValueId, variant: Option<u32>, field: u32) {
        let allow_drop_glue_refcell_val = self.is_drop_glue_fn()
            && variant.is_none()
            && self.func.ty(base).is_some_and(|bty| {
                is_refcell_value_field(self.types(), self.interns, bty, field, self.cx.view)
            });
        if !allow_drop_glue_refcell_val {
            self.disq_direct_base_ty(base);
        }
        match self.val_guard(base) {
            GuardValClass::GuardResult(c)
            | GuardValClass::GuardOption(c, _)
            | GuardValClass::GuardBothResult(c) => {
                if !matches!((variant, field), (Some(0 | 1), 0)) {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardRefOption(c, some_v) => {
                if variant != Some(some_v) || field != 0 {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardMixedResult(owners) => {
                if !matches!((variant, field), (Some(0 | 1), 0)) {
                    for c in owners.into_iter().flatten() {
                        self.disq.cell.insert(c);
                    }
                }
            }
            GuardValClass::GuardErr(c) => {
                // Unwrapping `TryLockError::Poisoned(PoisonError)` or `PoisonError::into_inner`
                // in a dead `Err` arm.
                if !matches!((variant, field), (Some(0) | None, 0)) {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::Guard(c)
            | GuardValClass::GuardRef(c, _)
            | GuardValClass::GuardErrRef(c) => {
                self.disq.cell.insert(c);
            }
            GuardValClass::None => {}
        }
    }

    fn audit_discriminant(&mut self, base: ValueId) {
        self.disq_direct_base_ty(base);
        match self.val_guard(base) {
            GuardValClass::GuardResult(_)
            | GuardValClass::GuardOption(_, _)
            | GuardValClass::GuardRefOption(_, _)
            | GuardValClass::GuardBothResult(_)
            | GuardValClass::GuardMixedResult(_)
            | GuardValClass::GuardErr(_) => {}
            GuardValClass::Guard(c)
            | GuardValClass::GuardRef(c, _)
            | GuardValClass::GuardErrRef(c) => {
                self.disq.cell.insert(c);
            }
            GuardValClass::None => {}
        }
    }

    fn audit_aggregate(&mut self, ty: TypeId, variant: u32, fields: &[ValueId]) {
        // Constructing `Rc`/`Arc`/cell/guard/lock-result/lock-err directly via an `Aggregate`
        // outside supported ops produces a baseline representation and must disqualify it.
        // Local `Option<Guard>` / `Result<Guard, ...>` construction is allowed when each variant
        // matches its declared guard/non-guard payload (never crossing non-drop-glue signatures).
        let view = self.cx.view;
        if let Some(&(owner, some_v)) = view.discovery.guard_option_to_cell.get(&ty) {
            if view.active_cell.contains(&owner) {
                let valid = if variant == some_v {
                    fields.len() == 1 && self.val_guard(fields[0]) == GuardValClass::Guard(owner)
                } else {
                    fields
                        .iter()
                        .all(|&f| self.val_guard(f) == GuardValClass::None)
                };
                if !valid {
                    self.disq.cell.insert(owner);
                    for &f in fields {
                        self.disq_any_guard(self.val_guard(f));
                    }
                }
                return;
            }
        }
        if let Some(&(owner, some_v)) = view.discovery.guard_ref_option_to_cell.get(&ty) {
            if view.active_cell.contains(&owner) {
                let valid = if variant == some_v {
                    fields.len() == 1
                        && matches!(
                            self.val_guard(fields[0]),
                            GuardValClass::GuardRef(c, _) if c == owner
                        )
                } else {
                    fields
                        .iter()
                        .all(|&f| self.val_guard(f) == GuardValClass::None)
                };
                if !valid {
                    self.disq.cell.insert(owner);
                    for &f in fields {
                        self.disq_any_guard(self.val_guard(f));
                    }
                }
                return;
            }
        }
        if let Some(&owner) = view.discovery.guard_both_result_to_cell.get(&ty) {
            if view.active_cell.contains(&owner) {
                let valid = matches!(variant, 0 | 1)
                    && fields.len() == 1
                    && self.val_guard(fields[0]) == GuardValClass::Guard(owner);
                if !valid {
                    self.disq.cell.insert(owner);
                    for &f in fields {
                        self.disq_any_guard(self.val_guard(f));
                    }
                }
                return;
            }
        }
        if let Some(&[o0, o1]) = view.discovery.guard_mixed_result_to_cell.get(&ty) {
            let owners = [
                o0.filter(|c| view.active_cell.contains(c)),
                o1.filter(|c| view.active_cell.contains(c)),
            ];
            if owners[0].is_some() || owners[1].is_some() {
                let valid = (variant as usize) < 2
                    && fields.len() == 1
                    && match owners[variant as usize] {
                        Some(c) => self.val_guard(fields[0]) == GuardValClass::Guard(c),
                        None => self.val_guard(fields[0]) == GuardValClass::None,
                    };
                if !valid {
                    for c in owners.into_iter().flatten() {
                        self.disq.cell.insert(c);
                    }
                    for &f in fields {
                        self.disq_any_guard(self.val_guard(f));
                    }
                }
                return;
            }
        }
        if view.active_rc.contains(&ty) {
            self.disq.rc.insert(ty);
        }
        if view.active_cell.contains(&ty)
            && !self.is_zero_init_refcell_aggregate(ty, variant, fields)
        {
            self.disq.cell.insert(ty);
        }
        disq_guard_maps_for_ty(view.discovery, view.active_cell, ty, &mut self.disq.cell);
        for &f in fields {
            self.disq_non_shared_ref_guard(self.val_guard(f));
        }
    }

    fn audit_deref(&mut self, v: ValueId) {
        match self.val_guard(v) {
            // `<TryLockError<G> as Debug>::fmt` derefs `&TryLockError<G>` to read its discriminant.
            GuardValClass::GuardErrRef(_) | GuardValClass::None => {}
            GuardValClass::Guard(c)
            | GuardValClass::GuardRef(c, _)
            | GuardValClass::GuardResult(c)
            | GuardValClass::GuardOption(c, _)
            | GuardValClass::GuardRefOption(c, _)
            | GuardValClass::GuardBothResult(c)
            | GuardValClass::GuardErr(c) => {
                self.disq.cell.insert(c);
            }
            GuardValClass::GuardMixedResult(owners) => {
                for c in owners.into_iter().flatten() {
                    self.disq.cell.insert(c);
                }
            }
        }
    }

    fn audit_cell_store(&mut self, cell: CellId, v: ValueId) {
        match (self.cell_guard(cell), self.val_guard(v)) {
            (GuardValClass::Guard(c1), GuardValClass::Guard(c2)) if c1 == c2 => {}
            (GuardValClass::GuardRef(c1, false), GuardValClass::GuardRef(c2, false))
                if c1 == c2 => {}
            (GuardValClass::GuardResult(c1), GuardValClass::GuardResult(c2)) if c1 == c2 => {}
            (GuardValClass::GuardOption(c1, _), GuardValClass::GuardOption(c2, _)) if c1 == c2 => {}
            (GuardValClass::GuardRefOption(c1, _), GuardValClass::GuardRefOption(c2, _))
                if c1 == c2 => {}
            (GuardValClass::GuardBothResult(c1), GuardValClass::GuardBothResult(c2))
                if c1 == c2 => {}
            (GuardValClass::GuardMixedResult(a), GuardValClass::GuardMixedResult(b)) if a == b => {}
            (GuardValClass::GuardErr(c1), GuardValClass::GuardErr(c2)) if c1 == c2 => {}
            (GuardValClass::None, GuardValClass::None) => {}
            (g1, g2) => {
                self.disq_any_guard(g1);
                self.disq_any_guard(g2);
            }
        }
    }

    fn audit_borrow_view(&mut self, root: &Root, path: &[Proj], mutable: bool) {
        let Some(rty) = root_ty_of(self.func, root) else {
            return;
        };
        let drop_glue_interns = self.is_drop_glue_fn().then_some(self.interns);
        let _ = audit_place_path_with_drop_glue(
            self.types(),
            rty,
            path,
            self.cx.view,
            self.disq,
            drop_glue_interns,
        );
        match classify_guard_ty(
            self.types(),
            rty,
            self.cx.view.active_cell,
            self.cx.view.discovery,
        ) {
            GuardValClass::Guard(c) => {
                if !path.is_empty() {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardRef(c, false) => {
                if !(path.is_empty() || (matches!(path, [Proj::Deref]) && !mutable)) {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardRef(c, true) => {
                if !(path.is_empty() || matches!(path, [Proj::Deref])) {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardResult(c)
            | GuardValClass::GuardOption(c, _)
            | GuardValClass::GuardBothResult(c) => {
                if !matches!(
                    path,
                    [
                        Proj::Downcast { variant: 0 | 1 },
                        Proj::Field { field: 0, .. }
                    ]
                ) {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardRefOption(c, _) => {
                self.disq.cell.insert(c);
            }
            GuardValClass::GuardMixedResult(owners) => {
                if !matches!(
                    path,
                    [
                        Proj::Downcast { variant: 0 | 1 },
                        Proj::Field { field: 0, .. }
                    ]
                ) {
                    for c in owners.into_iter().flatten() {
                        self.disq.cell.insert(c);
                    }
                }
            }
            GuardValClass::GuardErr(c) => {
                let ok = path.is_empty()
                    || matches!(
                        path,
                        [Proj::Downcast { variant: 0 }, Proj::Field { field: 0, .. }]
                    );
                if !ok {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardErrRef(c) => {
                if !(path.is_empty() || matches!(path, [Proj::Deref])) {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::None => {}
        }
    }

    fn audit_raw_view(&mut self, op_result: Option<ValueId>, root: &Root, path: &[Proj]) {
        let Some(rty) = root_ty_of(self.func, root) else {
            return;
        };
        let types = self.types();
        let view = self.cx.view;
        let final_ty = audit_place_path(types, rty, path, view, self.disq);
        self.disq_any_guard(classify_guard_ty(
            types,
            rty,
            view.active_cell,
            view.discovery,
        ));
        if let Some(ft) = final_ty {
            disq_guard_maps_for_ty(view.discovery, view.active_cell, ft, &mut self.disq.cell);
            // Taking a raw pointer directly to a cell (e.g. `as_ptr` or layout-offset observation)
            // disqualifies it, EXCEPT when it flows exclusively into an immediate shared reborrow
            // `&*unsafe_cell.get()` (as in `thread_local!` `__ConstLocalStorage<RefCell<T>>::get`).
            let fp = types.peeled(ft);
            if view.active_cell.contains(&fp) {
                let safe_reborrow = op_result.is_some_and(|res| {
                    raw_cell_ptr_only_reborrows_shared(self.func, types, res, fp)
                });
                if !safe_reborrow {
                    self.disq.cell.insert(fp);
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "audits every CastKind (PointerCoercion, PtrToPtr, Transmute, DynUpcast) with fail-closed Rc/RefCell/guard checks"
    )]
    fn audit_cast(&mut self, op: &Op, kind: &CastKind, v: ValueId, from: TypeId, to: TypeId) {
        let types = self.types();
        let view = self.cx.view;
        let allow_guard_err_unsize = *kind == CastKind::PointerCoercion
            && matches!(self.val_guard(v), GuardValClass::GuardErrRef(_))
            && is_safe_ref_to_dyn_coercion(types, from, to);
        let allow_shared_guard_ref_subtype = *kind == CastKind::Subtype
            && matches!(
                (
                    self.val_guard(v),
                    classify_guard_ty(types, to, view.active_cell, view.discovery),
                ),
                (
                    GuardValClass::GuardRef(c1, false),
                    GuardValClass::GuardRef(c2, false)
                ) if c1 == c2
            );
        if !allow_guard_err_unsize && !allow_shared_guard_ref_subtype {
            self.disq_any_guard(self.val_guard(v));
        }
        match kind {
            CastKind::Subtype
            | CastKind::IntToInt
            | CastKind::FloatToInt
            | CastKind::FloatToFloat
            | CastKind::IntToFloat => {}
            CastKind::PointerCoercion => {
                if is_fn_item_to_fn_ptr_coercion(types, from, to) {
                    // Fail closed if `Rc<str>::ptr_eq` or `Rc::as_ptr` escapes as a fn pointer.
                    if let Some(TypeKind::FnDef {
                        instance: Some(inst),
                        ..
                    }) = types.get(types.peeled(from)).map(|d| &d.kind)
                    {
                        if let Some(s) = self.interns.str(inst.link_name) {
                            if view.discovery.rc_str_ptr_eq_items.contains(s)
                                || view.discovery.rc_as_ptr_items.contains(s)
                            {
                                if let Some(info) = view.discovery.supported_rc_items.get(s) {
                                    if view.active_rc.contains(&info.rc_ty) {
                                        self.disq.rc.insert(info.rc_ty);
                                    }
                                }
                            }
                        }
                    }
                } else if is_array_to_slice_coercion(types, from, to)
                    || is_same_pointee_mut_to_const_coercion(types, from, to)
                {
                    // Preserves element/pointee types identically (no `CoerceUnsized` type change
                    // on any nested `RefCell`/`Mutex`/`RwLock`).
                } else if let Some(elem_ty) =
                    global_rc_array_to_slice_coercion_elem(types, from, to)
                {
                    // Coupled `rcfree` `Rc<[T; N]> -> Rc<[T]>` (`Arc` likewise): allow ONLY when
                    // BOTH `from` and `to` are active `RcTier::Free` (never `Counted`), share the
                    // same `Rc`/`Arc` container, `from` does not observe `Rc::ptr_eq`/`RcSameAlloc`
                    // (`to`'s `Rc<[T]>::ptr_eq` compares `ta === tb || (ta.$l > 0 && ta.$b === tb.$b
                    // && ta.$o === tb.$o && ta.$l === tb.$l)` so separately coerced clones of the
                    // same non-empty `Rc<[T; N]>` compare equal while distinct empty/non-empty
                    // allocations compare unequal), `from` is a non-empty non-ZST indirect array
                    // (`Sized { indirect: true, zst: false }`, so `RcNew` stores a unique backing
                    // JS array directly), and `to` is a non-ZST, non-`utf16_str` fat slice
                    // (`{ $b, $o, $l }`). If EITHER side is not active `RcTier::Free` (or drops
                    // out on any fixpoint iteration), disqualify BOTH outer `Rc`s while keeping
                    // inner `Rc<str>` / `RefCell` fields inside `T` eligible (`a == b` identically).
                    let from_array_has_ptr_eq =
                        view.discovery.supported_rc_items.values().any(|info| {
                            info.rc_ty == from
                                && matches!(info.op, RcOpKind::PtrEq | RcOpKind::SameAlloc)
                        });
                    let coupled_rcfree_array_slice = !from_array_has_ptr_eq
                        && view.active_rc.contains(&from)
                        && view.active_rc.contains(&to)
                        && view
                            .discovery
                            .rc_candidates
                            .get(&from)
                            .zip(view.discovery.rc_candidates.get(&to))
                            .is_some_and(|(fc, tc)| {
                                fc.is_arc == tc.is_arc
                                    && fc.state == RcPlanState::Active(RcTier::Free)
                                    && tc.state == RcPlanState::Active(RcTier::Free)
                                    && matches!(
                                        fc.payload_kind,
                                        RcPayloadKind::Sized {
                                            indirect: true,
                                            zst: false,
                                        }
                                    )
                                    && matches!(
                                        tc.payload_kind,
                                        RcPayloadKind::Slice {
                                            elem_zst: false,
                                            elem_utf16_str: false,
                                            ..
                                        }
                                    )
                            });
                    if !coupled_rcfree_array_slice {
                        for outer_ty in [from, to] {
                            if view.active_rc.contains(&outer_ty) {
                                self.disq.rc.insert(outer_ty);
                            }
                            let peeled_outer = types.peeled(outer_ty);
                            if view.active_rc.contains(&peeled_outer) {
                                self.disq.rc.insert(peeled_outer);
                            }
                        }
                    }
                    disq_guard_maps_for_ty(
                        view.discovery,
                        view.active_cell,
                        elem_ty,
                        &mut self.disq.cell,
                    );
                } else if let Some(outer_dyn) = classify_outer_dyn_coercion(types, from, to) {
                    match outer_dyn {
                        OuterDynCoercion::SafeRef => {
                            for ty in [from, to] {
                                if view.active_rc.contains(&ty) {
                                    self.disq.rc.insert(ty);
                                }
                                let raw_p = deref_unpeeled(types, ty);
                                if view.active_rc.contains(&raw_p) {
                                    self.disq.rc.insert(raw_p);
                                }
                                let p = deref_peeled(types, ty);
                                if view.active_rc.contains(&p) {
                                    self.disq.rc.insert(p);
                                }
                                for check_ty in [ty, raw_p] {
                                    for map in [
                                        &view.discovery.guard_to_cell,
                                        &view.discovery.guard_result_to_cell,
                                        &view.discovery.guard_both_result_to_cell,
                                    ] {
                                        if let Some(&owner) = map.get(&check_ty) {
                                            if view.active_cell.contains(&owner) {
                                                self.disq.cell.insert(owner);
                                            }
                                        }
                                    }
                                    if let Some(&(owner, _)) =
                                        view.discovery.guard_option_to_cell.get(&check_ty)
                                    {
                                        if view.active_cell.contains(&owner) {
                                            self.disq.cell.insert(owner);
                                        }
                                    }
                                    if let Some(&(owner, _)) =
                                        view.discovery.guard_ref_option_to_cell.get(&check_ty)
                                    {
                                        if view.active_cell.contains(&owner) {
                                            self.disq.cell.insert(owner);
                                        }
                                    }
                                    if let Some(&owners) =
                                        view.discovery.guard_mixed_result_to_cell.get(&check_ty)
                                    {
                                        for owner in owners.into_iter().flatten() {
                                            if view.active_cell.contains(&owner) {
                                                self.disq.cell.insert(owner);
                                            }
                                        }
                                    }
                                    if !allow_guard_err_unsize {
                                        if let Some(&owner) =
                                            view.discovery.guard_err_to_cell.get(&check_ty)
                                        {
                                            if view.active_cell.contains(&owner) {
                                                self.disq.cell.insert(owner);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        OuterDynCoercion::GlobalSmartPtr {
                            from_pointee,
                            to_pointee,
                        } => {
                            // Coupled `rcfree` `Rc<Concrete> -> Rc<dyn Trait>` (`Arc` likewise):
                            // allow ONLY when BOTH `from` and `to` are active `RcTier::Free`
                            // (never `Counted`), share the same `Rc`/`Arc` container, `from` has
                            // a sized payload, `to` has a CHA-verified drop-free monomorphized
                            // `dyn` trait object, and `from_pointee` (plus transparent wrappers)
                            // is not an active `Rc`/cell/guard. If EITHER side is not active
                            // `RcTier::Free` (or drops out on any fixpoint iteration), disqualify
                            // BOTH sides so representations never mix.
                            let mut pointee_is_active_target = false;
                            for pointee in [from_pointee, to_pointee] {
                                let mut cur = pointee;
                                for _ in 0..16 {
                                    if view.active_rc.contains(&cur) {
                                        self.disq.rc.insert(cur);
                                        pointee_is_active_target = true;
                                    }
                                    if view.active_cell.contains(&cur) {
                                        self.disq.cell.insert(cur);
                                        pointee_is_active_target = true;
                                    }
                                    if disq_guard_maps_for_ty(
                                        view.discovery,
                                        view.active_cell,
                                        cur,
                                        &mut self.disq.cell,
                                    ) {
                                        pointee_is_active_target = true;
                                    }
                                    let Some(next) = types
                                        .get(cur)
                                        .and_then(|d| d.js.transparent)
                                        .map(|tf| tf.ty)
                                    else {
                                        break;
                                    };
                                    if next == cur {
                                        break;
                                    }
                                    cur = next;
                                }
                            }
                            let coupled_rcfree_dyn = !pointee_is_active_target
                                && view.active_rc.contains(&from)
                                && view.active_rc.contains(&to)
                                && view
                                    .discovery
                                    .rc_candidates
                                    .get(&from)
                                    .zip(view.discovery.rc_candidates.get(&to))
                                    .is_some_and(|(fc, tc)| {
                                        fc.is_arc == tc.is_arc
                                            && fc.state == RcPlanState::Active(RcTier::Free)
                                            && tc.state == RcPlanState::Active(RcTier::Free)
                                            && fc.dyn_principal.is_none()
                                            && matches!(
                                                fc.payload_kind,
                                                RcPayloadKind::Sized { .. }
                                            )
                                            && tc.dyn_principal.is_some()
                                            && dyn_ty_is_noop_drop(
                                                types,
                                                tc.payload_ty,
                                                self.cx.heap,
                                                &view.discovery.local_noop_drop_dyn,
                                            )
                                    });
                            if !coupled_rcfree_dyn {
                                for outer_ty in [from, to] {
                                    if view.active_rc.contains(&outer_ty) {
                                        self.disq.rc.insert(outer_ty);
                                    }
                                    let peeled_outer = types.peeled(outer_ty);
                                    if view.active_rc.contains(&peeled_outer) {
                                        self.disq.rc.insert(peeled_outer);
                                    }
                                }
                            }
                        }
                    }
                } else if self.is_fmt_placeholder_rc_cast(op, kind, v, from, to) {
                    // Safe `&T -> *const T` / `&T -> NonNull<Opaque>` erasure feeding exclusively
                    // into `core::fmt::rt::ArgumentType::Placeholder` with a concrete, reachable,
                    // SSA-audited formatter (e.g. `<Rc<str> as Display>::fmt`) whose parameter 0
                    // matches `&T`.
                } else if self.is_safe_cell_ref_to_raw_reborrow(op, from, to) {
                    // Safe `&UnsafeCell<RefCell<T>> -> *const UnsafeCell<RefCell<T>>` coercion
                    // inside `thread_local!` `__ConstLocalStorage<RefCell<T>>::get` whose raw
                    // pointer flows exclusively into `&*ptr` producing `&RefCell<T>`.
                } else {
                    // Structural `CoerceUnsized` (e.g. `Rc<RefCell<[T; N]>> -> Rc<RefCell<[T]>>`,
                    // `Box<Mutex<Concrete>> -> Box<Mutex<dyn Tr>>`) or `&T -> *const T` can change
                    // a nested cell's monomorphic `TypeId` into an unsized baseline cell: fail
                    // closed on every active `Rc`/cell/guard mentioned in `from` or `to`.
                    self.type_memo
                        .collect_mentioned_targets(types, from, view, self.disq);
                    self.type_memo
                        .collect_mentioned_targets(types, to, view, self.disq);
                }
            }
            CastKind::DynUpcast { .. } => {
                let coupled_rcfree_upcast = view.active_rc.contains(&from)
                    && view.active_rc.contains(&to)
                    && view
                        .discovery
                        .rc_candidates
                        .get(&from)
                        .zip(view.discovery.rc_candidates.get(&to))
                        .is_some_and(|(fc, tc)| {
                            fc.is_arc == tc.is_arc
                                && fc.state == RcPlanState::Active(RcTier::Free)
                                && tc.state == RcPlanState::Active(RcTier::Free)
                                && fc.dyn_principal.is_some()
                                && tc.dyn_principal.is_some()
                                && dyn_ty_is_noop_drop(
                                    types,
                                    fc.payload_ty,
                                    self.cx.heap,
                                    &view.discovery.local_noop_drop_dyn,
                                )
                                && dyn_ty_is_noop_drop(
                                    types,
                                    tc.payload_ty,
                                    self.cx.heap,
                                    &view.discovery.local_noop_drop_dyn,
                                )
                        });
                if !coupled_rcfree_upcast {
                    for ty in [from, to] {
                        if view.active_rc.contains(&ty) {
                            self.disq.rc.insert(ty);
                        }
                        let raw_p = deref_unpeeled(types, ty);
                        if view.active_rc.contains(&raw_p) {
                            self.disq.rc.insert(raw_p);
                        }
                        let p = deref_peeled(types, ty);
                        if view.active_rc.contains(&p) {
                            self.disq.rc.insert(p);
                        }
                        // Also walk transparent/nested wrappers such as `Pin<Rc<dyn Sub>>` so
                        // non-coupled upcasts fail closed instead of leaving `rcfree` active.
                        self.type_memo
                            .collect_mentioned_targets(types, ty, view, self.disq);
                    }
                }
            }
            CastKind::Transmute
            | CastKind::PtrToPtr
            | CastKind::PointerExposeProvenance
            | CastKind::PointerWithExposedProvenance
            | CastKind::FnPtrToPtr => {
                if !is_harmless_rc_cell_cast(
                    self.func,
                    self.interns,
                    op.result,
                    kind,
                    (from, to),
                    self.alloc_non_zeroed,
                    view,
                ) && !self.is_fmt_placeholder_rc_cast(op, kind, v, from, to)
                    && !self.is_authenticated_dyn_any_downcast(op, kind, from, to)
                {
                    self.type_memo
                        .collect_cast_mentioned_targets(types, from, to, view, self.disq);
                }
            }
        }
    }

    /// Returns `true` iff `op` is a `PtrToPtr` downcast from an authenticated `*const/*mut dyn
    /// core::any::Any` to a concrete sized non-byte, non-`dyn`, non-active-`Rc`/cell/guard pointer
    /// `*const/*mut T` without mutability escalation (`*const -> *mut` rejected), and every
    /// transitive use of `op.result` stays within deref/borrow/store-through (never escaping or
    /// reinterpreting raw bytes).
    fn is_authenticated_dyn_any_downcast(
        &self,
        op: &Op,
        kind: &CastKind,
        from: TypeId,
        to: TypeId,
    ) -> bool {
        if *kind != CastKind::PtrToPtr {
            return false;
        }
        let Some(res) = op.result else {
            return false;
        };
        let types = self.types();
        let view = self.cx.view;
        if view.discovery.authenticated_any_principals.is_empty() {
            return false;
        }
        let Some(TypeKind::RawPointer {
            pointee: from_pt,
            mutable: from_mut,
        }) = types.get(types.peeled(from)).map(|d| &d.kind)
        else {
            return false;
        };
        let Some(TypeKind::RawPointer {
            pointee: to_pt,
            mutable: to_mut,
        }) = types.get(types.peeled(to)).map(|d| &d.kind)
        else {
            return false;
        };
        // Reject `*const dyn Any -> *mut T` mutability escalation.
        if *to_mut && !*from_mut {
            return false;
        }
        let Some(TypeKind::Dynamic {
            principal: Some(key),
            ..
        }) = types.get(types.peeled(*from_pt)).map(|d| &d.kind)
        else {
            return false;
        };
        if !view
            .discovery
            .authenticated_any_principals
            .contains(&key.def)
        {
            return false;
        }
        let Some(to_desc) = types.get(*to_pt) else {
            return false;
        };
        if !to_desc.layout.is_sized()
            || types.unsized_tail(*to_pt).is_some()
            || types.byte_element(*to_pt)
        {
            return false;
        }
        let to_peeled = types.peeled(*to_pt);
        if view.active_rc.contains(to_pt)
            || view.active_rc.contains(&to_peeled)
            || view.active_cell.contains(to_pt)
            || view.active_cell.contains(&to_peeled)
            || classify_guard_ty(types, *to_pt, view.active_cell, view.discovery)
                != GuardValClass::None
            || is_any_guard_ty(view.discovery, *to_pt)
            || is_any_guard_ty(view.discovery, to_peeled)
        {
            return false;
        }
        if matches!(
            types.get(to_peeled).map(|d| &d.kind),
            Some(
                TypeKind::Dynamic { .. }
                    | TypeKind::Slice(_)
                    | TypeKind::Str
                    | TypeKind::Opaque
                    | TypeKind::Foreign(_)
                    | TypeKind::Never
                    | TypeKind::Adt {
                        kind: AdtKind::Union { .. } | AdtKind::Opaque,
                        ..
                    }
            ) | None
        ) {
            return false;
        }

        // Verify all transitive uses of `res` remain local derefs / borrows / (mutable) stores.
        let mut uses: HashMap<ValueId, Vec<&Op>> = HashMap::new();
        let mut edge_targets: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
        let mut non_edge_term_used: BTreeSet<ValueId> = BTreeSet::new();
        for block in &self.func.blocks {
            for uop in block.all_ops() {
                uop.kind.for_each_use(|u| {
                    uses.entry(u).or_default().push(uop);
                });
            }
            match &block.term {
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) | RTerm::Switch { scrut: v, .. } => {
                    non_edge_term_used.insert(*v);
                }
                RTerm::Return(None)
                | RTerm::Throw(None)
                | RTerm::Goto(_)
                | RTerm::Unreachable
                | RTerm::Invoke { .. } => {}
            }
            block.term.for_each_target(|t| {
                for (&param, &arg) in self.func.blocks[t.block].params.iter().zip(&t.args) {
                    edge_targets.entry(arg).or_default().push(param);
                }
            });
        }
        let mut stack = vec![res];
        let mut seen = BTreeSet::new();
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            if seen.len() > 32 || non_edge_term_used.contains(&cur) {
                return false;
            }
            if let Some(params) = edge_targets.get(&cur) {
                stack.extend(params.iter().copied());
            }
            let Some(cur_uses) = uses.get(&cur) else {
                continue;
            };
            for uop in cur_uses {
                match &uop.kind {
                    OpKind::Copy(u)
                    | OpKind::Move(u)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: u,
                        ..
                    } if *u == cur => {
                        let Some(r) = uop.result else { return false };
                        stack.push(r);
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Deref(p) if *p == cur => {}
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable,
                    } if *r == cur
                        && path.first() == Some(&Proj::Deref)
                        && (!*mutable || *to_mut) => {}
                    OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur && *to_mut => {}
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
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
                    | OpKind::VtableEq { .. } => return false,
                }
            }
        }
        true
    }

    /// Returns `true` iff `op` is a 1-step (`&U -> *const ZST`) or 2-step (`&U -> *const U` then
    /// `*const U -> *const ZST`) reference erasure flowing **exclusively** into
    /// `core::fmt::rt::ArgumentType::Placeholder { value, formatter }` with a concrete, reachable,
    /// SSA-audited formatter function whose parameter 0 is an immutable `&U` matching `U` exactly.
    ///
    /// This preserves `rcfree`/`rc_counted` on `Rc<str>` / `Rc<T>` formatted via `Display`/`Debug`
    /// while remaining fail closed on `Pointer::fmt` (caught when auditing `Pointer::fmt`'s SSA
    /// body), mismatched formatter signatures (type-punning), arbitrary raw pointers, fake
    /// user-crate `Placeholder` enums, and active cell/guard types.
    fn is_fmt_placeholder_rc_cast(
        &self,
        op: &Op,
        kind: &CastKind,
        v: ValueId,
        from: TypeId,
        to: TypeId,
    ) -> bool {
        if !matches!(
            kind,
            CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Transmute
        ) {
            return false;
        }
        let Some(res) = op.result else {
            return false;
        };
        let types = self.types();
        let view = self.cx.view;
        for ty in [from, to] {
            if classify_guard_ty(types, ty, view.active_cell, view.discovery) != GuardValClass::None
            {
                return false;
            }
        }
        let Some((from_pt, from_raw, from_mut)) = ptr_pointee_unpeeled(types, from) else {
            return false;
        };
        let Some((to_pt, to_raw, _)) = ptr_pointee_unpeeled(types, to) else {
            return false;
        };
        if !to_raw || types.is_zst(from_pt) || types.unsized_tail(from_pt).is_some() {
            return false;
        }
        if !types.get(from_pt).is_some_and(|d| d.layout.is_sized())
            || view.active_cell.contains(&types.peeled(from_pt))
            || classify_guard_ty(types, from_pt, view.active_cell, view.discovery)
                != GuardValClass::None
        {
            return false;
        }

        // Verify valid step-1 (`&U -> *const U`), 1-step (`&U -> *const ZST`), or step-2
        // (`*const U -> *const ZST` originating from a local immutable `&U`).
        let is_valid_step = if !from_raw {
            // Require immutable `&U` (never `&mut U`).
            !from_mut && (types.is_zst(to_pt) || to_pt == from_pt)
        } else {
            types.is_zst(to_pt) && raw_ptr_originates_from_immut_ref(self.func, types, v, from_pt)
        };
        if !is_valid_step {
            return false;
        }

        // Verify `res` flows exclusively into `core::fmt::rt::ArgumentType::Placeholder` with a
        // concrete, reachable, SSA-audited formatter expecting `&from_pt`.
        val_only_flows_to_audited_fmt_placeholder(self.func, self.interns, self.cx, res, from_pt)
    }

    fn audit_native_rc_call(
        &mut self,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
    ) {
        let view = self.cx.view;
        if view.active_rc.is_empty() {
            return;
        }
        let direct_name = if let RCallee::Direct { link_name, .. } = callee {
            self.interns.str(*link_name)
        } else {
            None
        };
        let native_rc_op = match semantic {
            CallSemantic::Standard(std_op) if std_op.is_native_rc_or_weak() => Some(*std_op),
            CallSemantic::Ordinary
            | CallSemantic::GlobalAllocator
            | CallSemantic::RawParts
            | CallSemantic::Standard(_)
            | CallSemantic::Host(_) => direct_name
                .and_then(|s| self.cx.table.get(s))
                .and_then(crate::analysis::reach::item_standard_op)
                .filter(|std_op| std_op.is_native_rc_or_weak()),
        };
        let Some(std_op) = native_rc_op else {
            return;
        };
        let is_active_supported_rc = direct_name.is_some_and(|s| {
            view.discovery
                .supported_rc_items
                .get(s)
                .is_some_and(|info| view.active_rc.contains(&info.rc_ty))
        });
        if is_active_supported_rc {
            return;
        }
        let types = self.types();
        match crate::analysis::heap::native_rc::classify_native_rc_call_target(
            self.func, types, op.result, std_op, args,
        ) {
            Some(crate::analysis::heap::native_rc::NativeRcHookTarget::Handle(h)) => {
                if view.active_rc.contains(&h) {
                    self.disq.rc.insert(h);
                }
                if crate::analysis::heap::is_global_weak_ty(types, h) {
                    // When no `Weak<T, Global>` (or coerced subtype) can ever be constructed in
                    // `reachable`, any dead `NativeWeakDrop` call is unreachable at runtime and
                    // must not disqualify `Rc<T>` / `Arc<T>` from `rcfree`.
                    if std_op == StandardOperation::NativeWeakDrop
                        && !self.cx.constructed_weaks.is_weak_constructed(
                            types,
                            h,
                            self.cx.heap.std_crate_ids(),
                        )
                    {
                        return;
                    }
                    if let Some((pt, _)) =
                        crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                            types,
                            h,
                            self.cx.heap.std_crate_ids(),
                        )
                    {
                        let peeled_pt = types.peeled(pt);
                        for &rc_ty in view.active_rc {
                            if let Some(cand) = view.discovery.rc_candidates.get(&rc_ty) {
                                if cand.payload_ty == pt
                                    || types.peeled(cand.payload_ty) == peeled_pt
                                {
                                    self.disq.rc.insert(rc_ty);
                                }
                            }
                        }
                    }
                }
            }
            Some(crate::analysis::heap::native_rc::NativeRcHookTarget::Pointee(pt)) => {
                let peeled_pt = types.peeled(pt);
                for &rc_ty in view.active_rc {
                    if let Some(cand) = view.discovery.rc_candidates.get(&rc_ty) {
                        if cand.payload_ty == pt || types.peeled(cand.payload_ty) == peeled_pt {
                            self.disq.rc.insert(rc_ty);
                        }
                    }
                }
            }
            None => {
                for &arg in args {
                    if let Some(aty) = self.func.ty(arg) {
                        self.type_memo
                            .collect_mentioned_targets(types, aty, view, self.disq);
                    }
                }
                if let Some(rty) = op.result.and_then(|r| self.func.ty(r)) {
                    self.type_memo
                        .collect_mentioned_targets(types, rty, view, self.disq);
                }
            }
        }
    }

    fn audit_call(&mut self, op: &Op, callee: &RCallee, args: &[ValueId], semantic: &CallSemantic) {
        if let CallSemantic::Host(payload) = semantic {
            self.audit_host(op, payload, args);
            return;
        }
        // When `NativeRc` is enabled, `filter_live_for_repr` and `reachable_excluding_active` skip
        // `NativeRc*`/`NativeWeak*` fallback bodies. Any call to a `NativeRc*`/`NativeWeak*` op
        // that is NOT an active `supported_rc_item` (e.g. `downgrade`, `into_raw`, `Weak::*`, or
        // `new_cyclic_*`) must therefore disqualify the matching `active_rc` candidate so `rc_cell`
        // declines it cleanly to Tier-2 `NativeRc` instead of mixing representations.
        self.audit_native_rc_call(op, callee, args, semantic);
        let view = self.cx.view;
        // Verify every call site to `Rc<str>::ptr_eq` / `Arc<str>::ptr_eq` is a pure `PartialEq`
        // identity shortcut (`ptr_eq(a, b) || *a == *b` / `!ptr_eq(a, b) && *a != *b`), where
        // value equality on JS strings (`a === b`) is 100% observationally identical. Fail closed
        // on any user or non-`PartialEq` call.
        if let RCallee::Direct { link_name, .. } = callee {
            if let Some(s) = self.interns.str(*link_name) {
                if let Some(peq_name) = view.discovery.rc_str_ptr_eq_items.get(s) {
                    if let Some(info) = view.discovery.supported_rc_items.get(peq_name) {
                        if view.active_rc.contains(&info.rc_ty) {
                            if is_verified_rc_str_partial_eq_shortcut(
                                self.func,
                                self.interns,
                                self.cx.table,
                                self.cx.heap.std_crate_ids(),
                                view,
                                op,
                                args,
                                info.rc_ty,
                            ) {
                                self.disq
                                    .verified_rc_str_ptr_eq_items
                                    .insert(peq_name.clone());
                            } else {
                                self.disq.rc.insert(info.rc_ty);
                            }
                        }
                    }
                }
                if let Some(ap_name) = view.discovery.rc_as_ptr_items.get(s) {
                    if let Some(info) = view.discovery.supported_rc_items.get(ap_name) {
                        if view.active_rc.contains(&info.rc_ty) {
                            let is_rcfree_unique_obj = view
                                .discovery
                                .rc_candidates
                                .get(&info.rc_ty)
                                .is_some_and(|cand| {
                                    cand.state == RcPlanState::Active(RcTier::Free)
                                        && cand.dyn_principal.is_none()
                                        && matches!(
                                            cand.payload_kind,
                                            RcPayloadKind::Sized {
                                                indirect: true,
                                                zst: false,
                                            }
                                        )
                                        && is_verified_rc_as_ptr_identity_only_use(
                                            self.func,
                                            self.interns,
                                            op,
                                            cand.payload_ty,
                                            self.cx.committed_map_bodies,
                                            self.cx.committed_map_proofs,
                                        )
                                });
                            if is_rcfree_unique_obj {
                                self.disq.verified_rc_as_ptr_items.insert(ap_name.clone());
                            } else {
                                self.disq.rc.insert(info.rc_ty);
                            }
                        }
                    }
                }
            }
        }
        let cell_info = if let RCallee::Direct { link_name, .. } = callee {
            self.interns
                .str(*link_name)
                .and_then(|s| view.discovery.supported_cell_items.get(s))
                .filter(|info| view.active_cell.contains(&info.cell_ty))
        } else {
            None
        };
        if let Some(info) = cell_info {
            if matches!(
                info.op,
                CellOpKind::Borrow
                    | CellOpKind::BorrowMut
                    | CellOpKind::TryBorrow
                    | CellOpKind::TryBorrowMut
                    | CellOpKind::Replace
            ) {
                self.has_active_cell_borrow = true;
            }
        }
        // Verify guard values/refs only flow into supported guard ops.
        for (idx, &arg) in args.iter().enumerate() {
            match self.val_guard(arg) {
                GuardValClass::Guard(c)
                | GuardValClass::GuardResult(c)
                | GuardValClass::GuardOption(c, _)
                | GuardValClass::GuardRefOption(c, _)
                | GuardValClass::GuardBothResult(c) => {
                    self.disq.cell.insert(c);
                }
                GuardValClass::GuardMixedResult(owners) => {
                    for c in owners.into_iter().flatten() {
                        self.disq.cell.insert(c);
                    }
                }
                GuardValClass::GuardRef(c, is_mut) => {
                    let is_supported_op = idx == 0
                        && cell_info.is_some_and(|info| {
                            info.cell_ty == c
                                && matches!(
                                    info.op,
                                    CellOpKind::RefDeref
                                        | CellOpKind::RefMutDeref
                                        | CellOpKind::GuardDropGlue
                                        | CellOpKind::RefMutDerefMut
                                )
                                && (is_mut || info.op != CellOpKind::RefMutDerefMut)
                        });
                    let is_audited_shared_callee = !is_mut
                        && matches!(
                            callee,
                            RCallee::Direct { link_name, .. }
                                if self
                                    .interns
                                    .str(*link_name)
                                    .is_some_and(|s| self.cx.audited_ssa_fns.contains(s))
                        );
                    if !is_supported_op && !is_audited_shared_callee {
                        self.disq.cell.insert(c);
                    }
                }
                GuardValClass::GuardErr(c) | GuardValClass::GuardErrRef(c) => {
                    // Only allowed when passing `PoisonError<G>` / `TryLockError<G>` (by value or
                    // `&`) to a direct reachable function (whose body is audited, e.g.
                    // `core::result::unwrap_failed` or `Debug::fmt` in the unreachable `Err` arm).
                    let ok = if let RCallee::Direct { link_name, .. } = callee {
                        self.interns
                            .str(*link_name)
                            .is_some_and(|s| self.cx.reachable.contains(s))
                    } else {
                        false
                    };
                    if !ok {
                        self.disq.cell.insert(c);
                    }
                }
                GuardValClass::None => {}
            }
        }
        // Verify any call producing a guard or `LockResult`/`TryLockResult` is an active supported
        // cell borrow op.
        if let Some(res) = op.result {
            match self.val_guard(res) {
                GuardValClass::Guard(c) => {
                    let ok = cell_info.is_some_and(|info| {
                        info.cell_ty == c
                            && matches!(info.op, CellOpKind::Borrow | CellOpKind::BorrowMut)
                    });
                    if !ok {
                        self.disq.cell.insert(c);
                    }
                }
                GuardValClass::GuardResult(c) => {
                    let ok = cell_info.is_some_and(|info| {
                        info.cell_ty == c
                            && matches!(
                                info.op,
                                CellOpKind::Borrow
                                    | CellOpKind::BorrowMut
                                    | CellOpKind::TryBorrow
                                    | CellOpKind::TryBorrowMut
                            )
                    });
                    if !ok {
                        self.disq.cell.insert(c);
                    }
                }
                GuardValClass::GuardRef(c, false) => {
                    let ok = matches!(
                        callee,
                        RCallee::Direct { link_name, .. }
                            if self
                                .interns
                                .str(*link_name)
                                .is_some_and(|s| self.cx.audited_ssa_fns.contains(s))
                    );
                    if !ok {
                        self.disq.cell.insert(c);
                    }
                }
                GuardValClass::GuardRef(c, true)
                | GuardValClass::GuardOption(c, _)
                | GuardValClass::GuardRefOption(c, _)
                | GuardValClass::GuardBothResult(c)
                | GuardValClass::GuardErr(c)
                | GuardValClass::GuardErrRef(c) => {
                    self.disq.cell.insert(c);
                }
                GuardValClass::GuardMixedResult(owners) => {
                    for c in owners.into_iter().flatten() {
                        self.disq.cell.insert(c);
                    }
                }
                GuardValClass::None => {}
            }
        }
    }

    fn audit_intrinsic(
        &mut self,
        op: &Op,
        iname: mires_object::jir::interns::StrId,
        itypes: &[TypeId],
        args: &[ValueId],
    ) {
        for &arg in args {
            self.disq_any_guard(self.val_guard(arg));
        }
        let iname_str = self.interns.str(iname).unwrap_or("");
        let safe_value_intrinsic = match IntrinsicId::from_name(iname_str) {
            IntrinsicId::ReadViaCopy
            | IntrinsicId::WriteViaMove
            | IntrinsicId::TypedSwapNonOverlapping
            | IntrinsicId::Copy
            | IntrinsicId::CopyNonOverlapping
            | IntrinsicId::Offset
            | IntrinsicId::ArithOffset
            | IntrinsicId::PtrOffsetFrom
            | IntrinsicId::PtrOffsetFromUnsigned
            | IntrinsicId::SizeOf
            | IntrinsicId::SizeOfVal
            | IntrinsicId::AlignOf
            | IntrinsicId::PrefAlignOf
            | IntrinsicId::AlignOfVal
            | IntrinsicId::MinAlignOfVal
            | IntrinsicId::NeedsDrop
            | IntrinsicId::TypeId
            | IntrinsicId::TypeName
            | IntrinsicId::ColdPath
            | IntrinsicId::AssertInhabited
            | IntrinsicId::AssertMemUninitializedValid
            | IntrinsicId::BlackBox
            | IntrinsicId::Forget
            | IntrinsicId::SliceGetUnchecked => true,
            // Fail closed on transmutes, byte comparisons/writes, volatile/atomic ops,
            // pointer-metadata/mask/aggregate ops, and arbitrary callbacks.
            IntrinsicId::SubPtr
            | IntrinsicId::Transmute
            | IntrinsicId::TransmuteUnchecked
            | IntrinsicId::PtrGuaranteedCmp
            | IntrinsicId::PtrMetadata
            | IntrinsicId::PtrMask
            | IntrinsicId::AggregateRawPtr
            | IntrinsicId::WriteBytes
            | IntrinsicId::VolatileLoad
            | IntrinsicId::VolatileStore
            | IntrinsicId::VolatileMemOp
            | IntrinsicId::NontemporalStore
            | IntrinsicId::AtomicLoad
            | IntrinsicId::AtomicStore
            | IntrinsicId::AtomicRmw(_)
            | IntrinsicId::AtomicCmpXchg { .. }
            | IntrinsicId::AtomicFence
            | IntrinsicId::AtomicSingleThreadFence
            | IntrinsicId::AtomicOther
            | IntrinsicId::CallerLocation
            | IntrinsicId::Prefetch
            | IntrinsicId::RustcPeek
            | IntrinsicId::Breakpoint
            | IntrinsicId::AssertZeroValid
            | IntrinsicId::Assume
            | IntrinsicId::Likely
            | IntrinsicId::Unlikely
            | IntrinsicId::SelectUnpredictable
            | IntrinsicId::IsValStaticallyKnown
            | IntrinsicId::UbChecks
            | IntrinsicId::ContractChecks
            | IntrinsicId::OverflowChecks
            | IntrinsicId::CatchUnwind
            | IntrinsicId::ConstEvalSelect
            | IntrinsicId::Abort
            | IntrinsicId::Unreachable
            | IntrinsicId::VtableSize
            | IntrinsicId::VtableAlign
            | IntrinsicId::TypeIdEq
            | IntrinsicId::ExactDiv
            | IntrinsicId::ThreeWayCompare
            | IntrinsicId::CarryingMulAdd
            | IntrinsicId::UncheckedArith(_)
            | IntrinsicId::WrappingArith(_)
            | IntrinsicId::SaturatingArith(_)
            | IntrinsicId::OverflowingArith(_)
            | IntrinsicId::BitOp(_)
            | IntrinsicId::FloatOp(_)
            | IntrinsicId::CompareBytes
            | IntrinsicId::RawEq
            | IntrinsicId::DiscriminantValue
            | IntrinsicId::VariantCount
            | IntrinsicId::Unknown => false,
        };
        if !safe_value_intrinsic {
            if matches!(
                IntrinsicId::from_name(iname_str),
                IntrinsicId::Transmute | IntrinsicId::TransmuteUnchecked
            ) && args.len() == 1
                && itypes.len() == 2
                && self.is_fmt_placeholder_rc_cast(
                    op,
                    &CastKind::Transmute,
                    args[0],
                    itypes[0],
                    itypes[1],
                )
            {
                return;
            }
            let types = self.types();
            let view = self.cx.view;
            for &t in itypes {
                self.type_memo
                    .collect_mentioned_targets(types, t, view, self.disq);
            }
            for &a in args {
                if let Some(at) = self.func.ty(a) {
                    self.type_memo
                        .collect_mentioned_targets(types, at, view, self.disq);
                }
            }
            if let Some(rt) = op.result.and_then(|r| self.func.ty(r)) {
                self.type_memo
                    .collect_mentioned_targets(types, rt, view, self.disq);
            }
        }
    }

    fn audit_host(&mut self, op: &Op, payload: &HostPayload, args: &[ValueId]) {
        let types = self.types();
        let view = self.cx.view;
        if is_repr_opaque_host_payload(self.interns, payload) {
            // Repr-opaque carriers (`opaquetojs`/`opaquefromjs`, `HostBox`, callbacks, `Try`,
            // `Task`/`Spawn`/`FuturePromise`, `mires.map.*`) never inspect or marshal `Rc`/cell
            // internals, but cell guards (`Ref`/`RefMut`/`MutexGuard`/`RwLock*Guard`) and their
            // `LockResult`/`PoisonError` wrappers must still never escape across host boundaries.
            for &a in args {
                if let Some(at) = self.func.ty(a) {
                    self.type_memo
                        .collect_sig_guards(types, at, view, false, &mut self.disq.cell);
                }
            }
            if let Some(rt) = op.result.and_then(|r| self.func.ty(r)) {
                self.type_memo
                    .collect_sig_guards(types, rt, view, false, &mut self.disq.cell);
            }
            return;
        }
        for &a in args {
            if let Some(at) = self.func.ty(a) {
                self.type_memo
                    .collect_mentioned_targets(types, at, view, self.disq);
            }
        }
        if let Some(rt) = op.result.and_then(|r| self.func.ty(r)) {
            self.type_memo
                .collect_mentioned_targets(types, rt, view, self.disq);
        }
    }

    fn audit_drop(&mut self, root: &Root, path: &[Proj], glue: &DropGlue) {
        let Some(rty) = root_ty_of(self.func, root) else {
            return;
        };
        let types = self.types();
        let view = self.cx.view;
        let drop_glue_interns = self.is_drop_glue_fn().then_some(self.interns);
        let _ =
            audit_place_path_with_drop_glue(types, rty, path, view, self.disq, drop_glue_interns);
        // `DropGlue::None` on a guard or guard wrapper appears in Stage 2 (post-O) when Stage 1
        // already replaced the guard's drop glue with a no-op `{ return; }` and `opt::dce` pruned
        // the `DropGlue::Direct` edge (`GuardOverlapChecker` still tracks and releases the token).
        let is_cell_drop = |cell_ty: TypeId, expected: CellOpKind| match glue {
            DropGlue::None => true,
            DropGlue::Direct(d) => self
                .interns
                .str(d.link_name)
                .and_then(|s| view.discovery.supported_cell_items.get(s))
                .is_some_and(|info| info.cell_ty == cell_ty && info.op == expected),
            DropGlue::Dynamic => false,
        };
        match classify_guard_ty(types, rty, view.active_cell, view.discovery) {
            GuardValClass::Guard(c) => {
                if !(path.is_empty() && is_cell_drop(c, CellOpKind::GuardDropGlue)) {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardResult(c) => {
                let ok = (path.is_empty() && is_cell_drop(c, CellOpKind::GuardResultDropGlue))
                    || (matches!(
                        path,
                        [Proj::Downcast { variant: 0 }, Proj::Field { field: 0, .. }]
                    ) && is_cell_drop(c, CellOpKind::GuardDropGlue))
                    || (matches!(
                        path,
                        [Proj::Downcast { variant: 1 }, Proj::Field { field: 0, .. }]
                    ) && is_cell_drop(c, CellOpKind::GuardResultDropGlue));
                if !ok {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardOption(c, some_v) => {
                let ok = (path.is_empty() && is_cell_drop(c, CellOpKind::GuardResultDropGlue))
                    || (matches!(
                        path,
                        [Proj::Downcast { variant }, Proj::Field { field: 0, .. }]
                            if *variant == some_v
                    ) && is_cell_drop(c, CellOpKind::GuardDropGlue));
                if !ok {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardBothResult(c) => {
                let ok = (path.is_empty() && is_cell_drop(c, CellOpKind::GuardResultDropGlue))
                    || (matches!(
                        path,
                        [
                            Proj::Downcast { variant: 0 | 1 },
                            Proj::Field { field: 0, .. }
                        ]
                    ) && is_cell_drop(c, CellOpKind::GuardDropGlue));
                if !ok {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardMixedResult(owners) => {
                let is_mixed_whole_drop = path.is_empty()
                    && matches!(glue, DropGlue::Direct(d) if self
                        .interns
                        .str(d.link_name)
                        .and_then(|s| view.discovery.mixed_guard_result_drop_glues.get(s))
                        .is_some_and(|&(res_ty, _)| res_ty == rty));
                let is_variant_drop = match path {
                    [Proj::Downcast { variant }, Proj::Field { field: 0, .. }]
                        if (*variant as usize) < 2 =>
                    {
                        match owners[*variant as usize] {
                            Some(c) => is_cell_drop(c, CellOpKind::GuardDropGlue),
                            None => match glue {
                                DropGlue::None => true,
                                DropGlue::Direct(_) => !owners
                                    .into_iter()
                                    .flatten()
                                    .any(|c| is_cell_drop(c, CellOpKind::GuardDropGlue)),
                                DropGlue::Dynamic => false,
                            },
                        }
                    }
                    _ => false,
                };
                if !is_mixed_whole_drop && !is_variant_drop {
                    for c in owners.into_iter().flatten() {
                        self.disq.cell.insert(c);
                    }
                }
            }
            GuardValClass::GuardErr(c) => {
                let ok = (path.is_empty() && is_cell_drop(c, CellOpKind::GuardResultDropGlue))
                    || (matches!(
                        path,
                        [Proj::Downcast { variant: 0 }, Proj::Field { field: 0, .. }]
                    ) && is_cell_drop(c, CellOpKind::GuardResultDropGlue))
                    || (matches!(path, [Proj::Field { field: 0, .. }])
                        && is_cell_drop(c, CellOpKind::GuardDropGlue));
                if !ok {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardRefOption(c, _) => {
                if !matches!(glue, DropGlue::None) {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardRef(c, false) => {
                if !matches!(glue, DropGlue::None) {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardRef(c, true) | GuardValClass::GuardErrRef(c) => {
                self.disq.cell.insert(c);
            }
            GuardValClass::None => {}
        }
    }

    fn is_safe_cell_ref_to_raw_reborrow(&self, op: &Op, from: TypeId, to: TypeId) -> bool {
        let Some(res) = op.result else {
            return false;
        };
        let types = self.types();
        let (Some((from_pt, false, false)), Some((to_pt, true, _))) = (
            ptr_pointee_unpeeled(types, from),
            ptr_pointee_unpeeled(types, to),
        ) else {
            return false;
        };
        let fp = types.peeled(from_pt);
        fp == types.peeled(to_pt)
            && self.cx.view.active_cell.contains(&fp)
            && raw_cell_ptr_only_reborrows_shared(self.func, types, res, fp)
    }

    /// Exhaustively verifies that `self.func` is a pure compiler-generated `DropGlue` for a
    /// `guard_mixed_result_to_cell` `Result<Ref/RefMut<U>, Ref/RefMut<T>>` that only switches on
    /// the discriminant and drops each variant via its own `Ref`/`RefMut` drop glue (never
    /// escaping either guard or calling user code).
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive SSA drop-glue verifier over aliases, projections, drop targets, and terminators"
    )]
    fn is_pure_mixed_guard_result_drop_glue(&self) -> bool {
        let view = self.cx.view;
        let Some(&(res_ty, raw_owners)) = view
            .discovery
            .mixed_guard_result_drop_glues
            .get(self.func_name)
        else {
            return false;
        };
        let active_owners = [
            raw_owners[0].filter(|c| view.active_cell.contains(c)),
            raw_owners[1].filter(|c| view.active_cell.contains(c)),
        ];
        if active_owners[0].is_none() && active_owners[1].is_none() {
            return false;
        }
        // Must genuinely be the `BodySemantic::DropGlue { ty: res_ty, .. }` item.
        if !matches!(
            self.cx
                .table
                .get(self.func_name)
                .and_then(|item| item.jir.semantic()),
            Some(BodySemantic::DropGlue { ty, .. }) if ty == res_ty
        ) {
            return false;
        }
        let types = self.types();
        if self.func.sig.arguments.len() != 1 || !types.is_zst(self.func.sig.result) {
            return false;
        }
        let arg0_ty = self.func.sig.arguments[0];
        let arg0_ok = matches!(
            types.get(arg0_ty).map(|d| &d.kind),
            Some(TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. })
                if *pointee == res_ty
        );
        if !arg0_ok {
            return false;
        }
        let Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) = types.get(res_ty).map(|d| &d.kind)
        else {
            return false;
        };
        if variants.len() != 2 {
            return false;
        }
        let variant_guard_ty = |v_idx: usize| -> Option<TypeId> {
            let mut non_zst = variants[VariantIdx(v_idx as u32)]
                .fields
                .iter()
                .filter(|f| !types.is_zst(f.ty));
            let first = non_zst.next()?;
            if non_zst.next().is_some() {
                return None;
            }
            Some(first.ty)
        };
        let (Some(v0_ty), Some(v1_ty)) = (variant_guard_ty(0), variant_guard_ty(1)) else {
            return false;
        };
        let v_tys = [v0_ty, v1_ty];
        let Some(&entry_arg0) = self.func.params().first() else {
            return false;
        };
        let is_valid_variant_drop_callee = |variant: u32, sym: &str| -> bool {
            let vi = variant as usize;
            if vi >= 2 {
                return false;
            }
            if let Some(c) = active_owners[vi] {
                view.discovery
                    .supported_cell_items
                    .get(sym)
                    .is_some_and(|info| info.cell_ty == c && info.op == CellOpKind::GuardDropGlue)
            } else {
                matches!(
                    self.cx
                        .table
                        .get(sym)
                        .and_then(|item| item.jir.semantic()),
                    Some(BodySemantic::DropGlue { ty, .. }) if ty == v_tys[vi]
                )
            }
        };

        let mut arg_aliases: BTreeSet<ValueId> = BTreeSet::from([entry_arg0]);
        let mut deref_aliases: BTreeSet<ValueId> = BTreeSet::new();
        let mut field_ptr_variant: HashMap<ValueId, u32> = HashMap::new();
        let mut pure_scalar_vals: BTreeSet<ValueId> = BTreeSet::new();

        // Collect aliases first in a bounded pass so out-of-order block indices still verify.
        for _ in 0..4 {
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    let Some(res) = op.result else {
                        continue;
                    };
                    match &op.kind {
                        OpKind::Copy(s)
                        | OpKind::Move(s)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: s,
                            ..
                        } => {
                            if arg_aliases.contains(s) {
                                arg_aliases.insert(res);
                            }
                            if deref_aliases.contains(s) {
                                deref_aliases.insert(res);
                            }
                            if let Some(&v) = field_ptr_variant.get(s) {
                                field_ptr_variant.insert(res, v);
                            }
                            if pure_scalar_vals.contains(s) {
                                pure_scalar_vals.insert(res);
                            }
                        }
                        OpKind::Deref(s) if arg_aliases.contains(s) => {
                            deref_aliases.insert(res);
                        }
                        OpKind::Discriminant(s) if deref_aliases.contains(s) => {
                            pure_scalar_vals.insert(res);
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
                            if arg_aliases.contains(s) {
                                if let [Proj::Deref, Proj::Downcast { variant }, Proj::Field { field: 0, .. }] =
                                    path.as_slice()
                                {
                                    field_ptr_variant.insert(res, *variant);
                                }
                            } else if deref_aliases.contains(s) {
                                if let [Proj::Downcast { variant }, Proj::Field { field: 0, .. }] =
                                    path.as_slice()
                                {
                                    field_ptr_variant.insert(res, *variant);
                                }
                            }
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
                        | OpKind::VtableEq { .. } => {}
                    }
                }
            }
        }

        // Verify every op and terminator strictly belongs to the pure drop-glue skeleton.
        for block in &self.func.blocks {
            if !block.params.is_empty() && block != &self.func.blocks[RBlockId::new(0)] {
                return false;
            }
            for op in block.all_ops() {
                let ok = match &op.kind {
                    OpKind::Const(ConstTree::Unit | ConstTree::Scalar { .. }) => true,
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } => {
                        arg_aliases.contains(s)
                            || deref_aliases.contains(s)
                            || field_ptr_variant.contains_key(s)
                            || pure_scalar_vals.contains(s)
                    }
                    OpKind::Deref(s) => arg_aliases.contains(s),
                    OpKind::Discriminant(s) => deref_aliases.contains(s),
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
                        (arg_aliases.contains(s)
                            && matches!(
                                path.as_slice(),
                                [
                                    Proj::Deref,
                                    Proj::Downcast { variant: 0 | 1 },
                                    Proj::Field { field: 0, .. }
                                ]
                            ))
                            || (deref_aliases.contains(s)
                                && matches!(
                                    path.as_slice(),
                                    [
                                        Proj::Downcast { variant: 0 | 1 },
                                        Proj::Field { field: 0, .. }
                                    ]
                                ))
                    }
                    OpKind::Drop { root, path, glue } => match glue {
                        DropGlue::None => true,
                        DropGlue::Direct(d) => {
                            let Some(sym) = self.interns.str(d.link_name) else {
                                return false;
                            };
                            let variant_opt = match (root, path.as_slice()) {
                                (
                                    Root::Value(s),
                                    [Proj::Deref, Proj::Downcast { variant }, Proj::Field { field: 0, .. }],
                                ) if arg_aliases.contains(s) => Some(*variant),
                                (
                                    Root::Value(s),
                                    [Proj::Downcast { variant }, Proj::Field { field: 0, .. }],
                                ) if deref_aliases.contains(s) => Some(*variant),
                                _ => None,
                            };
                            variant_opt.is_some_and(|v| is_valid_variant_drop_callee(v, sym))
                        }
                        DropGlue::Dynamic => false,
                    },
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } if args.len() == 1 => {
                        let Some(sym) = self.interns.str(*link_name) else {
                            return false;
                        };
                        field_ptr_variant
                            .get(&args[0])
                            .is_some_and(|&v| is_valid_variant_drop_callee(v, sym))
                    }
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => false,
                };
                if !ok {
                    return false;
                }
            }
            let term_ok = match &block.term {
                RTerm::Goto(t) => t.args.is_empty(),
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    pure_scalar_vals.contains(scrut)
                        && cases.iter().all(|c| c.target.args.is_empty())
                        && default.args.is_empty()
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    normal.args.is_empty() && unwind.args.is_empty()
                }
                RTerm::Return(None) | RTerm::Unreachable => true,
                RTerm::Return(Some(v)) => self.func.ty(*v).is_some_and(|t| types.is_zst(t)),
                RTerm::Throw(_) => false,
            };
            if !term_ok {
                return false;
            }
        }
        true
    }

    fn audit_term(&mut self, term: &RTerm) {
        match term {
            RTerm::Return(Some(v)) => {
                self.disq_non_shared_ref_guard(self.val_guard(*v));
            }
            RTerm::Throw(Some(v)) | RTerm::Switch { scrut: v, .. } => {
                self.disq_any_guard(self.val_guard(*v));
            }
            RTerm::Goto(_)
            | RTerm::Return(None)
            | RTerm::Throw(None)
            | RTerm::Unreachable
            | RTerm::Invoke { .. } => {}
        }
    }

    fn format_op_trace_tag(&self, op: &Op) -> String {
        match &op.kind {
            OpKind::Const(_) => "op:Const".to_owned(),
            OpKind::Field { .. } => "op:Field".to_owned(),
            OpKind::Aggregate { ty, fields, .. } => {
                let f_cls: Vec<_> = fields.iter().map(|&f| self.val_guard(f)).collect();
                format!("op:Aggregate(ty={ty:?} f_cls={f_cls:?})")
            }
            OpKind::BorrowView { path, .. } => format!("op:BorrowView(len={})", path.len()),
            OpKind::RawView { path, .. } => format!("op:RawView(len={})", path.len()),
            OpKind::Cast { kind, .. } => format!("op:Cast({kind:?})"),
            OpKind::Call { callee, .. } => match callee {
                RCallee::Direct { link_name, .. } => {
                    format!(
                        "op:Call(Direct:{})",
                        self.interns.str(*link_name).unwrap_or("?")
                    )
                }
                RCallee::Virtual { slot, .. } => format!("op:Call(Virtual:{slot})"),
                RCallee::Foreign { .. }
                | RCallee::Indirect { .. }
                | RCallee::Runtime { .. }
                | RCallee::Nop => format!("op:Call({callee:?})"),
            },
            OpKind::Intrinsic { name, .. } => {
                format!("op:Intrinsic({})", self.interns.str(*name).unwrap_or("?"))
            }
            OpKind::Drop { path, .. } => format!("op:Drop(len={})", path.len()),
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Host { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => {
                format!("op:{:?}", std::mem::discriminant(&op.kind))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AllocOrigin {
    Unknown,
    /// Object live strictly before function entry (derived purely from an immutable entry
    /// parameter without crossing `&mut` or interior mutability).
    PreExisting,
    /// Non-ZST heap allocation (`Rc`/`Arc`/`Box`) freshly allocated inside this function at
    /// `(block, op_idx)`.
    Fresh {
        block: u32,
        op_idx: u32,
    },
    /// Non-ZST stack `CellId` allocated inside this function (projected with no `Proj::Deref`,
    /// never mutably address-taken).
    LocalCell(CellId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CellOriginInfo {
    alloc: AllocOrigin,
    /// Optional `(base_loc, field_idx)` when this `&Cell` was projected directly from field
    /// `field_idx` of a non-union struct at `base_loc`.
    struct_field: Option<(GuardLoc, u32)>,
}

impl CellOriginInfo {
    const UNKNOWN: Self = Self {
        alloc: AllocOrigin::Unknown,
        struct_field: None,
    };

    fn is_disjoint_from(self, other: Self) -> bool {
        match (self.alloc, other.alloc) {
            (AllocOrigin::PreExisting, AllocOrigin::Fresh { .. } | AllocOrigin::LocalCell(_))
            | (AllocOrigin::Fresh { .. } | AllocOrigin::LocalCell(_), AllocOrigin::PreExisting)
            | (AllocOrigin::Fresh { .. }, AllocOrigin::LocalCell(_))
            | (AllocOrigin::LocalCell(_), AllocOrigin::Fresh { .. }) => return true,
            (
                AllocOrigin::Fresh {
                    block: ba,
                    op_idx: oa,
                },
                AllocOrigin::Fresh {
                    block: bb,
                    op_idx: ob,
                },
            ) if (ba, oa) != (bb, ob) => return true,
            _ => {}
        }
        matches!(
            (self.struct_field, other.struct_field),
            (Some((ba, fa)), Some((bb, fb))) if ba == bb && fa != fb
        )
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum ValOrigin {
    #[default]
    Bottom,
    /// Immutable entry parameter holding `Rc`/`Arc`/`Box` or `&Rc`/`&Arc`/`&Box`.
    PreExistingSmartPtr,
    /// Pointer/reference to a live pre-existing object (or inline non-union struct field thereof).
    PreExistingObject,
    /// Fresh non-ZST `Rc`/`Arc`/`Box` heap handle allocated at `(block, op_idx)`.
    FreshHeapHandle {
        block: u32,
        op_idx: u32,
    },
    /// Immutable `&handle` referencing a `FreshHeapHandle` allocated at `(block, op_idx)`.
    RefToFreshHeapHandle {
        block: u32,
        op_idx: u32,
    },
    /// Pointer/reference to a fresh non-ZST heap object allocated at `(block, op_idx)`.
    FreshObject {
        block: u32,
        op_idx: u32,
    },
    /// Pointer/reference directly to a non-ZST stack cell (or inline non-union field thereof).
    LocalStackCell(CellId),
    Unknown,
}

impl ValOrigin {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bottom, x) | (x, Self::Bottom) => x,
            (a, b) if a == b => a,
            _ => Self::Unknown,
        }
    }

    fn as_alloc_origin(self) -> AllocOrigin {
        match self {
            Self::PreExistingObject => AllocOrigin::PreExisting,
            Self::FreshObject { block, op_idx } => AllocOrigin::Fresh { block, op_idx },
            Self::LocalStackCell(c) => AllocOrigin::LocalCell(c),
            Self::Bottom
            | Self::PreExistingSmartPtr
            | Self::FreshHeapHandle { .. }
            | Self::RefToFreshHeapHandle { .. }
            | Self::Unknown => AllocOrigin::Unknown,
        }
    }
}

/// Verifies that every step in `field_path` is a `Proj::Field` or `Proj::Downcast` over non-union
/// structs/enums/tuples (never crossing a `Proj::Deref` or `Union`).
fn field_only_path_has_no_deref_or_union(
    types: &TypeTable,
    mut cur_ty: TypeId,
    field_path: &[Proj],
) -> bool {
    for proj in field_path {
        let peeled = peel_pattern_ty(types, cur_ty);
        match proj {
            Proj::Field { ty, .. } => {
                let is_union = matches!(
                    types.get(peeled).map(|d| &d.kind),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Union { .. },
                        ..
                    })
                );
                if is_union {
                    return false;
                }
                cur_ty = *ty;
            }
            Proj::Downcast { .. } => {
                cur_ty = peeled;
            }
            Proj::Deref | Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                return false;
            }
        }
    }
    true
}

/// Computes provable allocation/field origins for direct `supported_cell_items` borrow/replace
/// ops inside `func` so `GuardOverlapChecker` can prove disjointness between e.g. a pre-existing
/// entry parameter (`old.parent.borrow()`) and a fresh allocation (`new.parent.replace(...)`).
#[expect(
    clippy::too_many_lines,
    reason = "intra-function monotone origin fixpoint covering smart pointers, local cells, and struct fields"
)]
fn compute_borrow_cell_origins(
    func: &Func,
    interns: &Interns,
    cx: &RcCellAuditCx<'_>,
) -> BTreeMap<(u32, u32), CellOriginInfo> {
    let types = &interns.types;
    let cfg_live = cfg_reachable_blocks(func);
    let mut_addr_taken = collect_non_drop_mut_addr_taken(func, &cfg_live, interns, cx.table);

    let mut vals: HashMap<ValueId, ValOrigin> = HashMap::new();
    let mut cells: HashMap<CellId, ValOrigin> = HashMap::new();
    let mut struct_fields: HashMap<ValueId, (GuardLoc, u32)> = HashMap::new();

    for &p in func.params() {
        let origin = func.ty(p).map_or(ValOrigin::Unknown, |pty| {
            if is_non_zst_smart_ptr_ty(types, pty) || is_ref_to_immut_smart_ptr_ty(types, pty) {
                ValOrigin::PreExistingSmartPtr
            } else if matches!(
                types.get(types.peeled(pty)).map(|d| &d.kind),
                Some(TypeKind::Reference { mutable: false, .. })
            ) {
                ValOrigin::PreExistingObject
            } else {
                ValOrigin::Unknown
            }
        });
        vals.insert(p, origin);
    }

    let join_val = |map: &mut HashMap<ValueId, ValOrigin>, v: ValueId, o: ValOrigin| -> bool {
        let cur = map.get(&v).copied().unwrap_or(ValOrigin::Bottom);
        let next = cur.join(o);
        if next != cur {
            map.insert(v, next);
            true
        } else {
            false
        }
    };

    for _ in 0..8 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter().enumerate() {
            if !cfg_live[bi] {
                continue;
            }
            for (oi, op) in block.all_ops().enumerate() {
                match &op.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } => {
                        if let Some(res) = op.result {
                            let o = vals.get(s).copied().unwrap_or(ValOrigin::Bottom);
                            changed |= join_val(&mut vals, res, o);
                            if let Some(&sf) = struct_fields.get(s) {
                                struct_fields.entry(res).or_insert(sf);
                            }
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        let cell_ty = func.cells.get(*cell).map(|cd| cd.ty);
                        let immut_slot_ok = !mut_addr_taken.contains(cell)
                            && cell_ty.is_some_and(|ct| {
                                is_non_zst_smart_ptr_ty(types, ct)
                                    || is_ref_to_immut_smart_ptr_ty(types, ct)
                                    || matches!(
                                        types.get(types.peeled(ct)).map(|d| &d.kind),
                                        Some(TypeKind::Reference { mutable: false, .. })
                                    )
                            });
                        let o = if immut_slot_ok {
                            vals.get(v).copied().unwrap_or(ValOrigin::Unknown)
                        } else {
                            ValOrigin::Unknown
                        };
                        let cur = cells.get(cell).copied().unwrap_or(ValOrigin::Bottom);
                        let next = cur.join(o);
                        if next != cur {
                            cells.insert(*cell, next);
                            changed = true;
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        if let Some(res) = op.result {
                            let o = if !mut_addr_taken.contains(cell) {
                                cells.get(cell).copied().unwrap_or(ValOrigin::Unknown)
                            } else {
                                ValOrigin::Unknown
                            };
                            changed |= join_val(&mut vals, res, o);
                        }
                    }
                    OpKind::Aggregate { .. } => {
                        if let Some(res) = op.result {
                            changed |= join_val(&mut vals, res, ValOrigin::Unknown);
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if let Some(res) = op.result {
                            let res_ty = func.ty(res);
                            let o = if res_ty.is_some_and(|rt| {
                                call_is_fresh_heap_ctor(
                                    callee,
                                    semantic,
                                    rt,
                                    interns,
                                    cx.table,
                                    &cx.effects.fresh_heap_return_fns,
                                )
                            }) {
                                ValOrigin::FreshHeapHandle {
                                    block: bi as u32,
                                    op_idx: oi as u32,
                                }
                            } else if args.len() == 1
                                && call_is_rc_deref(
                                    callee,
                                    semantic,
                                    interns,
                                    cx.table,
                                    &cx.effects.rc_deref_fns,
                                )
                            {
                                match vals.get(&args[0]).copied() {
                                    Some(ValOrigin::RefToFreshHeapHandle { block, op_idx }) => {
                                        ValOrigin::FreshObject { block, op_idx }
                                    }
                                    Some(ValOrigin::PreExistingSmartPtr)
                                        if func.ty(args[0]).is_some_and(|t| {
                                            is_ref_to_immut_smart_ptr_ty(types, t)
                                        }) =>
                                    {
                                        ValOrigin::PreExistingObject
                                    }
                                    _ => ValOrigin::Unknown,
                                }
                            } else {
                                ValOrigin::Unknown
                            };
                            changed |= join_val(&mut vals, res, o);
                        }
                    }
                    OpKind::BorrowView {
                        root,
                        path,
                        mutable,
                    } => {
                        if let Some(res) = op.result {
                            let rty = root_ty_of(func, root);
                            let mut o = ValOrigin::Unknown;
                            if path.is_empty() {
                                match root {
                                    Root::Cell(c) => {
                                        let c_origin =
                                            cells.get(c).copied().unwrap_or(ValOrigin::Unknown);
                                        if !*mutable
                                            && !mut_addr_taken.contains(c)
                                            && rty
                                                .is_some_and(|t| is_non_zst_smart_ptr_ty(types, t))
                                        {
                                            o = match c_origin {
                                                ValOrigin::FreshHeapHandle { block, op_idx } => {
                                                    ValOrigin::RefToFreshHeapHandle {
                                                        block,
                                                        op_idx,
                                                    }
                                                }
                                                ValOrigin::PreExistingSmartPtr => {
                                                    ValOrigin::PreExistingSmartPtr
                                                }
                                                ValOrigin::Bottom
                                                | ValOrigin::PreExistingObject
                                                | ValOrigin::RefToFreshHeapHandle { .. }
                                                | ValOrigin::FreshObject { .. }
                                                | ValOrigin::LocalStackCell(_)
                                                | ValOrigin::Unknown => ValOrigin::Unknown,
                                            };
                                        } else if !mut_addr_taken.contains(c)
                                            && rty.is_some_and(|t| {
                                                !types.is_zst(t)
                                                    && !matches!(
                                                        types.get(types.peeled(t)).map(|d| &d.kind),
                                                        Some(
                                                            TypeKind::Reference { .. }
                                                                | TypeKind::RawPointer { .. }
                                                        )
                                                    )
                                                    && !is_non_zst_smart_ptr_ty(types, t)
                                            })
                                        {
                                            o = ValOrigin::LocalStackCell(*c);
                                        }
                                    }
                                    Root::Value(v) => {
                                        let v_origin =
                                            vals.get(v).copied().unwrap_or(ValOrigin::Unknown);
                                        if !*mutable
                                            && rty
                                                .is_some_and(|t| is_non_zst_smart_ptr_ty(types, t))
                                        {
                                            o = match v_origin {
                                                ValOrigin::FreshHeapHandle { block, op_idx } => {
                                                    ValOrigin::RefToFreshHeapHandle {
                                                        block,
                                                        op_idx,
                                                    }
                                                }
                                                ValOrigin::PreExistingSmartPtr => {
                                                    ValOrigin::PreExistingSmartPtr
                                                }
                                                ValOrigin::Bottom
                                                | ValOrigin::PreExistingObject
                                                | ValOrigin::RefToFreshHeapHandle { .. }
                                                | ValOrigin::FreshObject { .. }
                                                | ValOrigin::LocalStackCell(_)
                                                | ValOrigin::Unknown => ValOrigin::Unknown,
                                            };
                                        }
                                    }
                                }
                            } else if let Some(rt) = rty {
                                if !path.iter().any(|p| matches!(p, Proj::Deref))
                                    && field_only_path_has_no_deref_or_union(types, rt, path)
                                {
                                    match root {
                                        Root::Cell(c) if !types.is_zst(rt) => {
                                            if !mut_addr_taken.contains(c) {
                                                o = ValOrigin::LocalStackCell(*c);
                                            }
                                            if let [Proj::Field { field, .. }] = path.as_slice() {
                                                struct_fields
                                                    .entry(res)
                                                    .or_insert((GuardLoc::Cell(*c), *field));
                                            }
                                        }
                                        Root::Value(v) => {
                                            if let [Proj::Field { field, .. }] = path.as_slice() {
                                                struct_fields
                                                    .entry(res)
                                                    .or_insert((GuardLoc::Value(*v), *field));
                                            }
                                        }
                                        Root::Cell(_) => {}
                                    }
                                } else if matches!(path.first(), Some(Proj::Deref)) {
                                    let tail = &path[1..];
                                    let deref_ty = step_proj_ty(types, rt, &Proj::Deref);
                                    if let Some(dt) = deref_ty {
                                        if field_only_path_has_no_deref_or_union(types, dt, tail) {
                                            let base_origin = match root {
                                                Root::Value(v) => vals
                                                    .get(v)
                                                    .copied()
                                                    .unwrap_or(ValOrigin::Unknown),
                                                Root::Cell(c) if !mut_addr_taken.contains(c) => {
                                                    cells
                                                        .get(c)
                                                        .copied()
                                                        .unwrap_or(ValOrigin::Unknown)
                                                }
                                                Root::Cell(_) => ValOrigin::Unknown,
                                            };
                                            let is_immut_ref_or_box = matches!(
                                                types.get(types.peeled(rt)).map(|d| &d.kind),
                                                Some(TypeKind::Reference { mutable: false, .. })
                                            ) || types
                                                .get(rt)
                                                .is_some_and(|d| {
                                                    d.candidate() == RepresentationCandidate::Box
                                                });
                                            o = match base_origin {
                                                ValOrigin::FreshObject { block, op_idx }
                                                | ValOrigin::FreshHeapHandle { block, op_idx } => {
                                                    ValOrigin::FreshObject { block, op_idx }
                                                }
                                                ValOrigin::PreExistingObject
                                                | ValOrigin::PreExistingSmartPtr
                                                    if is_immut_ref_or_box =>
                                                {
                                                    ValOrigin::PreExistingObject
                                                }
                                                ValOrigin::LocalStackCell(c) => {
                                                    ValOrigin::LocalStackCell(c)
                                                }
                                                ValOrigin::Bottom
                                                | ValOrigin::PreExistingSmartPtr
                                                | ValOrigin::PreExistingObject
                                                | ValOrigin::RefToFreshHeapHandle { .. }
                                                | ValOrigin::Unknown => ValOrigin::Unknown,
                                            };
                                            if let (Root::Value(v), [Proj::Field { field, .. }]) =
                                                (root, tail)
                                            {
                                                struct_fields
                                                    .entry(res)
                                                    .or_insert((GuardLoc::Value(*v), *field));
                                            }
                                        }
                                    }
                                }
                            }
                            changed |= join_val(&mut vals, res, o);
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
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
                    | OpKind::VtableEq { .. } => {
                        if let Some(res) = op.result {
                            changed |= join_val(&mut vals, res, ValOrigin::Unknown);
                        }
                    }
                }
            }
            block.term.for_each_target(|t| {
                for (&param, &arg) in func.blocks[t.block].params.iter().zip(&t.args) {
                    let o = vals.get(&arg).copied().unwrap_or(ValOrigin::Bottom);
                    changed |= join_val(&mut vals, param, o);
                }
            });
        }
        if !changed {
            break;
        }
    }

    let mut borrow_origins: BTreeMap<(u32, u32), CellOriginInfo> = BTreeMap::new();
    let view = cx.view;
    for (bi, block) in func.blocks.iter().enumerate() {
        if !cfg_live[bi] {
            continue;
        }
        for (oi, op) in block.all_ops().enumerate() {
            let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            let Some(info) = interns
                .str(*link_name)
                .and_then(|s| view.discovery.supported_cell_items.get(s))
                .filter(|info| view.active_cell.contains(&info.cell_ty))
            else {
                continue;
            };
            if !matches!(
                info.op,
                CellOpKind::Borrow
                    | CellOpKind::TryBorrow
                    | CellOpKind::BorrowMut
                    | CellOpKind::TryBorrowMut
                    | CellOpKind::Replace
            ) {
                continue;
            }
            let Some(&cell_arg) = args.first() else {
                continue;
            };
            let alloc = vals
                .get(&cell_arg)
                .copied()
                .map_or(AllocOrigin::Unknown, ValOrigin::as_alloc_origin);
            let struct_field = struct_fields.get(&cell_arg).copied();
            if alloc != AllocOrigin::Unknown || struct_field.is_some() {
                borrow_origins.insert(
                    (bi as u32, oi as u32),
                    CellOriginInfo {
                        alloc,
                        struct_field,
                    },
                );
            }
        }
    }
    borrow_origins
}

/// Forward CFG worklist verifier checking borrow overlap, re-entrancy, and unwind poisoning
/// against interprocedural [`CallEffects`] summaries.
struct GuardOverlapChecker<'a, 'b> {
    cx: &'b RcCellAuditCx<'a>,
    func_name: &'b str,
    func: &'b Func,
    interns: &'a Interns,
    disq_cell: &'b mut BTreeSet<TypeId>,
    discr_of_guard_result: HashMap<ValueId, (ValueId, TypeId)>,
    discr_of_guard_option: HashMap<ValueId, (GuardLoc, TypeId, u32)>,
    const_one_vals: BTreeSet<ValueId>,
    addr_taken_cells: BTreeSet<CellId>,
    borrow_origins: BTreeMap<(u32, u32), CellOriginInfo>,
    val_provs: Option<HashMap<ValueId, CollectionProv>>,
    entry_states: IndexVec<RBlockId, Option<GuardFlowState>>,
    worklist: Worklist<RBlockId>,
    /// Pairs of distinct guard tokens `(min, max)` observed simultaneously live at some borrow
    /// acquisition site. Used to guarantee that a multi-token `RootTokenState::Set` is only
    /// released on `Drop`/`Switch(None)` when all tokens in the set are mutually exclusive.
    co_live: BTreeSet<(GuardToken, GuardToken)>,
}

impl<'a, 'b> GuardOverlapChecker<'a, 'b> {
    fn new(
        cx: &'b RcCellAuditCx<'a>,
        func_name: &'b str,
        func: &'b Func,
        interns: &'a Interns,
        disq_cell: &'b mut BTreeSet<TypeId>,
    ) -> Self {
        let n_blocks = func.blocks.len();
        let discr_of_guard_result =
            collect_guard_result_discriminants(func, &interns.types, cx.view);
        let discr_of_guard_option =
            collect_guard_option_discriminants(func, &interns.types, cx.view);
        let mut const_one_vals = BTreeSet::new();
        let mut addr_taken_cells = BTreeSet::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Const(ConstTree::Scalar { bits: 1, .. }) => {
                        if let Some(res) = op.result {
                            const_one_vals.insert(res);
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
                        addr_taken_cells.insert(*c);
                    }
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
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
                    | OpKind::VtableEq { .. } => {}
                }
            }
        }
        let mut entry_states = IndexVec::from_elem(None, n_blocks);
        let mut worklist = Worklist::new(n_blocks);
        if n_blocks > 0 {
            let entry = RBlockId(0);
            entry_states[entry] = Some(GuardFlowState::default());
            worklist.push(entry);
        }
        let borrow_origins = compute_borrow_cell_origins(func, interns, cx);
        Self {
            cx,
            func_name,
            func,
            interns,
            disq_cell,
            discr_of_guard_result,
            discr_of_guard_option,
            const_one_vals,
            addr_taken_cells,
            borrow_origins,
            val_provs: None,
            entry_states,
            worklist,
            co_live: BTreeSet::new(),
        }
    }

    fn borrow_sites_disjoint(&self, a: (u32, u32), b: (u32, u32)) -> bool {
        if a == b {
            return false;
        }
        let oa = self
            .borrow_origins
            .get(&a)
            .copied()
            .unwrap_or(CellOriginInfo::UNKNOWN);
        let ob = self
            .borrow_origins
            .get(&b)
            .copied()
            .unwrap_or(CellOriginInfo::UNKNOWN);
        oa.is_disjoint_from(ob)
    }

    fn tokens_mutually_exclusive(&self, toks: &[GuardToken]) -> bool {
        for i in 0..toks.len() {
            for j in (i + 1)..toks.len() {
                let pair = if toks[i] < toks[j] {
                    (toks[i], toks[j])
                } else {
                    (toks[j], toks[i])
                };
                if self.co_live.contains(&pair) {
                    return false;
                }
            }
        }
        true
    }

    fn run(mut self) {
        // Phase 1: converge the monotone forward dataflow fixpoint without emitting transient
        // disqualifications (e.g. a drop-flag-guarded `Drop(guard)` block visited along the
        // `flag == false` predecessor before the `flag == true` predecessor joins `roots`).
        while let Some(bb) = self.worklist.pop_front() {
            self.propagate_block(bb);
        }
        // Phase 2: verify conflicts, guard-lifecycle invariants, and exit liveness on every
        // reachable block using its converged entry state.
        for bi in 0..self.func.blocks.len() {
            self.verify_block(RBlockId(bi as u32));
        }
    }

    fn check_call_conflict(
        &mut self,
        state: &GuardFlowState,
        callee_shared: Option<&BTreeSet<TypeId>>,
        callee_excl: Option<&BTreeSet<TypeId>>,
        callee_opaque: bool,
        callee_may_throw: bool,
    ) {
        if state.active.is_empty() {
            return;
        }
        if callee_may_throw {
            self.check_poison_on_possible_panic(state);
        }
        for tok in &state.active {
            if self.disq_cell.contains(&tok.cell_ty) {
                continue;
            }
            let conflict = if tok.is_mut {
                callee_opaque
                    || callee_shared.is_some_and(|s| s.contains(&tok.cell_ty))
                    || callee_excl.is_some_and(|s| s.contains(&tok.cell_ty))
            } else {
                callee_opaque || callee_excl.is_some_and(|s| s.contains(&tok.cell_ty))
            };
            if conflict {
                self.disq_cell.insert(tok.cell_ty);
            }
        }
    }

    fn check_direct_callee_conflict(
        &mut self,
        bi: usize,
        oi: usize,
        s: &str,
        state: &GuardFlowState,
    ) {
        let view = self.cx.view;
        if let Some(info) = view.discovery.supported_rc_items.get(s) {
            if view.active_rc.contains(&info.rc_ty) {
                let calls_user_code = view.active_rc_counted.contains(&info.rc_ty)
                    && (info.op == RcOpKind::MakeMut
                        || (matches!(info.op, RcOpKind::Drop | RcOpKind::DropGlue)
                            && !self.cx.rc_counted_drop_is_noop.contains(&info.rc_ty)));
                if !calls_user_code {
                    return;
                }
            }
        }
        if let Some(info) = view.discovery.supported_cell_items.get(s) {
            if view.active_cell.contains(&info.cell_ty) {
                match info.op {
                    CellOpKind::Borrow | CellOpKind::TryBorrow => {
                        let this_site = (bi as u32, oi as u32);
                        let this_tok = GuardToken {
                            block: this_site.0,
                            op_idx: this_site.1,
                            cell_ty: info.cell_ty,
                            is_mut: false,
                        };
                        if state.active.contains(&this_tok)
                            || state.active.iter().any(|t| {
                                t.cell_ty == info.cell_ty
                                    && t.is_mut
                                    && !self.borrow_sites_disjoint((t.block, t.op_idx), this_site)
                            })
                        {
                            self.disq_cell.insert(info.cell_ty);
                        }
                    }
                    CellOpKind::BorrowMut | CellOpKind::TryBorrowMut | CellOpKind::Replace => {
                        let this_site = (bi as u32, oi as u32);
                        if state.active.iter().any(|t| {
                            t.cell_ty == info.cell_ty
                                && !self.borrow_sites_disjoint((t.block, t.op_idx), this_site)
                        }) {
                            self.disq_cell.insert(info.cell_ty);
                        }
                    }
                    CellOpKind::New
                    | CellOpKind::IntoInner
                    | CellOpKind::GetMut
                    | CellOpKind::IsPoisoned
                    | CellOpKind::ClearPoison
                    | CellOpKind::RefDeref
                    | CellOpKind::RefMutDeref
                    | CellOpKind::RefMutDerefMut
                    | CellOpKind::GuardDropGlue
                    | CellOpKind::GuardResultDropGlue => {}
                    CellOpKind::DropGlue => {
                        let c_shared = self.cx.effects.shared.get(s);
                        let c_excl = self.cx.effects.exclusive.get(s);
                        let c_opaque = self.cx.effects.opaque.contains(s);
                        let c_may_throw = self.cx.effects.may_throw.contains(s);
                        self.check_call_conflict(state, c_shared, c_excl, c_opaque, c_may_throw);
                    }
                }
                return;
            }
        }
        if let Some(target) = self.cx.reachable.get(s) {
            self.check_call_conflict(
                state,
                self.cx.effects.shared.get(target),
                self.cx.effects.exclusive.get(target),
                self.cx.effects.opaque.contains(target),
                self.cx.effects.may_throw.contains(target),
            );
        } else if self.cx.effects.non_opaque_diverging.contains(s) {
            self.check_poison_on_possible_panic(state);
        } else if !self.cx.table.get(s).is_some_and(|callee_item| {
            crate::analysis::heap::is_dead_native_hook_item(self.cx.heap, callee_item)
        }) {
            self.check_call_conflict(state, None, None, true, false);
        }
    }

    fn check_poison_on_possible_panic(&mut self, state: &GuardFlowState) {
        for tok in &state.active {
            if tok.is_mut
                && self
                    .cx
                    .view
                    .discovery
                    .cell_candidates
                    .get(&tok.cell_ty)
                    .is_some_and(|c| c.can_poison)
            {
                self.disq_cell.insert(tok.cell_ty);
            }
        }
    }

    fn check_direct_drop_glue_conflict(&mut self, s: &str, state: &GuardFlowState) {
        let view = self.cx.view;
        if let Some(info) = view.discovery.supported_cell_items.get(s) {
            if view.active_cell.contains(&info.cell_ty)
                && matches!(
                    info.op,
                    CellOpKind::GuardDropGlue | CellOpKind::GuardResultDropGlue
                )
            {
                return;
            }
        }
        if let Some(info) = view.discovery.supported_rc_items.get(s) {
            if view.active_rc.contains(&info.rc_ty)
                && (!view.active_rc_counted.contains(&info.rc_ty)
                    || self.cx.rc_counted_drop_is_noop.contains(&info.rc_ty))
            {
                return;
            }
        }
        if self
            .cx
            .table
            .get(s)
            .is_some_and(|item| self.cx.heap.skips_hook(Some(item)))
        {
            return;
        }
        if let Some(target) = self.cx.reachable.get(s) {
            self.check_call_conflict(
                state,
                self.cx.effects.shared.get(target),
                self.cx.effects.exclusive.get(target),
                self.cx.effects.opaque.contains(target),
                self.cx.effects.may_throw.contains(target),
            );
        } else {
            self.check_call_conflict(state, None, None, true, false);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive OpKind/RCallee borrow-conflict verifier"
    )]
    fn check_op_conflicts(&mut self, bi: usize, oi: usize, op: &Op, state: &GuardFlowState) {
        match &op.kind {
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                if let CallSemantic::Host(payload) = semantic {
                    if let Some((callee_name, drop_glue)) = resolve_box_borrow_targets(
                        self.func,
                        self.interns,
                        payload,
                        args,
                        self.cx.item_id_to_name,
                        self.cx.drop_glue,
                        self.cx.drop_free_cx(),
                    ) {
                        self.check_poison_on_possible_panic(state);
                        self.check_direct_callee_conflict(bi, oi, callee_name, state);
                        if let Some(dg) = drop_glue {
                            self.check_direct_drop_glue_conflict(dg, state);
                        }
                        return;
                    }
                    match classify_host_payload_with_collections(
                        self.func_name,
                        self.func,
                        self.interns,
                        &self.cx.effects.collections,
                        payload,
                        args,
                        op.result,
                        &mut self.val_provs,
                    ) {
                        HostCallEffect::PureNonReentrant => {}
                        HostCallEffect::NonReentrantMayThrow => {
                            self.check_poison_on_possible_panic(state);
                        }
                        HostCallEffect::Opaque => {
                            self.check_call_conflict(state, None, None, true, false);
                        }
                    }
                    return;
                }
                if let CallSemantic::Standard(std_op) = semantic {
                    if let Some(eff) = classify_intercepted_std_call_effect(
                        self.func,
                        self.interns,
                        self.cx.drop_free_cx(),
                        self.cx.drop_glue,
                        op.result,
                        *std_op,
                        args,
                        self.cx.has_custom_panic_hook,
                    ) {
                        match eff {
                            InterceptedStdCallEffect::PureNonReentrant => {}
                            InterceptedStdCallEffect::NonReentrantMayThrow => {
                                self.check_poison_on_possible_panic(state);
                            }
                            InterceptedStdCallEffect::Opaque => {
                                self.check_call_conflict(state, None, None, true, false);
                            }
                            InterceptedStdCallEffect::ElemDrop {
                                drop_glue,
                                may_throw,
                            } => {
                                if may_throw {
                                    self.check_poison_on_possible_panic(state);
                                }
                                self.check_direct_drop_glue_conflict(drop_glue, state);
                            }
                            InterceptedStdCallEffect::DynElemDrop { dyn_ty } => {
                                if let Some(targets) = self.cx.vtable_idx.resolve_drop_targets(
                                    self.cx.table,
                                    &self.interns.types,
                                    dyn_ty,
                                ) {
                                    for s in targets {
                                        self.check_direct_drop_glue_conflict(s, state);
                                    }
                                } else {
                                    self.check_call_conflict(state, None, None, true, false);
                                }
                            }
                        }
                        return;
                    }
                }
                match callee {
                    RCallee::Direct { link_name, .. } => {
                        let Some(s) = self.interns.str(*link_name) else {
                            self.check_call_conflict(state, None, None, true, false);
                            return;
                        };
                        match classify_extern_wrapper_call(
                            self.func_name,
                            self.func,
                            self.interns,
                            &self.cx.effects.collections,
                            s,
                            args,
                            op.result,
                            &mut self.val_provs,
                        ) {
                            HostCallEffect::PureNonReentrant => return,
                            HostCallEffect::NonReentrantMayThrow => {
                                self.check_poison_on_possible_panic(state);
                                return;
                            }
                            HostCallEffect::Opaque => {}
                        }
                        self.check_direct_callee_conflict(bi, oi, s, state);
                    }
                    RCallee::Virtual { slot, receiver } => {
                        if let Some(targets) = self.cx.vtable_idx.resolve_targets(
                            self.cx.table,
                            &self.interns.types,
                            *slot,
                            *receiver,
                        ) {
                            for s in targets {
                                self.check_direct_callee_conflict(bi, oi, s, state);
                            }
                        } else {
                            self.check_call_conflict(state, None, None, true, false);
                        }
                    }
                    RCallee::Runtime { member, .. } => {
                        match classify_runtime_callee_effect(
                            self.interns.str(*member),
                            self.cx.has_custom_panic_hook,
                        ) {
                            HostCallEffect::PureNonReentrant => {}
                            HostCallEffect::NonReentrantMayThrow => {
                                self.check_poison_on_possible_panic(state);
                            }
                            HostCallEffect::Opaque => {
                                self.check_call_conflict(state, None, None, true, false);
                            }
                        }
                    }
                    RCallee::Nop => {}
                    RCallee::Foreign { symbol, .. } => {
                        let sym = self.interns.str(*symbol);
                        match classify_default_alloc_foreign_symbol(
                            self.cx.default_allocator,
                            self.cx.has_custom_panic_hook,
                            self.cx.table,
                            sym,
                        ) {
                            HostCallEffect::PureNonReentrant => {}
                            HostCallEffect::NonReentrantMayThrow => {
                                self.check_poison_on_possible_panic(state);
                            }
                            HostCallEffect::Opaque => {
                                let Some(s) = sym else {
                                    self.check_call_conflict(state, None, None, true, false);
                                    return;
                                };
                                if let Some(target) = self.cx.reachable.get(s) {
                                    if self
                                        .cx
                                        .table
                                        .get(s)
                                        .is_some_and(|item| item.kind == ItemKind::Fn)
                                    {
                                        self.check_call_conflict(
                                            state,
                                            self.cx.effects.shared.get(target),
                                            self.cx.effects.exclusive.get(target),
                                            self.cx.effects.opaque.contains(target),
                                            self.cx.effects.may_throw.contains(target),
                                        );
                                    } else {
                                        self.check_call_conflict(state, None, None, true, false);
                                    }
                                } else if self.cx.effects.non_opaque_diverging.contains(s) {
                                    self.check_poison_on_possible_panic(state);
                                } else {
                                    self.check_call_conflict(state, None, None, true, false);
                                }
                            }
                        }
                    }
                    RCallee::Indirect {
                        function,
                        signature,
                    } => {
                        if let Some(s) = resolve_local_const_fn_callee(
                            self.func,
                            self.interns,
                            self.cx.table,
                            *function,
                        ) {
                            self.check_direct_callee_conflict(bi, oi, s, state);
                        } else if let Some(targets) = self.cx.fn_ptr_idx.resolve_targets(
                            &self.interns.types,
                            self.interns,
                            *signature,
                        ) {
                            for s in targets {
                                self.check_direct_callee_conflict(bi, oi, s, state);
                            }
                        } else {
                            self.check_call_conflict(state, None, None, true, false);
                        }
                    }
                }
            }
            OpKind::Drop { root, path, glue } => match glue {
                DropGlue::None => {}
                DropGlue::Direct(d) => {
                    let Some(s) = self.interns.str(d.link_name) else {
                        self.check_call_conflict(state, None, None, true, false);
                        return;
                    };
                    if drop_op_is_skipped_noop(
                        self.func,
                        self.interns,
                        self.cx.heap,
                        self.cx.table,
                        root,
                        path,
                        s,
                    ) {
                        return;
                    }
                    self.check_direct_drop_glue_conflict(s, state);
                }
                DropGlue::Dynamic => {
                    if let Some(dyn_ty) =
                        extract_dropped_dyn_ty(self.func, &self.interns.types, root, path)
                    {
                        if let Some(targets) = self.cx.vtable_idx.resolve_drop_targets(
                            self.cx.table,
                            &self.interns.types,
                            dyn_ty,
                        ) {
                            for s in targets {
                                self.check_direct_drop_glue_conflict(s, state);
                            }
                            return;
                        }
                    }
                    self.check_call_conflict(state, None, None, true, false);
                }
            },
            OpKind::Host { payload, args } => {
                if let Some((callee_name, drop_glue)) = resolve_box_borrow_targets(
                    self.func,
                    self.interns,
                    payload,
                    args,
                    self.cx.item_id_to_name,
                    self.cx.drop_glue,
                    self.cx.drop_free_cx(),
                ) {
                    self.check_poison_on_possible_panic(state);
                    self.check_direct_callee_conflict(bi, oi, callee_name, state);
                    if let Some(dg) = drop_glue {
                        self.check_direct_drop_glue_conflict(dg, state);
                    }
                    return;
                }
                match classify_host_payload_with_collections(
                    self.func_name,
                    self.func,
                    self.interns,
                    &self.cx.effects.collections,
                    payload,
                    args,
                    op.result,
                    &mut self.val_provs,
                ) {
                    HostCallEffect::PureNonReentrant => {}
                    HostCallEffect::NonReentrantMayThrow => {
                        self.check_poison_on_possible_panic(state);
                    }
                    HostCallEffect::Opaque => {
                        self.check_call_conflict(state, None, None, true, false);
                    }
                }
            }
            OpKind::Assert { .. } => {
                self.check_poison_on_possible_panic(state);
            }
            OpKind::Intrinsic {
                name: iname,
                args,
                fallback,
                ..
            } => {
                let iname_str = self.interns.str(*iname).unwrap_or("");
                if iname_str == "const_eval_select" {
                    let Some(target_str) =
                        resolve_const_eval_select_runtime_callee(self.func, args, self.interns)
                    else {
                        self.check_call_conflict(state, None, None, true, false);
                        return;
                    };
                    self.check_direct_callee_conflict(bi, oi, target_str, state);
                    return;
                }
                if is_pure_non_borrowing_intrinsic(iname_str) {
                    return;
                }
                if let Some(d) = fallback {
                    if let Some(target) = self
                        .interns
                        .str(d.link_name)
                        .and_then(|s| self.cx.reachable.get(s))
                    {
                        self.check_call_conflict(
                            state,
                            self.cx.effects.shared.get(target),
                            self.cx.effects.exclusive.get(target),
                            self.cx.effects.opaque.contains(target),
                            self.cx.effects.may_throw.contains(target),
                        );
                        return;
                    }
                }
                self.check_call_conflict(state, None, None, true, false);
            }
            OpKind::NativeRc(rc) => {
                if rc.effects().calls_unknown() || rc.may_unwind() {
                    self.check_call_conflict(
                        state,
                        None,
                        None,
                        rc.effects().calls_unknown(),
                        rc.may_unwind(),
                    );
                }
            }
            OpKind::NativeVec(nv) => {
                if nv.effects().calls_unknown() || nv.may_unwind() {
                    self.check_call_conflict(
                        state,
                        None,
                        None,
                        nv.effects().calls_unknown(),
                        nv.may_unwind(),
                    );
                }
            }
            OpKind::SoaVec(soa) => {
                if soa.effects().calls_unknown() || soa.may_unwind() {
                    self.check_call_conflict(
                        state,
                        None,
                        None,
                        soa.effects().calls_unknown(),
                        soa.may_unwind(),
                    );
                }
            }
            // Local non-calling SSA ops cannot trigger re-entrant borrows or unwind-poisoning.
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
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
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => {}
        }
    }

    fn propagate_val_must_be_true(&self, src: ValueId, dst: GuardLoc, state: &mut GuardFlowState) {
        let src_is_const_one = self.const_one_vals.contains(&src);
        let src_loc = GuardLoc::Value(src);
        for &tok in &state.active {
            if src_is_const_one
                || state
                    .must_be_true
                    .get(&tok)
                    .is_some_and(|ls| ls.contains(&src_loc))
            {
                state.must_be_true.entry(tok).or_default().insert(dst);
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive SSA op transfer function tracking RefCell/Mutex/RwLock guard tokens and Option<Guard>"
    )]
    fn apply_op_state(
        &mut self,
        bi: usize,
        oi: usize,
        op: &Op,
        state: &mut GuardFlowState,
        check_disq: bool,
    ) {
        let view = self.cx.view;
        // Clear any stale `must_be_true` facts for a redefined SSA value (loop iterations).
        if let Some(res) = op.result {
            let res_loc = GuardLoc::Value(res);
            for locs in state.must_be_true.values_mut() {
                locs.remove(&res_loc);
            }
        }
        match &op.kind {
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } => {
                if let Some(info) = self
                    .interns
                    .str(*link_name)
                    .and_then(|s| view.discovery.supported_cell_items.get(s))
                    .filter(|info| view.active_cell.contains(&info.cell_ty))
                {
                    if matches!(
                        info.op,
                        CellOpKind::Borrow
                            | CellOpKind::BorrowMut
                            | CellOpKind::TryBorrow
                            | CellOpKind::TryBorrowMut
                    ) {
                        let tok = GuardToken {
                            block: bi as u32,
                            op_idx: oi as u32,
                            cell_ty: info.cell_ty,
                            is_mut: matches!(
                                info.op,
                                CellOpKind::BorrowMut | CellOpKind::TryBorrowMut
                            ),
                        };
                        let mut co_live_grew = false;
                        for &other in &state.active {
                            if other != tok {
                                let pair = if tok < other {
                                    (tok, other)
                                } else {
                                    (other, tok)
                                };
                                co_live_grew |= self.co_live.insert(pair);
                            }
                        }
                        state.active.insert(tok);
                        state.must_be_true.remove(&tok);
                        if co_live_grew && !check_disq {
                            for b_idx in 0..self.entry_states.len() {
                                let rbb = RBlockId(b_idx as u32);
                                if self.entry_states[rbb].is_some() {
                                    self.worklist.push(rbb);
                                }
                            }
                        }
                        if let Some(res) = op.result {
                            state
                                .roots
                                .insert(GuardLoc::Value(res), RootTokenState::one(tok));
                        } else if check_disq {
                            // Discarded guard without drop -> fail closed.
                            self.disq_cell.insert(info.cell_ty);
                        }
                    }
                }
            }
            OpKind::Move(src) | OpKind::Copy(src) => {
                if let Some(res) = op.result {
                    if let Some(&st) = state.roots.get(&GuardLoc::Value(*src)) {
                        state.roots.insert(GuardLoc::Value(res), st);
                    }
                    self.propagate_val_must_be_true(*src, GuardLoc::Value(res), state);
                }
            }
            OpKind::Cast {
                kind: CastKind::IntToInt | CastKind::Subtype,
                v: src,
                ..
            } => {
                if let Some(res) = op.result {
                    self.propagate_val_must_be_true(*src, GuardLoc::Value(res), state);
                }
            }
            OpKind::Aggregate {
                ty,
                variant,
                fields,
                ..
            } => {
                if let Some(res) = op.result {
                    match classify_guard_ty(
                        &self.interns.types,
                        *ty,
                        view.active_cell,
                        view.discovery,
                    ) {
                        GuardValClass::GuardOption(_, some_v)
                            if *variant == some_v && fields.len() == 1 =>
                        {
                            if let Some(&st) = state.roots.get(&GuardLoc::Value(fields[0])) {
                                state.roots.insert(GuardLoc::Value(res), st);
                            }
                        }
                        GuardValClass::GuardBothResult(_)
                            if matches!(*variant, 0 | 1) && fields.len() == 1 =>
                        {
                            if let Some(&st) = state.roots.get(&GuardLoc::Value(fields[0])) {
                                state.roots.insert(GuardLoc::Value(res), st);
                            }
                        }
                        GuardValClass::GuardMixedResult(owners)
                            if (*variant as usize) < 2
                                && fields.len() == 1
                                && owners[*variant as usize].is_some() =>
                        {
                            if let Some(&st) = state.roots.get(&GuardLoc::Value(fields[0])) {
                                state.roots.insert(GuardLoc::Value(res), st);
                            }
                        }
                        GuardValClass::None
                        | GuardValClass::Guard(_)
                        | GuardValClass::GuardRef(_, _)
                        | GuardValClass::GuardResult(_)
                        | GuardValClass::GuardOption(_, _)
                        | GuardValClass::GuardRefOption(_, _)
                        | GuardValClass::GuardBothResult(_)
                        | GuardValClass::GuardMixedResult(_)
                        | GuardValClass::GuardErr(_)
                        | GuardValClass::GuardErrRef(_) => {}
                    }
                }
            }
            OpKind::Field {
                base,
                variant: Some(var),
                field: 0,
            } => {
                if let (Some(res), Some(base_ty)) = (op.result, self.func.ty(*base)) {
                    let ok = match classify_guard_ty(
                        &self.interns.types,
                        base_ty,
                        view.active_cell,
                        view.discovery,
                    ) {
                        GuardValClass::GuardResult(_) => *var == 0,
                        GuardValClass::GuardOption(_, some_v) => *var == some_v,
                        GuardValClass::GuardBothResult(_) => matches!(*var, 0 | 1),
                        GuardValClass::GuardMixedResult(owners) => {
                            (*var as usize) < 2 && owners[*var as usize].is_some()
                        }
                        GuardValClass::None
                        | GuardValClass::Guard(_)
                        | GuardValClass::GuardRef(_, _)
                        | GuardValClass::GuardRefOption(_, _)
                        | GuardValClass::GuardErr(_)
                        | GuardValClass::GuardErrRef(_) => false,
                    };
                    if ok {
                        if let Some(&st) = state.roots.get(&GuardLoc::Value(*base)) {
                            state.roots.insert(GuardLoc::Value(res), st);
                        }
                    }
                }
            }
            OpKind::CellAlloc(cell) => {
                let cell_loc = GuardLoc::Cell(*cell);
                for locs in state.must_be_true.values_mut() {
                    locs.remove(&cell_loc);
                }
                if let Some(st) = state.roots.remove(&cell_loc) {
                    if check_disq {
                        match st.as_slice() {
                            Some(toks) => {
                                for &tok in toks {
                                    if state.active.contains(&tok) {
                                        self.disq_cell.insert(tok.cell_ty);
                                    }
                                }
                            }
                            None => {
                                for tok in &state.active {
                                    self.disq_cell.insert(tok.cell_ty);
                                }
                            }
                        }
                    }
                }
            }
            OpKind::CellStore { cell, v } => {
                let cell_loc = GuardLoc::Cell(*cell);
                for locs in state.must_be_true.values_mut() {
                    locs.remove(&cell_loc);
                }
                if !self.addr_taken_cells.contains(cell) {
                    self.propagate_val_must_be_true(*v, cell_loc, state);
                }
                if check_disq {
                    if let Some(&prev) = state.roots.get(&cell_loc) {
                        match prev.as_slice() {
                            Some(toks) => {
                                for &tok in toks {
                                    if state.active.contains(&tok) {
                                        self.disq_cell.insert(tok.cell_ty);
                                    }
                                }
                            }
                            None => {
                                for tok in &state.active {
                                    self.disq_cell.insert(tok.cell_ty);
                                }
                            }
                        }
                    }
                }
                if let Some(&st) = state.roots.get(&GuardLoc::Value(*v)) {
                    state.roots.insert(cell_loc, st);
                } else {
                    state.roots.remove(&cell_loc);
                }
            }
            OpKind::CellLoad(cell) => {
                if let Some(res) = op.result {
                    let cell_loc = GuardLoc::Cell(*cell);
                    if let Some(&st) = state.roots.get(&cell_loc) {
                        state.roots.insert(GuardLoc::Value(res), st);
                    }
                    if !self.addr_taken_cells.contains(cell) {
                        let res_loc = GuardLoc::Value(res);
                        for &tok in &state.active {
                            if state
                                .must_be_true
                                .get(&tok)
                                .is_some_and(|ls| ls.contains(&cell_loc))
                            {
                                state.must_be_true.entry(tok).or_default().insert(res_loc);
                            }
                        }
                    }
                }
            }
            OpKind::Drop {
                root,
                path,
                glue: DropGlue::None,
            } => {
                // Stage 2 (post-O) `opt::dce` prunes no-op `GuardDropGlue` calls into
                // `DropGlue::None`; still release the matching guard token accurately.
                let root_guard_class =
                    root_ty_of(self.func, root).map_or(GuardValClass::None, |ty| {
                        classify_guard_ty(&self.interns.types, ty, view.active_cell, view.discovery)
                    });
                let released_cell: Option<(TypeId, bool)> = match root_guard_class {
                    GuardValClass::Guard(c) if path.is_empty() => Some((c, false)),
                    GuardValClass::GuardResult(c)
                        if path.is_empty()
                            || matches!(
                                path.as_slice(),
                                [Proj::Downcast { variant: 0 }, Proj::Field { field: 0, .. }]
                            ) =>
                    {
                        Some((c, false))
                    }
                    GuardValClass::GuardOption(c, some_v)
                        if path.is_empty()
                            || matches!(
                                path.as_slice(),
                                [Proj::Downcast { variant }, Proj::Field { field: 0, .. }]
                                    if *variant == some_v
                            ) =>
                    {
                        Some((c, path.is_empty()))
                    }
                    GuardValClass::GuardBothResult(c)
                        if path.is_empty()
                            || matches!(
                                path.as_slice(),
                                [
                                    Proj::Downcast { variant: 0 | 1 },
                                    Proj::Field { field: 0, .. }
                                ]
                            ) =>
                    {
                        Some((c, false))
                    }
                    GuardValClass::GuardMixedResult(owners) => match path.as_slice() {
                        [Proj::Downcast { variant }, Proj::Field { field: 0, .. }]
                            if (*variant as usize) < 2 =>
                        {
                            owners[*variant as usize].map(|c| (c, false))
                        }
                        _ => None,
                    },
                    GuardValClass::None
                    | GuardValClass::Guard(_)
                    | GuardValClass::GuardRef(_, _)
                    | GuardValClass::GuardResult(_)
                    | GuardValClass::GuardOption(_, _)
                    | GuardValClass::GuardRefOption(_, _)
                    | GuardValClass::GuardBothResult(_)
                    | GuardValClass::GuardErr(_)
                    | GuardValClass::GuardErrRef(_) => None,
                };
                if let Some((cell_ty, is_guard_option_whole_drop)) = released_cell {
                    let loc = match root {
                        Root::Value(v) => GuardLoc::Value(*v),
                        Root::Cell(c) => GuardLoc::Cell(*c),
                    };
                    match state.roots.get(&loc).copied() {
                        Some(st) => match st.as_slice() {
                            Some(toks)
                                if toks.iter().all(|tok| tok.cell_ty == cell_ty)
                                    && self.tokens_mutually_exclusive(toks)
                                    && (toks.len() == 1
                                        || !toks.iter().any(|&tok| {
                                            state.roots.iter().any(|(&other_loc, &other_st)| {
                                                other_loc != loc
                                                    && matches!(other_loc, GuardLoc::Cell(_))
                                                    && other_st.may_hold(tok)
                                            })
                                        })) =>
                            {
                                for &tok in toks {
                                    state.active.remove(&tok);
                                    state.must_be_true.remove(&tok);
                                }
                                if is_guard_option_whole_drop {
                                    state.roots.remove(&loc);
                                }
                            }
                            _ if check_disq => {
                                self.disq_cell.insert(cell_ty);
                            }
                            _ => {}
                        },
                        None if is_guard_option_whole_drop => {}
                        None if check_disq => {
                            self.disq_cell.insert(cell_ty);
                        }
                        None => {}
                    }
                }
            }
            OpKind::Drop {
                root,
                path,
                glue: DropGlue::Direct(d),
            } => {
                let sym = self.interns.str(d.link_name);
                let info = sym
                    .and_then(|s| view.discovery.supported_cell_items.get(s))
                    .filter(|info| view.active_cell.contains(&info.cell_ty));
                let root_guard_class =
                    root_ty_of(self.func, root).map_or(GuardValClass::None, |ty| {
                        classify_guard_ty(&self.interns.types, ty, view.active_cell, view.discovery)
                    });
                let is_mixed_whole_drop = path.is_empty()
                    && matches!(root_guard_class, GuardValClass::GuardMixedResult(_))
                    && sym
                        .and_then(|s| view.discovery.mixed_guard_result_drop_glues.get(s))
                        .is_some_and(|&(res_ty, _)| root_ty_of(self.func, root) == Some(res_ty));
                if is_mixed_whole_drop {
                    if let GuardValClass::GuardMixedResult(owners) = root_guard_class {
                        let loc = match root {
                            Root::Value(v) => GuardLoc::Value(*v),
                            Root::Cell(c) => GuardLoc::Cell(*c),
                        };
                        match state.roots.get(&loc).copied() {
                            Some(st) => match st.as_slice() {
                                Some(toks)
                                    if toks
                                        .iter()
                                        .all(|tok| owners.contains(&Some(tok.cell_ty)))
                                        && self.tokens_mutually_exclusive(toks)
                                        && (toks.len() == 1
                                            || !toks.iter().any(|&tok| {
                                                state.roots.iter().any(|(&other_loc, &other_st)| {
                                                    other_loc != loc
                                                        && matches!(other_loc, GuardLoc::Cell(_))
                                                        && other_st.may_hold(tok)
                                                })
                                            })) =>
                                {
                                    for &tok in toks {
                                        state.active.remove(&tok);
                                        state.must_be_true.remove(&tok);
                                    }
                                    state.roots.remove(&loc);
                                }
                                _ if check_disq => {
                                    for c in owners.into_iter().flatten() {
                                        self.disq_cell.insert(c);
                                    }
                                }
                                _ => {}
                            },
                            None if owners[0].is_none() || owners[1].is_none() => {
                                // Pure non-owned-variant path (e.g. `Ok(Ref<str>)`).
                            }
                            None if check_disq => {
                                for c in owners.into_iter().flatten() {
                                    self.disq_cell.insert(c);
                                }
                            }
                            None => {}
                        }
                    }
                    return;
                }
                let releases_guard = info.is_some_and(|info| {
                    (path.is_empty()
                        && matches!(
                            info.op,
                            CellOpKind::GuardDropGlue | CellOpKind::GuardResultDropGlue
                        ))
                        || (info.op == CellOpKind::GuardDropGlue
                            && match root_guard_class {
                                GuardValClass::GuardOption(_, some_v) => matches!(
                                    path.as_slice(),
                                    [Proj::Downcast { variant }, Proj::Field { field: 0, .. }]
                                        if *variant == some_v
                                ),
                                GuardValClass::GuardBothResult(_) => matches!(
                                    path.as_slice(),
                                    [
                                        Proj::Downcast { variant: 0 | 1 },
                                        Proj::Field { field: 0, .. }
                                    ]
                                ),
                                GuardValClass::GuardMixedResult(owners) => matches!(
                                    path.as_slice(),
                                    [Proj::Downcast { variant }, Proj::Field { field: 0, .. }]
                                        if (*variant as usize) < 2
                                            && owners[*variant as usize] == Some(info.cell_ty)
                                ),
                                GuardValClass::None
                                | GuardValClass::Guard(_)
                                | GuardValClass::GuardRef(_, _)
                                | GuardValClass::GuardResult(_)
                                | GuardValClass::GuardRefOption(_, _)
                                | GuardValClass::GuardErr(_)
                                | GuardValClass::GuardErrRef(_) => matches!(
                                    path.as_slice(),
                                    [Proj::Downcast { variant: 0 }, Proj::Field { field: 0, .. }]
                                ),
                            })
                });
                if releases_guard {
                    let info = info.expect("checked");
                    let loc = match root {
                        Root::Value(v) => GuardLoc::Value(*v),
                        Root::Cell(c) => GuardLoc::Cell(*c),
                    };
                    let is_guard_option_whole_drop = path.is_empty()
                        && matches!(root_guard_class, GuardValClass::GuardOption(c, _) if c == info.cell_ty);
                    match state.roots.get(&loc).copied() {
                        Some(st) => match st.as_slice() {
                            Some(toks)
                                if toks.iter().all(|tok| tok.cell_ty == info.cell_ty)
                                    && self.tokens_mutually_exclusive(toks)
                                    && (toks.len() == 1
                                        || !toks.iter().any(|&tok| {
                                            state.roots.iter().any(|(&other_loc, &other_st)| {
                                                other_loc != loc
                                                    && matches!(other_loc, GuardLoc::Cell(_))
                                                    && other_st.may_hold(tok)
                                            })
                                        })) =>
                            {
                                for &tok in toks {
                                    state.active.remove(&tok);
                                    state.must_be_true.remove(&tok);
                                }
                                if is_guard_option_whole_drop {
                                    state.roots.remove(&loc);
                                }
                            }
                            _ if check_disq => {
                                self.disq_cell.insert(info.cell_ty);
                            }
                            _ => {}
                        },
                        None if is_guard_option_whole_drop => {
                            // Pure `Option::None` / non-guard `Result` path: dropping releases nothing.
                        }
                        None if check_disq => {
                            self.disq_cell.insert(info.cell_ty);
                        }
                        None => {}
                    }
                }
            }
            // Other ops neither acquire/release guards nor move guard tokens between SSA roots.
            OpKind::Call { .. }
            | OpKind::Field { .. }
            | OpKind::Drop { .. }
            | OpKind::Const(_)
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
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

    fn propagate(&mut self, target: &BlockTarget, edge_state: &GuardFlowState) {
        let mapped = edge_state.map_edge(
            &self.func.blocks[target.block].params,
            &target.args,
            &self.const_one_vals,
        );
        let changed = match &mut self.entry_states[target.block] {
            None => {
                self.entry_states[target.block] = Some(mapped);
                true
            }
            Some(existing) => existing.join_from(&mapped),
        };
        if changed {
            self.worklist.push(target.block);
        }
    }

    fn format_overlap_conflict_tag(&self, op: &Op) -> String {
        match &op.kind {
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } => {
                let s = self.interns.str(*link_name).unwrap_or("?");
                format!(
                    "Direct({s}, opaque={}, sh={}, ex={})",
                    self.cx.effects.opaque.contains(s),
                    self.cx.effects.shared.get(s).map_or(0, BTreeSet::len),
                    self.cx.effects.exclusive.get(s).map_or(0, BTreeSet::len)
                )
            }
            OpKind::Call {
                callee: RCallee::Virtual { slot, .. },
                ..
            } => format!("Virtual(slot={slot})"),
            OpKind::Call {
                callee: RCallee::Indirect { signature, .. },
                ..
            } => format!(
                "Indirect(sig={:016x}, fn_ptr_opaque={})",
                signature.0 as u64, self.cx.fn_ptr_idx.world_opaque
            ),
            OpKind::Call {
                callee: RCallee::Runtime { member, .. },
                ..
            } => format!("Runtime({})", self.interns.str(*member).unwrap_or("?")),
            OpKind::Drop {
                glue: DropGlue::Direct(d),
                ..
            } => {
                let s = self.interns.str(d.link_name).unwrap_or("?");
                format!("Drop({s}, opaque={})", self.cx.effects.opaque.contains(s))
            }
            OpKind::Drop {
                glue: DropGlue::Dynamic,
                ..
            } => "Drop(Dynamic)".to_owned(),
            OpKind::Call { .. }
            | OpKind::Drop { .. }
            | OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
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
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => {
                format!("{:?}", std::mem::discriminant(&op.kind))
            }
        }
    }

    fn propagate_block(&mut self, bb: RBlockId) {
        let Some(mut state) = self.entry_states[bb].clone() else {
            return;
        };
        let bi = bb.index();
        let block = &self.func.blocks[bb];
        for (oi, op) in block.plain_ops.iter().enumerate() {
            self.apply_op_state(bi, oi, op, &mut state, false);
        }
        let invoke_oi = block.plain_ops.len();
        match &block.term {
            RTerm::Goto(target) => {
                self.propagate(target, &state);
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => {
                let live_ok_only =
                    self.discr_of_guard_result
                        .get(scrut)
                        .and_then(|&(base, cell_ty)| {
                            state
                                .roots
                                .get(&GuardLoc::Value(base))
                                .and_then(RootTokenState::as_slice)
                                .is_some_and(|toks| toks.iter().all(|tok| tok.cell_ty == cell_ty))
                                .then(|| {
                                    cases
                                        .iter()
                                        .find(|c| c.value == 0)
                                        .map_or(default, |c| &c.target)
                                })
                        });
                if let Some(ok_target) = live_ok_only {
                    self.propagate(ok_target, &state);
                } else if let Some(&(opt_loc, cell_ty, some_v)) =
                    self.discr_of_guard_option.get(scrut)
                {
                    let mut none_state = state.clone();
                    let opt_st = none_state.roots.get(&opt_loc).copied();
                    if let Some(toks) = opt_st.as_ref().and_then(RootTokenState::as_slice) {
                        if toks.iter().all(|tok| tok.cell_ty == cell_ty)
                            && self.tokens_mutually_exclusive(toks)
                        {
                            let held_in_other_cell = toks.iter().any(|&tok| {
                                none_state.roots.iter().any(|(&loc, &st)| {
                                    loc != opt_loc
                                        && matches!(loc, GuardLoc::Cell(_))
                                        && st.may_hold(tok)
                                })
                            });
                            if !held_in_other_cell {
                                for &tok in toks {
                                    none_state.active.remove(&tok);
                                    none_state.must_be_true.remove(&tok);
                                }
                                none_state.roots.remove(&opt_loc);
                            }
                        }
                    }
                    let some_val = u128::from(some_v);
                    let mut some_in_cases = false;
                    for c in cases {
                        if c.value == some_val {
                            some_in_cases = true;
                            self.propagate(&c.target, &state);
                        } else {
                            self.propagate(&c.target, &none_state);
                        }
                    }
                    if some_in_cases {
                        self.propagate(default, &none_state);
                    } else {
                        self.propagate(default, &state);
                    }
                } else {
                    let is_bool_scrut = matches!(
                        self.interns
                            .types
                            .get(self.interns.types.peeled(*scrut_ty))
                            .map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    );
                    let false_state = state.without_tokens_requiring_true(*scrut);
                    for c in cases {
                        if c.value == 0 {
                            self.propagate(&c.target, &false_state);
                        } else {
                            self.propagate(&c.target, &state);
                        }
                    }
                    let default_is_false = is_bool_scrut
                        && cases.iter().any(|c| c.value == 1)
                        && !cases.iter().any(|c| c.value == 0);
                    if default_is_false {
                        self.propagate(default, &false_state);
                    } else {
                        self.propagate(default, &state);
                    }
                }
            }
            RTerm::Invoke { op, normal, unwind } => {
                let raw_op = op.as_op();
                // Unwind edge sees pre-op state (a throwing borrow did NOT acquire a guard;
                // a throwing drop conservatively retains the guard).
                self.propagate(unwind, &state);
                self.apply_op_state(bi, invoke_oi, raw_op, &mut state, false);
                self.propagate(normal, &state);
            }
            RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
        }
    }

    fn verify_block(&mut self, bb: RBlockId) {
        let Some(mut state) = self.entry_states[bb].clone() else {
            return;
        };
        let bi = bb.index();
        let block = &self.func.blocks[bb];
        for (oi, op) in block.plain_ops.iter().enumerate() {
            let b = self.disq_cell.len();
            self.check_op_conflicts(bi, oi, op, &state);
            if self.cx.explain && self.disq_cell.len() > b {
                eprintln!(
                    "[rc_cell.overlap] in {} bb{bi}#{oi} conflict on {:?} (vtable_opaque={})",
                    self.func_name,
                    self.format_overlap_conflict_tag(op),
                    self.cx.vtable_idx.world_opaque
                );
            }
            let b2 = self.disq_cell.len();
            self.apply_op_state(bi, oi, op, &mut state, true);
            if self.cx.explain && self.disq_cell.len() > b2 {
                eprintln!(
                    "[rc_cell.overlap] in {} bb{bi}#{oi} apply_op_state disq",
                    self.func_name
                );
            }
        }
        let invoke_oi = block.plain_ops.len();
        match &block.term {
            RTerm::Invoke { op, .. } => {
                let raw_op = op.as_op();
                let b = self.disq_cell.len();
                self.check_op_conflicts(bi, invoke_oi, raw_op, &state);
                if self.cx.explain && self.disq_cell.len() > b {
                    eprintln!(
                        "[rc_cell.overlap] in {} bb{bi}#invoke conflict on {:?} (vtable_opaque={}, fn_ptr_opaque={})",
                        self.func_name,
                        self.format_overlap_conflict_tag(raw_op),
                        self.cx.vtable_idx.world_opaque,
                        self.cx.fn_ptr_idx.world_opaque
                    );
                }
                // Any active exclusive lock on a poison-tracking `Mutex`/`RwLock` that crosses
                // an unwind edge would poison the lock if the invoke throws -> fail closed.
                self.check_poison_on_possible_panic(&state);
                let b2 = self.disq_cell.len();
                self.apply_op_state(bi, invoke_oi, raw_op, &mut state, true);
                if self.cx.explain && self.disq_cell.len() > b2 {
                    eprintln!(
                        "[rc_cell.overlap] in {} bb{bi}#invoke apply_op_state disq",
                        self.func_name
                    );
                }
            }
            RTerm::Return(_) | RTerm::Throw(_) => {
                let b = self.disq_cell.len();
                for tok in &state.active {
                    self.disq_cell.insert(tok.cell_ty);
                }
                if self.cx.explain && self.disq_cell.len() > b {
                    eprintln!(
                        "[rc_cell.overlap] in {} bb{bi}#exit active guard at return/throw",
                        self.func_name
                    );
                }
            }
            RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Unreachable => {}
        }
    }
}

/// Maps `Discriminant(opt)` values (and copies/moves thereof) back to `(opt_loc, cell_ty,
/// some_variant)` when `opt` is a `GuardOption` (`Option<Ref<T>>` / `Option<RefMut<T>>`), so
/// `Switch` clears the option's guard token on the `None` branch while retaining it on `Some`.
fn collect_guard_option_discriminants(
    func: &Func,
    types: &TypeTable,
    view: ActivePlanView<'_>,
) -> HashMap<ValueId, (GuardLoc, TypeId, u32)> {
    let mut val_cell_origin: HashMap<ValueId, CellId> = HashMap::new();
    let mut discr_of_guard_option: HashMap<ValueId, (GuardLoc, TypeId, u32)> = HashMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellLoad(c) => {
                    if let Some(res) = op.result {
                        val_cell_origin.insert(res, *c);
                    }
                }
                OpKind::Discriminant(base) => {
                    if let (Some(res), Some(base_ty)) = (op.result, func.ty(*base)) {
                        let opt_info = match classify_guard_ty(
                            types,
                            base_ty,
                            view.active_cell,
                            view.discovery,
                        ) {
                            GuardValClass::GuardOption(cell_ty, some_v) => Some((cell_ty, some_v)),
                            GuardValClass::GuardMixedResult([Some(cell_ty), None]) => {
                                Some((cell_ty, 0))
                            }
                            GuardValClass::GuardMixedResult([None, Some(cell_ty)]) => {
                                Some((cell_ty, 1))
                            }
                            GuardValClass::None
                            | GuardValClass::Guard(_)
                            | GuardValClass::GuardRef(_, _)
                            | GuardValClass::GuardResult(_)
                            | GuardValClass::GuardRefOption(_, _)
                            | GuardValClass::GuardBothResult(_)
                            | GuardValClass::GuardMixedResult(_)
                            | GuardValClass::GuardErr(_)
                            | GuardValClass::GuardErrRef(_) => None,
                        };
                        if let Some((cell_ty, some_v)) = opt_info {
                            let loc = val_cell_origin
                                .get(base)
                                .copied()
                                .map_or(GuardLoc::Value(*base), GuardLoc::Cell);
                            discr_of_guard_option.insert(res, (loc, cell_ty, some_v));
                        }
                    }
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if let (Some(res), Some(&info)) = (op.result, discr_of_guard_option.get(src)) {
                        discr_of_guard_option.insert(res, info);
                    }
                    if let (Some(res), Some(&c)) = (op.result, val_cell_origin.get(src)) {
                        val_cell_origin.insert(res, c);
                    }
                }
                OpKind::Const(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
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
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    discr_of_guard_option
}

/// Verifies that a direct call `call_op` to `Rc<str>::ptr_eq(a, b)` / `Arc<str>::ptr_eq(a, b)` is
/// strictly a pure `PartialEq` identity shortcut (`ptr_eq(a, b) || *a == *b`,
/// `!ptr_eq(a, b) && *a != *b`, or the jump-threaded equivalent `if ptr_eq(a, b) || *a == *b`),
/// including across bounded linear single-predecessor `Goto`/`Invoke` chains
/// (e.g. `bb_eq (RcSameAlloc) -> bb_a (NativeRcDeref) -> bb_b (NativeRcDeref) -> bb_cmp (StrEq) -> join`).
///
/// Soundness: under baseline Rust, `ptr_eq(a, b) || (*a == *b)` is mathematically equal to
/// `*a == *b` (and `!ptr_eq(a, b) && (*a != *b)` is mathematically equal to `*a != *b`). Under
/// `rcfree` `Rc<str>`, `ptr_eq(a, b)` lowers to JS string value equality `a === b`, so
/// `(a === b) || (a === b)` is 100% observationally identical. Fails closed (`false`) on every
/// other call site (including direct user `Rc::ptr_eq(&s1, &s2)` calls).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "CFG verifier inspects func, interns, link table, stdlib crate set, plan view, and call site across PartialEq shortcut forms"
)]
fn is_verified_rc_str_partial_eq_shortcut(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    std_crate_ids: &BTreeSet<u64>,
    view: ActivePlanView<'_>,
    call_op: &Op,
    args: &[ValueId],
    rc_ty: TypeId,
) -> bool {
    const MAX_SWITCH_CHAIN: usize = 4;
    const MAX_SLOW_CHAIN: usize = 8;
    const MAX_FAST_CHAIN: usize = 4;

    let Some(res_v) = call_op.result else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }

    // Count CFG predecessors for every block so linear single-predecessor chain hops cannot be
    // entered from unrelated paths.
    let mut pred_count: IndexVec<RBlockId, u32> = IndexVec::from_elem(0, func.blocks.len());
    for block in &func.blocks {
        match &block.term {
            RTerm::Goto(t) => pred_count[t.block] += 1,
            RTerm::Switch { cases, default, .. } => {
                for c in cases {
                    pred_count[c.target.block] += 1;
                }
                pred_count[default.block] += 1;
            }
            RTerm::Invoke { normal, unwind, .. } => {
                pred_count[normal.block] += 1;
                pred_count[unwind.block] += 1;
            }
            RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
        }
    }

    #[derive(Clone, Copy, Eq, Hash, PartialEq)]
    enum SimpleProj {
        Deref,
        Field(u32),
        Downcast(u32),
    }
    let to_simple_path = |path: &[Proj]| -> Option<Vec<SimpleProj>> {
        let mut out = Vec::with_capacity(path.len());
        for p in path {
            match p {
                Proj::Deref => out.push(SimpleProj::Deref),
                Proj::Field { field, .. } => out.push(SimpleProj::Field(*field)),
                Proj::Downcast { variant } => out.push(SimpleProj::Downcast(*variant)),
                Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                    return None;
                }
            }
        }
        Some(out)
    };

    // Build simple same-function Copy/Move/Subtype/reborrow alias resolution and locate `call_op`.
    enum CallLoc<'a> {
        Plain(RBlockId, usize),
        Invoke(RBlockId, &'a BlockTarget),
    }
    let mut alias_of: HashMap<ValueId, ValueId> = HashMap::new();
    let mut const_bool_of: HashMap<ValueId, bool> = HashMap::new();
    let mut raw_borrow_places: Vec<(ValueId, ValueId, Vec<SimpleProj>)> = Vec::new();
    let mut call_loc: Option<CallLoc<'_>> = None;
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if op.result == Some(res_v) {
                call_loc = Some(CallLoc::Plain(bi, oi));
            }
            match &op.kind {
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: s,
                    ..
                } => {
                    if let Some(r) = op.result {
                        alias_of.insert(r, *s);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    mutable: false,
                } if matches!(path.as_slice(), [Proj::Deref]) => {
                    if let Some(r) = op.result {
                        alias_of.insert(r, *s);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    mutable: false,
                } if !path.is_empty() => {
                    if let (Some(r), Some(sp)) = (op.result, to_simple_path(path)) {
                        raw_borrow_places.push((r, *s, sp));
                    }
                }
                OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                    if let Some(r) = op.result {
                        if func
                            .ty(r)
                            .and_then(|t| interns.types.get(interns.types.peeled(t)))
                            .is_some_and(|d| d.kind == TypeKind::Bool)
                        {
                            const_bool_of.insert(r, *bits != 0);
                        }
                    }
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
                | OpKind::VtableEq { .. } => {}
            }
        }
        if let RTerm::Invoke { op, normal, .. } = &block.term {
            if op.as_op().result == Some(res_v) {
                call_loc = Some(CallLoc::Invoke(bi, normal));
            }
        }
    }
    let Some(call_loc) = call_loc else {
        return false;
    };
    let resolve_with = |aliases: &HashMap<ValueId, ValueId>, mut v: ValueId| -> ValueId {
        for _ in 0..16 {
            match aliases.get(&v) {
                Some(&prev) if prev != v => v = prev,
                _ => break,
            }
        }
        v
    };
    let resolve_bool_with = |aliases: &HashMap<ValueId, ValueId>,
                             bools: &HashMap<ValueId, bool>,
                             v: ValueId|
     -> Option<bool> { bools.get(&resolve_with(aliases, v)).copied() };
    // Canonicalize identical immutable field `BorrowView`s on the same root SSA value so inlined
    // struct `PartialEq` (`ptr_eq(&self.k, &other.k) || *self.k == *other.k`) equates the
    // re-borrowed field references in `false_target` with `arg_a`/`arg_b`.
    let mut place_canon: HashMap<(ValueId, Vec<SimpleProj>), ValueId> = HashMap::new();
    for (r, base, sp) in raw_borrow_places {
        let root = resolve_with(&alias_of, base);
        let key = (root, sp);
        if let Some(&prev) = place_canon.get(&key) {
            alias_of.insert(r, prev);
        } else {
            place_canon.insert(key, r);
        }
    }
    let arg_a = resolve_with(&alias_of, args[0]);
    let arg_b = resolve_with(&alias_of, args[1]);

    // 1. Track `res_v` from `call_loc` through 0..=MAX_SWITCH_CHAIN pure single-predecessor `Goto`
    //    hops (optional `Copy`/`Move`/`Unary(Not)`) directly into `switch_bb`'s `RTerm::Switch`,
    //    with zero side-effecting ops along the chain and zero uses of `res_v` (or derived bools)
    //    anywhere outside `switch_chain_blocks`.
    let mut tracked_bools: HashMap<ValueId, bool> = HashMap::from([(res_v, false)]);
    let mut final_scrut = res_v;
    let mut final_inv = false;
    let mut switch_chain_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    let (call_bb, call_plain_oi, mut cur_sw_bb, mut cur_sw_start_oi) = match call_loc {
        CallLoc::Plain(bb, oi) => (bb, Some(oi), bb, oi + 1),
        CallLoc::Invoke(bb, normal) => {
            if pred_count[normal.block] != 1 {
                return false;
            }
            let next_params = &func.blocks[normal.block].params;
            if normal.args.len() != next_params.len() {
                return false;
            }
            for (&arg, &param) in normal.args.iter().zip(next_params) {
                if let Some(&inv) = tracked_bools.get(&arg) {
                    tracked_bools.insert(param, inv);
                    final_scrut = param;
                    final_inv = inv;
                }
            }
            switch_chain_blocks.insert(bb);
            (bb, None, normal.block, 0)
        }
    };
    let mut switch_bb_opt: Option<RBlockId> = None;
    for _ in 0..=MAX_SWITCH_CHAIN {
        if !switch_chain_blocks.insert(cur_sw_bb) {
            return false;
        }
        let block = &func.blocks[cur_sw_bb];
        for op in &block.plain_ops[cur_sw_start_oi..] {
            match &op.kind {
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: s,
                    ..
                } => {
                    if let (Some(r), Some(&inv)) = (op.result, tracked_bools.get(s)) {
                        tracked_bools.insert(r, inv);
                        final_scrut = r;
                        final_inv = inv;
                    }
                }
                OpKind::Unary {
                    op: UnaryOp::Not,
                    v: s,
                    ..
                } => {
                    if let (Some(r), Some(&inv)) = (op.result, tracked_bools.get(s)) {
                        tracked_bools.insert(r, !inv);
                        final_scrut = r;
                        final_inv = !inv;
                    }
                }
                OpKind::Const(_)
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Aggregate { .. }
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
                | OpKind::VtableEq { .. } => return false,
            }
        }
        match &block.term {
            RTerm::Switch { .. } => {
                switch_bb_opt = Some(cur_sw_bb);
                break;
            }
            RTerm::Goto(next) => {
                if pred_count[next.block] != 1 {
                    return false;
                }
                let next_params = &func.blocks[next.block].params;
                if next.args.len() != next_params.len() {
                    return false;
                }
                for (&arg, &param) in next.args.iter().zip(next_params) {
                    if let Some(&inv) = tracked_bools.get(&arg) {
                        tracked_bools.insert(param, inv);
                        final_scrut = param;
                        final_inv = inv;
                    }
                }
                cur_sw_bb = next.block;
                cur_sw_start_oi = 0;
            }
            RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable | RTerm::Invoke { .. } => {
                return false;
            }
        }
    }
    let Some(switch_bb) = switch_bb_opt else {
        return false;
    };

    // Verify no tracked bool escapes `switch_chain_blocks` or is used anywhere outside it.
    for (bi, block) in func.blocks.iter_enumerated() {
        let in_chain = switch_chain_blocks.contains(&bi);
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if in_chain && (bi != call_bb || call_plain_oi.is_some_and(|coi| oi > coi)) {
                continue;
            }
            let mut leaked = false;
            op.kind.for_each_use(|u| {
                if tracked_bools.contains_key(&u) {
                    leaked = true;
                }
            });
            if leaked {
                return false;
            }
        }
        if !in_chain {
            let mut leaked = false;
            block.term.for_each_use(|u| {
                if tracked_bools.contains_key(&u) {
                    leaked = true;
                }
            });
            if leaked {
                return false;
            }
        } else if let RTerm::Invoke { unwind, .. } = &block.term {
            if unwind.args.iter().any(|u| tracked_bools.contains_key(u)) {
                return false;
            }
        }
    }
    let RTerm::Switch {
        scrut,
        cases,
        default,
        ..
    } = &func.blocks[switch_bb].term
    else {
        return false;
    };
    if *scrut != final_scrut {
        return false;
    }
    // Determine `ptr_eq == true` and `ptr_eq == false` branch targets from the boolean switch.
    let target_for_scrut_val = |val: u128| -> &BlockTarget {
        cases
            .iter()
            .find(|c| c.value == val)
            .map_or(default, |c| &c.target)
    };
    let (true_target, false_target) = if !final_inv {
        (target_for_scrut_val(1), target_for_scrut_val(0))
    } else {
        (target_for_scrut_val(0), target_for_scrut_val(1))
    };
    // Ensure tracked bools are not passed as edge args to either branch.
    if true_target
        .args
        .iter()
        .chain(&false_target.args)
        .any(|u| tracked_bools.contains_key(u))
    {
        return false;
    }

    // 2. Walk a bounded linear single-predecessor chain from `false_target.block` (up to
    //    `MAX_SLOW_CHAIN` blocks): must contain ONLY pure `RcDeref(a)`, `RcDeref(b)`, a stdlib
    //    `&str == &str` call on `(sa, sb)`, and optional `Unary(Not)` / `Copy` / `Move`.
    let is_rc_deref_call = |callee: &RCallee, semantic: &CallSemantic| -> bool {
        if matches!(
            semantic,
            CallSemantic::Standard(StandardOperation::RcDeref | StandardOperation::NativeRcDeref)
        ) {
            return true;
        }
        if let RCallee::Direct { link_name, .. } = callee {
            if let Some(s) = interns.str(*link_name) {
                if view
                    .discovery
                    .supported_rc_items
                    .get(s)
                    .is_some_and(|i| i.rc_ty == rc_ty && i.op == RcOpKind::Deref)
                {
                    return true;
                }
            }
        }
        false
    };
    let is_str_or_bytes_eq_call = |callee: &RCallee,
                                   semantic: &CallSemantic|
     -> Option<(bool, bool)> {
        // Returns `Some((is_ne, expects_bytes))`: `is_ne = false` for `==`, `true` for `!=`;
        // `expects_bytes = false` for `&str`, `true` for `&[u8]`.
        if matches!(
            semantic,
            CallSemantic::Standard(StandardOperation::StrEq | StandardOperation::BstrEq)
        ) {
            return Some((false, false));
        }
        let RCallee::Direct { link_name, .. } = callee else {
            return None;
        };
        let sym = interns.str(*link_name)?;
        let item = table.get(sym)?;
        if let Some(BodySemantic::Standard(StandardOperation::StrEq | StandardOperation::BstrEq)) =
            item.jir.semantic()
        {
            return Some((false, false));
        }
        let item_interns = item.jir.interns()?;
        let sig = item.jir.fn_signature()?;
        let is_std = item
            .jir
            .body()
            .and_then(|b| match b {
                Body::Function(f) => Some(f.item.definition.crate_id),
                Body::Static(_) | Body::Vtable(_) => None,
            })
            .is_some_and(|cid| std_crate_ids.is_empty() || std_crate_ids.contains(&cid));
        if !is_std || sig.arguments.len() != 2 {
            return None;
        }
        let (_, path) = crate::lower::semantic_ops::item_origin_info(item, item_interns);
        let is_str_ref = |t: TypeId| {
            matches!(
                item_interns
                    .types
                    .get(item_interns.types.peeled(t))
                    .map(|d| &d.kind),
                Some(TypeKind::Reference {
                    pointee,
                    mutable: false
                }) if item_interns
                    .types
                    .get(item_interns.types.peeled(*pointee))
                    .is_some_and(|p| p.kind == TypeKind::Str)
            )
        };
        let is_u8_slice_ref = |t: TypeId| {
            matches!(
                item_interns
                    .types
                    .get(item_interns.types.peeled(t))
                    .map(|d| &d.kind),
                Some(TypeKind::Reference {
                    pointee,
                    mutable: false
                }) if matches!(
                    item_interns
                        .types
                        .get(item_interns.types.peeled(*pointee))
                        .map(|p| &p.kind),
                    Some(TypeKind::Slice(elem))
                        if item_interns.types.byte_element(*elem)
                            || matches!(
                                item_interns
                                    .types
                                    .get(item_interns.types.peeled(*elem))
                                    .map(|e| &e.kind),
                                Some(TypeKind::Integer {
                                    signed: false,
                                    width: mires_object::jir::types::IntWidth::W8,
                                })
                            )
                )
            )
        };
        if !item_interns
            .types
            .get(item_interns.types.peeled(sig.result))
            .is_some_and(|d| d.kind == TypeKind::Bool)
        {
            return None;
        }
        let expects_bytes = if is_str_ref(sig.arguments[0]) && is_str_ref(sig.arguments[1]) {
            false
        } else if is_u8_slice_ref(sig.arguments[0]) && is_u8_slice_ref(sig.arguments[1]) {
            true
        } else {
            return None;
        };
        if path.ends_with(">::eq")
            || path.ends_with("::PartialEq::eq")
            || (expects_bytes && path.ends_with(">::equal"))
        {
            Some((false, expects_bytes))
        } else if path.ends_with(">::ne") || path.ends_with("::PartialEq::ne") {
            Some((true, expects_bytes))
        } else {
            None
        }
    };

    let is_local_str_ref = |t: TypeId| {
        matches!(
            interns.types.get(interns.types.peeled(t)).map(|d| &d.kind),
            Some(TypeKind::Reference {
                pointee,
                mutable: false
            }) if interns
                .types
                .get(interns.types.peeled(*pointee))
                .is_some_and(|p| p.kind == TypeKind::Str)
        )
    };
    let is_local_u8_slice_ref = |t: TypeId| {
        matches!(
            interns.types.get(interns.types.peeled(t)).map(|d| &d.kind),
            Some(TypeKind::Reference {
                pointee,
                mutable: false
            }) if matches!(
                interns
                    .types
                    .get(interns.types.peeled(*pointee))
                    .map(|p| &p.kind),
                Some(TypeKind::Slice(elem))
                    if interns.types.byte_element(*elem)
                        || matches!(
                            interns
                                .types
                                .get(interns.types.peeled(*elem))
                                .map(|e| &e.kind),
                            Some(TypeKind::Integer {
                                signed: false,
                                width: mires_object::jir::types::IntWidth::W8,
                            })
                        )
            )
        )
    };

    let mut slow_alias = alias_of.clone();
    let mut deref_of: HashMap<ValueId, ValueId> = HashMap::new(); // &str val -> resolved Rc ref
    let mut bytes_of: HashMap<ValueId, ValueId> = HashMap::new(); // &[u8] (str::as_bytes) -> resolved Rc ref
    let mut str_cmp_vals: HashMap<ValueId, bool> = HashMap::new(); // bool val -> is_negated (ne)

    // Pre-populate `deref_of` from hoisted `RcDeref(arg_a)` / `RcDeref(arg_b)` calls in `func`
    // (safe because `Rc<str>` is immutable).
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee,
                args: cargs,
                semantic,
                ..
            } = &op.kind
            {
                if cargs.len() == 1 && is_rc_deref_call(callee, semantic) {
                    let src = resolve_with(&alias_of, cargs[0]);
                    if src == arg_a || src == arg_b {
                        if let Some(r) = op.result {
                            deref_of.insert(r, src);
                        }
                    }
                }
            }
        }
    }

    // Bind initial edge args (if any) on `false_target`.
    let init_slow_params = &func.blocks[false_target.block].params;
    if false_target.args.len() != init_slow_params.len() {
        return false;
    }
    for (&arg, &param) in false_target.args.iter().zip(init_slow_params) {
        slow_alias.insert(param, resolve_with(&slow_alias, arg));
        if let Some(&src_rc) = deref_of
            .get(&arg)
            .or_else(|| deref_of.get(&resolve_with(&slow_alias, arg)))
        {
            deref_of.insert(param, src_rc);
        }
    }

    let step_slow_op = |op: &Op,
                        slow_alias: &mut HashMap<ValueId, ValueId>,
                        deref_of: &mut HashMap<ValueId, ValueId>,
                        bytes_of: &mut HashMap<ValueId, ValueId>,
                        str_cmp_vals: &mut HashMap<ValueId, bool>|
     -> bool {
        match &op.kind {
            OpKind::Copy(s)
            | OpKind::Move(s)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: s,
                ..
            } => {
                if let Some(r) = op.result {
                    slow_alias.insert(r, *s);
                    if let Some(&src_rc) = deref_of.get(s) {
                        deref_of.insert(r, src_rc);
                    }
                    if let Some(&src_rc) = bytes_of.get(s) {
                        bytes_of.insert(r, src_rc);
                    }
                    if let Some(&neg) = str_cmp_vals.get(s) {
                        str_cmp_vals.insert(r, neg);
                    }
                }
                true
            }
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from: _,
                to,
            } => {
                // Inlined `str::as_bytes`: `Transmute(&str -> &[u8])`.
                let Some(r) = op.result else {
                    return false;
                };
                if !func.ty(*s).is_some_and(is_local_str_ref) || !is_local_u8_slice_ref(*to) {
                    return false;
                }
                let Some(&src_rc) = deref_of
                    .get(s)
                    .or_else(|| deref_of.get(&resolve_with(slow_alias, *s)))
                else {
                    return false;
                };
                bytes_of.insert(r, src_rc);
                true
            }
            OpKind::BorrowView {
                root: Root::Value(s),
                path,
                mutable: false,
            } if matches!(path.as_slice(), [Proj::Deref]) => {
                if let Some(r) = op.result {
                    slow_alias.insert(r, *s);
                    if let Some(&src_rc) = deref_of.get(s) {
                        deref_of.insert(r, src_rc);
                    }
                    if let Some(&src_rc) = bytes_of.get(s) {
                        bytes_of.insert(r, src_rc);
                    }
                }
                true
            }
            OpKind::BorrowView {
                root: Root::Value(s),
                path,
                mutable: false,
            } if !path.is_empty() => {
                let (Some(r), Some(sp)) = (op.result, to_simple_path(path)) else {
                    return false;
                };
                let key = (resolve_with(slow_alias, *s), sp);
                let Some(&canon) = place_canon.get(&key) else {
                    return false;
                };
                let resolved_canon = resolve_with(&alias_of, canon);
                if resolved_canon != arg_a && resolved_canon != arg_b {
                    return false;
                }
                slow_alias.insert(r, resolved_canon);
                true
            }
            OpKind::Const(_)
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            OpKind::Unary {
                op: UnaryOp::Not,
                v: s,
                ..
            } => {
                if let (Some(r), Some(&neg)) = (op.result, str_cmp_vals.get(s)) {
                    str_cmp_vals.insert(r, !neg);
                    true
                } else {
                    false
                }
            }
            OpKind::Call {
                callee,
                args: cargs,
                semantic,
                ..
            } => {
                if cargs.len() == 1 && is_rc_deref_call(callee, semantic) {
                    let src = resolve_with(slow_alias, cargs[0]);
                    if src != arg_a && src != arg_b {
                        return false;
                    }
                    let Some(r) = op.result else {
                        return false;
                    };
                    deref_of.insert(r, src);
                    true
                } else if cargs.len() == 2 {
                    let Some((is_ne, expects_bytes)) = is_str_or_bytes_eq_call(callee, semantic)
                    else {
                        return false;
                    };
                    let src_map = if expects_bytes {
                        &*bytes_of
                    } else {
                        &*deref_of
                    };
                    let (Some(&ra), Some(&rb)) = (
                        src_map
                            .get(&cargs[0])
                            .or_else(|| src_map.get(&resolve_with(slow_alias, cargs[0]))),
                        src_map
                            .get(&cargs[1])
                            .or_else(|| src_map.get(&resolve_with(slow_alias, cargs[1]))),
                    ) else {
                        return false;
                    };
                    let pair_ok = (ra == arg_a && rb == arg_b) || (ra == arg_b && rb == arg_a);
                    if !pair_ok {
                        return false;
                    }
                    let Some(r) = op.result else {
                        return false;
                    };
                    str_cmp_vals.insert(r, is_ne);
                    true
                } else {
                    false
                }
            }
            OpKind::Aggregate { .. }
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
            | OpKind::VtableEq { .. } => false,
        }
    };

    let is_pure_fast_block = |bb: RBlockId| -> bool {
        func.blocks[bb].plain_ops.iter().all(|op| {
            matches!(
                op.kind,
                OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        ..
                    }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            )
        })
    };

    // Helper for Form 1b: check whether `true_target` (or 1..=MAX_FAST_CHAIN pure Goto hops from
    // `true_target`) reaches `slow_join.block` differing ONLY in a single bool slot (`!slow_neg`
    // vs `slow_neg`).
    let matches_fast_join = |slow_join: &BlockTarget,
                             slow_alias: &HashMap<ValueId, ValueId>,
                             str_cmp_vals: &HashMap<ValueId, bool>|
     -> bool {
        let mut fast_alias = alias_of.clone();
        let mut fast_bools = const_bool_of.clone();
        let mut cur_fast = true_target;
        let mut visited_fast: BTreeSet<RBlockId> = BTreeSet::new();
        let mut matched_fast_join: Option<&BlockTarget> = None;
        for _ in 0..=MAX_FAST_CHAIN {
            if cur_fast.block == slow_join.block {
                matched_fast_join = Some(cur_fast);
                break;
            }
            if !visited_fast.insert(cur_fast.block) || !is_pure_fast_block(cur_fast.block) {
                return false;
            }
            let fblock = &func.blocks[cur_fast.block];
            if cur_fast.args.len() != fblock.params.len() {
                return false;
            }
            for (&arg, &param) in cur_fast.args.iter().zip(&fblock.params) {
                fast_alias.insert(param, resolve_with(&fast_alias, arg));
                if let Some(b) = resolve_bool_with(&fast_alias, &fast_bools, arg) {
                    fast_bools.insert(param, b);
                }
            }
            let RTerm::Goto(next_f) = &fblock.term else {
                return false;
            };
            cur_fast = next_f;
        }
        let Some(fast_join) = matched_fast_join else {
            return false;
        };
        if fast_join.args.len() != slow_join.args.len() {
            return false;
        }
        let mut matched_bool_slot = false;
        for (&fa, &sa) in fast_join.args.iter().zip(&slow_join.args) {
            if resolve_with(&fast_alias, fa) == resolve_with(slow_alias, sa) {
                continue;
            }
            if matched_bool_slot {
                return false;
            }
            let Some(&slow_neg) = str_cmp_vals.get(&sa) else {
                return false;
            };
            if resolve_bool_with(&fast_alias, &fast_bools, fa) != Some(!slow_neg) {
                return false;
            }
            matched_bool_slot = true;
        }
        matched_bool_slot
    };

    // Helper for Form 1a: check whether `true_target` (or 0..=MAX_FAST_CHAIN pure Goto hops) ends
    // in `RTerm::Return(Some(fast_ret))` with constant bool `!slow_neg`.
    let matches_fast_return = |expected_bool: bool| -> bool {
        let mut fast_alias = alias_of.clone();
        let mut fast_bools = const_bool_of.clone();
        let mut cur_fast = true_target;
        let mut visited_fast: BTreeSet<RBlockId> = BTreeSet::new();
        for _ in 0..=MAX_FAST_CHAIN {
            if !visited_fast.insert(cur_fast.block) || !is_pure_fast_block(cur_fast.block) {
                return false;
            }
            let fblock = &func.blocks[cur_fast.block];
            if cur_fast.args.len() != fblock.params.len() {
                return false;
            }
            for (&arg, &param) in cur_fast.args.iter().zip(&fblock.params) {
                fast_alias.insert(param, resolve_with(&fast_alias, arg));
                if let Some(b) = resolve_bool_with(&fast_alias, &fast_bools, arg) {
                    fast_bools.insert(param, b);
                }
            }
            match &fblock.term {
                RTerm::Return(Some(fast_ret)) => {
                    return resolve_bool_with(&fast_alias, &fast_bools, *fast_ret)
                        == Some(expected_bool);
                }
                RTerm::Goto(next_f) => cur_fast = next_f,
                RTerm::Return(None)
                | RTerm::Switch { .. }
                | RTerm::Invoke { .. }
                | RTerm::Throw(_)
                | RTerm::Unreachable => return false,
            }
        }
        false
    };

    let propagate_slow_edge = |target: &BlockTarget,
                               slow_alias: &mut HashMap<ValueId, ValueId>,
                               deref_of: &mut HashMap<ValueId, ValueId>,
                               bytes_of: &mut HashMap<ValueId, ValueId>,
                               str_cmp_vals: &mut HashMap<ValueId, bool>|
     -> bool {
        let next_params = &func.blocks[target.block].params;
        if target.args.len() != next_params.len() {
            return false;
        }
        let mut new_alias = Vec::new();
        let mut new_deref = Vec::new();
        let mut new_bytes = Vec::new();
        let mut new_cmp = Vec::new();
        for (&arg, &param) in target.args.iter().zip(next_params) {
            new_alias.push((param, resolve_with(slow_alias, arg)));
            if let Some(&src_rc) = deref_of.get(&arg) {
                new_deref.push((param, src_rc));
            }
            if let Some(&src_rc) = bytes_of.get(&arg) {
                new_bytes.push((param, src_rc));
            }
            if let Some(&neg) = str_cmp_vals.get(&arg) {
                new_cmp.push((param, neg));
            }
        }
        for (p, v) in new_alias {
            slow_alias.insert(p, v);
        }
        for (p, v) in new_deref {
            deref_of.insert(p, v);
        }
        for (p, v) in new_bytes {
            bytes_of.insert(p, v);
        }
        for (p, v) in new_cmp {
            str_cmp_vals.insert(p, v);
        }
        true
    };

    let follow_pure_gotos = |start: &BlockTarget,
                             base_alias: &HashMap<ValueId, ValueId>|
     -> Option<(RBlockId, Vec<ValueId>)> {
        let mut cur = start;
        let mut aliases = base_alias.clone();
        let mut visited: BTreeSet<RBlockId> = BTreeSet::new();
        for _ in 0..=MAX_FAST_CHAIN {
            let block = &func.blocks[cur.block];
            if !visited.insert(cur.block) || !is_pure_fast_block(cur.block) {
                return Some((
                    cur.block,
                    cur.args
                        .iter()
                        .map(|&a| resolve_with(&aliases, a))
                        .collect(),
                ));
            }
            if let RTerm::Goto(next) = &block.term {
                if cur.args.len() != block.params.len() {
                    return None;
                }
                for (&arg, &param) in cur.args.iter().zip(&block.params) {
                    aliases.insert(param, resolve_with(&aliases, arg));
                }
                cur = next;
            } else {
                return Some((
                    cur.block,
                    cur.args
                        .iter()
                        .map(|&a| resolve_with(&aliases, a))
                        .collect(),
                ));
            }
        }
        Some((
            cur.block,
            cur.args
                .iter()
                .map(|&a| resolve_with(&aliases, a))
                .collect(),
        ))
    };

    let mut cur_slow_bb = false_target.block;
    let mut visited_slow: BTreeSet<RBlockId> = BTreeSet::new();
    for step in 0..MAX_SLOW_CHAIN {
        if !visited_slow.insert(cur_slow_bb) {
            return false;
        }
        if step > 0 && pred_count[cur_slow_bb] != 1 {
            return false;
        }
        let slow_block = &func.blocks[cur_slow_bb];
        for op in &slow_block.plain_ops {
            if !step_slow_op(
                op,
                &mut slow_alias,
                &mut deref_of,
                &mut bytes_of,
                &mut str_cmp_vals,
            ) {
                return false;
            }
        }
        // 3. Check whether this block terminates the shortcut (Form 1a / 1b / 2) or advances to
        //    the next single-predecessor block in the linear chain (`Goto` / `Invoke`).
        match &slow_block.term {
            RTerm::Return(Some(slow_ret)) => {
                let Some(&slow_neg) = str_cmp_vals.get(slow_ret) else {
                    return false;
                };
                return matches_fast_return(!slow_neg);
            }
            RTerm::Goto(slow_next) => {
                if !str_cmp_vals.is_empty()
                    && matches_fast_join(slow_next, &slow_alias, &str_cmp_vals)
                {
                    return true;
                }
                if pred_count[slow_next.block] != 1
                    || !propagate_slow_edge(
                        slow_next,
                        &mut slow_alias,
                        &mut deref_of,
                        &mut bytes_of,
                        &mut str_cmp_vals,
                    )
                {
                    return false;
                }
                cur_slow_bb = slow_next.block;
            }
            RTerm::Invoke { op, normal, .. } => {
                if !step_slow_op(
                    op.as_op(),
                    &mut slow_alias,
                    &mut deref_of,
                    &mut bytes_of,
                    &mut str_cmp_vals,
                ) {
                    return false;
                }
                if pred_count[normal.block] != 1
                    || !propagate_slow_edge(
                        normal,
                        &mut slow_alias,
                        &mut deref_of,
                        &mut bytes_of,
                        &mut str_cmp_vals,
                    )
                {
                    return false;
                }
                cur_slow_bb = normal.block;
            }
            RTerm::Switch {
                scrut: slow_scrut,
                cases: slow_cases,
                default: slow_default,
                ..
            } => {
                let Some(&slow_neg) = str_cmp_vals.get(slow_scrut) else {
                    return false;
                };
                let eq_branch_val = if slow_neg { 0u128 } else { 1u128 };
                let slow_eq_target = slow_cases
                    .iter()
                    .find(|c| c.value == eq_branch_val)
                    .map_or(slow_default, |c| &c.target);
                let direct_match = slow_eq_target.block == true_target.block
                    && slow_eq_target.args.len() == true_target.args.len()
                    && slow_eq_target
                        .args
                        .iter()
                        .zip(&true_target.args)
                        .all(|(&a, &b)| resolve_with(&slow_alias, a) == resolve_with(&alias_of, b));
                if direct_match {
                    return true;
                }
                return matches!(
                    (
                        follow_pure_gotos(slow_eq_target, &slow_alias),
                        follow_pure_gotos(true_target, &alias_of),
                    ),
                    (Some((sb, sargs)), Some((tb, targs))) if sb == tb && sargs == targs
                );
            }
            RTerm::Return(None) | RTerm::Unreachable | RTerm::Throw(_) => return false,
        }
    }
    false
}

/// Returns `true` when raw pointer `start` (pointing to an active `RefCell`/`UnsafeCell<RefCell>`
/// whose peeled pointee is `cell_ty`) flows exclusively through same-pointee pointer copies/casts
/// into immutable `&*ptr` reborrows producing `&cell_ty` (the exact MIR shape of
/// `thread_local!` `__ConstLocalStorage<RefCell<T>>::get`), with zero escapes, writes, derefs,
/// calls, or address observations.
fn raw_cell_ptr_only_reborrows_shared(
    func: &Func,
    types: &TypeTable,
    start: ValueId,
    cell_ty: TypeId,
) -> bool {
    let mut tracked: BTreeSet<ValueId> = BTreeSet::from([start]);
    let mut worklist: Vec<ValueId> = vec![start];
    let mut saw_reborrow = false;
    while let Some(cur) = worklist.pop() {
        if tracked.len() > 16 {
            return false;
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                let mut uses_cur = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        uses_cur = true;
                    }
                });
                if !uses_cur {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if tracked.insert(res) {
                            worklist.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype | CastKind::PtrToPtr | CastKind::PointerCoercion,
                        to,
                        ..
                    } => {
                        let Some((to_pt, true, _)) = ptr_pointee_unpeeled(types, *to) else {
                            return false;
                        };
                        if types.peeled(to_pt) != cell_ty {
                            return false;
                        }
                        let Some(res) = op.result else {
                            return false;
                        };
                        if tracked.insert(res) {
                            worklist.push(res);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    } if *r == cur && matches!(path.as_slice(), [Proj::Deref]) => {
                        let Some(res_ty) = op.result.and_then(|r| func.ty(r)) else {
                            return false;
                        };
                        let Some((pt, false, false)) = ptr_pointee_unpeeled(types, res_ty) else {
                            return false;
                        };
                        if types.peeled(pt) != cell_ty {
                            return false;
                        }
                        saw_reborrow = true;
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
            // Fail closed if any tracked raw pointer is used in any terminator (return, edge arg,
            // switch, throw; `Invoke.op` was already checked by `all_ops()`).
            let term_leaks = match &block.term {
                RTerm::Goto(t) => t.args.contains(&cur),
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    *scrut == cur
                        || cases.iter().any(|c| c.target.args.contains(&cur))
                        || default.args.contains(&cur)
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    normal.args.contains(&cur) || unwind.args.contains(&cur)
                }
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => *v == cur,
                RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => false,
            };
            if term_leaks {
                return false;
            }
        }
    }
    saw_reborrow
}

/// Verifies that every transitive use of `call_op` (`Rc<T>::as_ptr` / `Arc<T>::as_ptr` returning
/// `*const T` for a unique indirect non-ZST `T`) is strictly pointer-identity-only:
/// - `BinaryOp::Eq` / `BinaryOp::Ne` on `*const T`,
/// - `OpKind::NativeMap` direct key (`Has`/`Probe`/`SetInsert`/`Remove`/`Insert`, never map/val),
/// - `OpKind::Call` to a committed `NativeMap` method in `committed_map_bodies` whose receiver map
///   has `obj_id_raw_ptr.is_some()` in `committed_map_proofs` (strictly in key slot `args[1]`).
///
/// Fails closed on any deref, write, offset, ptr-to-int/address exposure, cast, escape (`Return`,
/// `Aggregate`, non-committed call, `Rc::from_raw`/`increment_strong_count`), or mutable cell
/// escape.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive identity-only use-def closure for Rc::as_ptr / Arc::as_ptr across SSA values, immutable refs, local spill cells, and block edges"
)]
fn is_verified_rc_as_ptr_identity_only_use(
    func: &Func,
    interns: &Interns,
    call_op: &Op,
    payload_ty: TypeId,
    committed_map_bodies: &BTreeMap<JsName, NativeBody>,
    committed_map_proofs: &BTreeMap<TypeId, crate::lower::semantic_ops::map::MapProofs>,
) -> bool {
    let Some(start) = call_op.result else {
        return true;
    };
    let types = &interns.types;
    let expected_pointee_peeled = types.peeled(payload_ty);
    let is_same_const_ptr = |ty: TypeId| -> bool {
        matches!(
            types.get(peel_pattern_ty(types, ty)).map(|d| &d.kind),
            Some(TypeKind::RawPointer {
                pointee,
                mutable: false,
            }) if types.peeled(*pointee) == expected_pointee_peeled
        )
    };
    if !func.ty(start).is_some_and(is_same_const_ptr) {
        return false;
    }

    let is_committed_obj_id_map_receiver = |recv_ty: TypeId| -> bool {
        let Some(TypeKind::Reference { pointee, .. }) =
            types.get(peel_pattern_ty(types, recv_ty)).map(|d| &d.kind)
        else {
            return false;
        };
        committed_map_proofs
            .get(pointee)
            .or_else(|| committed_map_proofs.get(&types.peeled(*pointee)))
            .is_some_and(|p| p.obj_id_raw_ptr.is_some())
    };

    let mut worklist: Vec<(ValueId, bool)> = vec![(start, false)];
    let mut visited: BTreeSet<(ValueId, bool)> = BTreeSet::from([(start, false)]);
    let mut checked_cells: BTreeSet<CellId> = BTreeSet::new();

    while let Some((cur, is_ref)) = worklist.pop() {
        if visited.len() > 64 {
            return false;
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                let mut uses_cur = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        uses_cur = true;
                    }
                });
                if !uses_cur {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        ..
                    } => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if visited.insert((res, is_ref)) {
                            worklist.push((res, is_ref));
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    } if !is_ref && *r == cur && path.is_empty() => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if visited.insert((res, true)) {
                            worklist.push((res, true));
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    } if is_ref && *r == cur && matches!(path.as_slice(), [Proj::Deref]) => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if visited.insert((res, true)) {
                            worklist.push((res, true));
                        }
                    }
                    OpKind::Deref(r) if is_ref && *r == cur => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if !func.ty(res).is_some_and(is_same_const_ptr) {
                            return false;
                        }
                        if visited.insert((res, false)) {
                            worklist.push((res, false));
                        }
                    }
                    OpKind::CellStore { cell, v } if !is_ref && *v == cur => {
                        if !checked_cells.insert(*cell) {
                            continue;
                        }
                        // Verify every use of `cell` is non-escaping and only produces
                        // tracked `*const T` loads or immutable `&*const T` borrows.
                        for cblock in &func.blocks {
                            for cop in cblock.all_ops() {
                                match &cop.kind {
                                    OpKind::CellAlloc(c) | OpKind::CellStore { cell: c, .. }
                                        if *c == *cell => {}
                                    OpKind::CellLoad(c) if *c == *cell => {
                                        let Some(res) = cop.result else {
                                            return false;
                                        };
                                        if visited.insert((res, false)) {
                                            worklist.push((res, false));
                                        }
                                    }
                                    OpKind::BorrowView {
                                        root: Root::Cell(c),
                                        path,
                                        mutable: false,
                                    } if *c == *cell && path.is_empty() => {
                                        let Some(res) = cop.result else {
                                            return false;
                                        };
                                        if visited.insert((res, true)) {
                                            worklist.push((res, true));
                                        }
                                    }
                                    OpKind::Drop {
                                        root: Root::Cell(c),
                                        glue: DropGlue::None,
                                        ..
                                    } if *c == *cell => {}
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
                                    } if *c == *cell => return false,
                                    OpKind::Const(_)
                                    | OpKind::Copy(_)
                                    | OpKind::Move(_)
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
                                    | OpKind::VtableEq { .. } => {}
                                }
                            }
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        ty,
                        ..
                    } if !is_ref && is_same_const_ptr(*ty) => {}
                    OpKind::NativeMap(nm) if !is_ref => {
                        let (map, key, extra_val) = match &nm.action {
                            NativeMapAction::Has { map, key }
                            | NativeMapAction::Probe { map, key }
                            | NativeMapAction::SetInsert { map, key }
                            | NativeMapAction::Remove { map, key } => (*map, key, None),
                            NativeMapAction::Insert { map, key, val } => (*map, key, Some(*val)),
                            NativeMapAction::New
                            | NativeMapAction::WithCapacity { .. }
                            | NativeMapAction::Len { .. }
                            | NativeMapAction::IsEmpty { .. }
                            | NativeMapAction::SlotIsHit { .. }
                            | NativeMapAction::SlotReadVal { .. }
                            | NativeMapAction::SlotReadRef { .. }
                            | NativeMapAction::SlotWriteVal { .. }
                            | NativeMapAction::Tier1Field { .. }
                            | NativeMapAction::Clear { .. }
                            | NativeMapAction::Reserve { .. } => return false,
                        };
                        if map == cur
                            || extra_val == Some(cur)
                            || !matches!(
                                key,
                                NativeMapKey::Direct { val, is_bool: false } if *val == cur
                            )
                        {
                            return false;
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } if args.len() >= 2
                        && args[0] != cur
                        && args[1] == cur
                        && !args[2..].contains(&cur)
                        && interns
                            .str(*link_name)
                            .is_some_and(|s| committed_map_bodies.contains_key(s))
                        && func
                            .ty(args[0])
                            .is_some_and(is_committed_obj_id_map_receiver) => {}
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
                    | OpKind::VtableEq { .. } => return false,
                }
            }

            // Propagate across CFG block-param edges; fail closed on Return/Throw/Switch scrut.
            let mut push_target = |target: &BlockTarget| -> bool {
                let params = &func.blocks[target.block].params;
                for (i, &arg) in target.args.iter().enumerate() {
                    if arg == cur {
                        let Some(&p) = params.get(i) else {
                            return false;
                        };
                        if visited.insert((p, is_ref)) {
                            worklist.push((p, is_ref));
                        }
                    }
                }
                true
            };
            match &block.term {
                RTerm::Goto(t) => {
                    if !push_target(t) {
                        return false;
                    }
                }
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    if *scrut == cur {
                        return false;
                    }
                    for c in cases {
                        if !push_target(&c.target) {
                            return false;
                        }
                    }
                    if !push_target(default) {
                        return false;
                    }
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    // `Invoke.op` was already audited in `block.all_ops()` above.
                    if !push_target(normal) || !push_target(unwind) {
                        return false;
                    }
                }
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) if *v == cur => return false,
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
            }
        }
    }
    true
}
fn collect_guard_result_discriminants(
    func: &Func,
    types: &TypeTable,
    view: ActivePlanView<'_>,
) -> HashMap<ValueId, (ValueId, TypeId)> {
    let mut discr_of_guard_result: HashMap<ValueId, (ValueId, TypeId)> = HashMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Discriminant(base) => {
                    if let (Some(res), Some(base_ty)) = (op.result, func.ty(*base)) {
                        if let GuardValClass::GuardResult(cell_ty) =
                            classify_guard_ty(types, base_ty, view.active_cell, view.discovery)
                        {
                            discr_of_guard_result.insert(res, (*base, cell_ty));
                        }
                    }
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if let (Some(res), Some(&info)) = (op.result, discr_of_guard_result.get(src)) {
                        discr_of_guard_result.insert(res, info);
                    }
                }
                OpKind::Const(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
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
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    discr_of_guard_result
}
