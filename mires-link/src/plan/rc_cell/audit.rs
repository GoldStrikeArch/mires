//! Reachability, closed-world vtable indexing, interprocedural borrow-effect propagation,
//! per-function structural/guard-escape auditing, and forward CFG borrow-overlap verification.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use mires_jir_ssa::repr::{
    BlockTarget, CellId, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
    VerifiedFunc,
};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, CastKind, ConstTree, DefinitionId, DropGlue, VtableMethod,
};
use mires_object::jir::types::{AdtKind, RepresentationCandidate, TypeId, TypeKind, TypeTable};
use mires_object::object::ItemKind;

use crate::analysis::graph::{Lattice, Worklist, WorklistSolver};
use crate::analysis::intrinsic::{IntrinsicId, MemEffect};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::plan::native_types::{NativeBody, ReprCx};
use crate::ptr_key::TypeTableKey;

use super::discover::{deref_peeled, deref_unpeeled, Discovery};
use super::CellOpKind;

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

/// Borrowed view of the active `rcfree` / `cell_form` candidate sets for one fixpoint iteration.
#[derive(Clone, Copy)]
pub(super) struct ActivePlanView<'a> {
    pub(super) discovery: &'a Discovery,
    pub(super) active_rc: &'a BTreeSet<TypeId>,
    pub(super) active_cell: &'a BTreeSet<TypeId>,
}

/// Accumulated `Rc`/`Arc` and cell disqualifications collected during one audit iteration.
#[derive(Default)]
pub(super) struct AuditDisqualifications {
    pub(super) rc: BTreeSet<TypeId>,
    pub(super) cell: BTreeSet<TypeId>,
}

/// Shared read-only tables and active candidate state for reachability, vtable indexing, and
/// interprocedural borrow-effect computation.
pub(super) struct ReachabilityCx<'a, F> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) cx: &'a ReprCx<'a>,
    pub(super) existing_bodies: &'a BTreeMap<JsName, NativeBody>,
    pub(super) existing_ssa_bodies: &'a BTreeMap<JsName, VerifiedFunc<PreAbi>>,
    pub(super) view: ActivePlanView<'a>,
    pub(super) cell_drop_is_noop: &'a BTreeSet<TypeId>,
}

impl<F: Borrow<Func>> ReachabilityCx<'_, F> {
    fn enqueue_live_non_dead_hook(
        &self,
        target_str: &str,
        seen: &mut BTreeSet<JsName>,
        queue: &mut VecDeque<JsName>,
    ) {
        if let Some(target) = self.live.get(target_str) {
            if self.table.get(target).is_some_and(|callee| {
                crate::analysis::heap::is_dead_native_hook_item(self.cx.heap, callee)
            }) {
                return;
            }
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
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => interns.str(target.link_name),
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
                    | OpKind::VtableEq { .. } => None,
                };
                if let Some(target_str) = direct_name {
                    self.enqueue_live_non_dead_hook(target_str, seen, queue);
                }
            }
        }
    }

    fn collect_func_reach_edges<'b>(
        func: &Func,
        interns: &'b Interns,
    ) -> (Vec<&'b str>, Vec<&'b str>) {
        let mut dead_fallbacks: Vec<&'b str> = Vec::new();
        let mut direct_targets: Vec<&'b str> = Vec::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Intrinsic {
                        name: iname,
                        fallback: Some(d),
                        ..
                    } if interns.str(*iname).is_some_and(
                        mires_object::jir::semantic::intrinsic_never_uses_fallback,
                    ) =>
                    {
                        if let Some(s) = interns.str(d.link_name) {
                            dead_fallbacks.push(s);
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
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => {
                        if let Some(s) = interns.str(target.link_name) {
                            direct_targets.push(s);
                        }
                    }
                    OpKind::Intrinsic { .. }
                    | OpKind::Call { .. }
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
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
        }
        if !dead_fallbacks.is_empty() {
            let mut live_in_func: BTreeSet<&'b str> = direct_targets.iter().copied().collect();
            for block in &func.blocks {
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
                        | OpKind::NativeMap(_) => {}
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

            let (dead_fallbacks, direct_targets) =
                if let (Some(Ok(func)), Some(interns)) = (funcs.get(&name), item.jir.interns()) {
                    Self::collect_func_reach_edges(func.borrow(), interns)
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
}

/// Per-iteration monotone memo over `(TypeTableKey, TypeId)` preventing repeated full ADT/enum
/// graph walks across ops and functions in large recursive AST crates.
#[derive(Default)]
pub(super) struct RcCellTypeMemo<'a> {
    mentioned: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    sig_guards: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
}

impl<'a> RcCellTypeMemo<'a> {
    /// Walks every type reachable from `root_ty` (including references, pointers, ADTs, and ADT
    /// type args) and records any active `Rc`/`Arc`, cell, or guard `TypeId` encountered.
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
            // Check UNPEELED `ty` for guards/results/errors so `&RwLock<T>` (the peeled type of
            // `RwLockReadGuard`) is never confused with a guard.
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

    pub(super) fn collect_sig_guards(
        &mut self,
        types: &'a TypeTable,
        root_ty: TypeId,
        view: ActivePlanView<'_>,
        allow_top_guard_err_ref: bool,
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
        let visited = self.sig_guards.entry(TypeTableKey::of(types)).or_default();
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
}

/// Type-directed audit of a materialized `ConstTree`: only disqualifies active `Rc`/cell/guard
/// types that are actually populated in `tree` (so uninitialized `MaybeUninit<RwLock<T>>` /
/// `OnceLock::new()` with `ConstTree::Unit` or `Option::<Rc<T>>::None` with empty variant fields
/// do not falsely disqualify the wrapped type).
pub(super) fn audit_const_tree<'a>(
    tree: &ConstTree,
    root_ty: TypeId,
    interns: &'a Interns,
    reachable: &BTreeSet<JsName>,
    view: ActivePlanView<'_>,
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
                continue;
            }
            ConstTree::Global { target, .. } => {
                // Function pointers (`LocalKey<RefCell<T>>` init fns, `FnDef` items) and
                // references to already-audited statics do not materialize a cell/Rc here;
                // the referenced function or static item is audited independently.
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
                let peeled = types.peeled(ty);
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
                // Check unpeeled `ty` first so transparent single-field structs (e.g.
                // `LocalKey<RefCell<T>> { inner: fn() }`) match their struct fields rather than
                // their peeled inner type.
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
                ) = types.get(types.peeled(ty)).map(|d| &d.kind)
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

fn unwrap_maybe_uninit(types: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..4 {
        ty = types.peeled(ty);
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
    types.peeled(ty)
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
/// wrapper (`NonNull<T>`, `Unique<T>`, `Box<T>`), or niche `Option<NonNull<T>>` / `Option<&T>`.
fn ptr_or_niche_option_elem(types: &TypeTable, ty: TypeId) -> Option<(TypeId, bool)> {
    let p = types.peeled(ty);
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
                    (Some(f), None) => match types.get(types.peeled(f.ty)).map(|d| &d.kind) {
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
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    false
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
                            RCallee::Foreign { symbol, .. } => matches!(
                                interns.str(*symbol),
                                Some("__rust_dealloc" | "__rust_realloc")
                            ),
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
        if ea == eb || (a_raw && b_raw && same_struct_up_to_maybe_uninit(types, ea, eb)) {
            if active_rc.contains(&ea)
                || active_rc.contains(&eb)
                || discovery.guard_to_cell.contains_key(&ea)
                || discovery.guard_result_to_cell.contains_key(&ea)
                || discovery.guard_err_to_cell.contains_key(&ea)
            {
                return false;
            }
            // Reject `&Cell<T> -> *const Cell<T>` reference-to-raw transmute; allow
            // raw-pointer / `NonNull` / `Box` / `Option<NonNull>` casts on the same type.
            if active_cell.contains(&ea) && (!a_raw || !b_raw) {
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
            && !discovery.guard_to_cell.contains_key(&ea)
            && !discovery.guard_result_to_cell.contains_key(&ea)
            && !discovery.guard_err_to_cell.contains_key(&ea)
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
                && !discovery.guard_to_cell.contains_key(&ea)
                && !discovery.guard_result_to_cell.contains_key(&ea)
                && !discovery.guard_err_to_cell.contains_key(&ea)
                && (alloc_non_zeroed || u8_ptr_only_flows_to_dealloc(func, interns, op_result))
            {
                return true;
            }
            if alloc_non_zeroed
                && types.byte_element(ea)
                && !types.byte_element(eb)
                && !active_rc.contains(&eb)
                && !discovery.guard_to_cell.contains_key(&eb)
                && !discovery.guard_result_to_cell.contains_key(&eb)
                && !discovery.guard_err_to_cell.contains_key(&eb)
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
            types.get(types.peeled(to)).map(|d| &d.kind),
            Some(TypeKind::Integer { signed: false, .. })
        )
        && ptr_or_niche_option_elem(types, from).is_some_and(|(ea, is_raw)| {
            is_raw
                && !active_rc.contains(&ea)
                && !discovery.guard_to_cell.contains_key(&ea)
                && !discovery.guard_result_to_cell.contains_key(&ea)
                && !discovery.guard_err_to_cell.contains_key(&ea)
        })
    {
        return true;
    }
    // 4. Dangling alignment pointer (`NonNull::dangling::<Container>()`:
    //    `transmute::<NonZero<usize> | Alignment, NonNull<Container>>` for empty `Vec`/`RawVec`).
    //    Never allowed directly on an active `Rc`/cell/guard type.
    if *kind == CastKind::Transmute
        && types.get(types.peeled(from)).is_some_and(|d| {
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
                && !discovery.guard_to_cell.contains_key(&eb)
                && !discovery.guard_result_to_cell.contains_key(&eb)
                && !discovery.guard_err_to_cell.contains_key(&eb)
        })
    {
        return true;
    }
    // 5. By-value `MaybeUninit<T> <-> T` / `ManuallyDrop<T> <-> T` transmute (`assume_init`).
    if *kind == CastKind::Transmute
        && unwrap_maybe_uninit(types, from) == unwrap_maybe_uninit(types, to)
    {
        return true;
    }
    false
}

fn is_array_to_slice_coercion(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let ptr_pointee = |ty: TypeId| {
        if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } =
            types.get(ty)?.kind
        {
            Some(pointee)
        } else {
            None
        }
    };
    let (Some(from_p), Some(to_p)) = (ptr_pointee(from), ptr_pointee(to)) else {
        return false;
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GuardValClass {
    None,
    Guard(TypeId),
    GuardRef(TypeId),
    GuardResult(TypeId),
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
    if let Some(&owner) = discovery.guard_err_to_cell.get(&ty) {
        if active_cell.contains(&owner) {
            return GuardValClass::GuardErr(owner);
        }
    }
    if let Some(TypeKind::Reference { pointee, .. }) = types.get(ty).map(|d| &d.kind) {
        if let Some(&owner) = discovery.guard_to_cell.get(pointee) {
            if active_cell.contains(&owner) {
                return GuardValClass::GuardRef(owner);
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
    let peeled = types.peeled(cur_ty);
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

fn audit_place_path(
    types: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    view: ActivePlanView<'_>,
    disq: &mut AuditDisqualifications,
) -> Option<TypeId> {
    let discovery = view.discovery;
    let active_rc = view.active_rc;
    let active_cell = view.active_cell;
    let mut cur = root_ty;
    for proj in path {
        if matches!(proj, Proj::Field { .. }) {
            // Check UNPEELED `cur`: accessing `.0` on a user newtype `struct R(Rc<T>)` does not
            // read `Rc<T>`'s private fields.
            if active_rc.contains(&cur) {
                disq.rc.insert(cur);
            }
            if active_cell.contains(&cur) {
                disq.cell.insert(cur);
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
    One(GuardToken),
    Ambiguous,
}

#[derive(Clone, Default, Eq, PartialEq)]
struct GuardFlowState {
    active: BTreeSet<GuardToken>,
    roots: BTreeMap<GuardLoc, RootTokenState>,
}

impl GuardFlowState {
    fn join_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for &tok in &other.active {
            if self.active.insert(tok) {
                changed = true;
            }
        }
        for (&loc, &st) in &other.roots {
            match self.roots.get_mut(&loc) {
                None => {
                    self.roots.insert(loc, st);
                    changed = true;
                }
                Some(cur) => {
                    let merged = match (*cur, st) {
                        (RootTokenState::One(a), RootTokenState::One(b)) if a == b => {
                            RootTokenState::One(a)
                        }
                        _ => RootTokenState::Ambiguous,
                    };
                    if *cur != merged {
                        *cur = merged;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    fn map_edge(&self, target_params: &[ValueId], args: &[ValueId]) -> Self {
        let mut out = self.clone();
        for (&param, &arg) in target_params.iter().zip(args.iter()) {
            let dst = GuardLoc::Value(param);
            if let Some(&st) = self.roots.get(&GuardLoc::Value(arg)) {
                out.roots.insert(dst, st);
            } else {
                out.roots.remove(&dst);
            }
        }
        out
    }
}

/// Reachable vtable index for resolving `RCallee::Virtual { slot, receiver }` during `cell_form`
/// interprocedural effect propagation and borrow-overlap checking. Fails closed to `None`
/// (opaque) whenever the closed-world vtable set for a principal cannot be proven complete.
#[derive(Default)]
pub(super) struct CellVtableIndex {
    world_opaque: bool,
    by_principal: BTreeMap<DefinitionId, Vec<JsName>>,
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
                out.insert(*p);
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
    pub(super) fn build_vtable_index(&self, reachable: &BTreeSet<JsName>) -> CellVtableIndex {
        let table = self.table;
        let funcs = self.funcs;
        let heap = self.cx.heap;
        let existing_bodies = self.existing_bodies;
        let existing_ssa_bodies = self.existing_ssa_bodies;
        let discovery = self.view.discovery;
        let active_rc = self.view.active_rc;
        let active_cell = self.view.active_cell;
        let mut idx = CellVtableIndex::default();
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
                if let Some(principal) = vt.trait_ref {
                    idx.by_principal
                        .entry(principal)
                        .or_default()
                        .push(name.clone());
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
                idx.world_opaque = true;
                return idx;
            };
            let types = &interns.types;
            for block in &func.blocks {
                for op in block.all_ops() {
                    if let OpKind::Cast { kind, from, to, .. } = &op.kind {
                        match kind {
                            CastKind::DynUpcast { slot: None } => {
                                match (
                                    extract_sole_dyn_principal(types, *from),
                                    extract_sole_dyn_principal(types, *to),
                                ) {
                                    (Some(from_p), Some(to_p)) if from_p != to_p => {
                                        idx.primary_subtraits
                                            .entry(to_p)
                                            .or_default()
                                            .insert(from_p);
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
                            }
                            CastKind::Transmute | CastKind::PtrToPtr => {
                                collect_dyn_principals_in_ty(
                                    types,
                                    *to,
                                    &mut idx.opaque_principals,
                                );
                            }
                            // Secondary supertrait upcasts (`DynUpcast { slot: Some(_) }`) extract
                            // an explicit `VtableMethod::TraitVPtr` verified reachable above;
                            // scalar/coercion/provenance casts cannot forge a trait-object vtable.
                            CastKind::DynUpcast { slot: Some(_) }
                            | CastKind::PointerCoercion
                            | CastKind::Subtype
                            | CastKind::IntToInt
                            | CastKind::FloatToInt
                            | CastKind::FloatToFloat
                            | CastKind::IntToFloat
                            | CastKind::PointerExposeProvenance
                            | CastKind::PointerWithExposedProvenance
                            | CastKind::FnPtrToPtr => {}
                        }
                    }
                }
            }
        }
        idx
    }
}

impl CellVtableIndex {
    /// Resolves `RCallee::Virtual { slot, receiver }` to the complete set of reachable target
    /// method link names across all live vtables implementing `receiver`'s principal trait (and
    /// any transitive primary-supertrait upcast subtraits). Returns `None` if opaque.
    fn resolve_targets<'a>(
        &self,
        table: &'a BTreeMap<JsName, LinkItem>,
        caller_types: &TypeTable,
        slot: u32,
        receiver: TypeId,
    ) -> Option<Vec<&'a str>> {
        if self.world_opaque {
            return None;
        }
        let TypeKind::Dynamic {
            principal: Some(principal),
            ..
        } = caller_types.get(receiver)?.kind
        else {
            return None;
        };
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
        let mut targets: Vec<&'a str> = Vec::new();
        for p in principals {
            let Some(vt_names) = self.by_principal.get(&p) else {
                continue;
            };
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
        }
        Some(targets)
    }
}

#[derive(Default)]
pub(super) struct CallEffects {
    shared: BTreeMap<JsName, BTreeSet<TypeId>>,
    exclusive: BTreeMap<JsName, BTreeSet<TypeId>>,
    opaque: BTreeSet<JsName>,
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
        | IntrinsicId::FloatOp(_) => true,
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
        | IntrinsicId::SliceGetUnchecked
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
        | IntrinsicId::IsValStaticallyKnown
        | IntrinsicId::UbChecks
        | IntrinsicId::ContractChecks
        | IntrinsicId::OverflowChecks
        | IntrinsicId::CatchUnwind
        | IntrinsicId::ConstEvalSelect
        | IntrinsicId::VariantCount => matches!(id.mem_effect(), MemEffect::Pure),
    }
}

fn is_default_alloc_foreign_symbol(default_allocator: bool, symbol: Option<&str>) -> bool {
    default_allocator
        && matches!(
            symbol,
            Some("__rust_alloc" | "__rust_alloc_zeroed" | "__rust_realloc" | "__rust_dealloc")
        )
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
    shared: BTreeSet<TypeId>,
    exclusive: BTreeSet<TypeId>,
}

impl FnBorrowEffect {
    fn is_non_bottom(&self) -> bool {
        self.opaque || !self.shared.is_empty() || !self.exclusive.is_empty()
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
    vtable_idx: &'a CellVtableIndex,
    name_to_idx: HashMap<&'a str, EffectFnIdx>,
    callees: IndexVec<EffectFnIdx, Vec<EffectFnIdx>>,
    rev_callers: IndexVec<EffectFnIdx, Vec<EffectFnIdx>>,
    initial: IndexVec<EffectFnIdx, FnBorrowEffect>,
}

impl<F: Borrow<Func>> CallEffectGraphBuilder<'_, F> {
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

    fn scan_func_ops(&mut self, idx: EffectFnIdx, func: &Func, interns: &Interns) -> bool {
        let heap = self.reach.cx.heap;
        let table = self.reach.table;
        let mut is_opaque = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Call { callee, .. } => match callee {
                        RCallee::Direct { link_name, .. } => {
                            let Some(s) = interns.str(*link_name) else {
                                is_opaque = true;
                                continue;
                            };
                            if let Some(&target_idx) = self.name_to_idx.get(s) {
                                self.add_edge(idx, target_idx);
                            } else if !table.get(s).is_some_and(|callee_item| {
                                crate::analysis::heap::is_dead_native_hook_item(heap, callee_item)
                            }) {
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
                        RCallee::Runtime { .. } | RCallee::Nop => {}
                        RCallee::Foreign { symbol, .. }
                            if is_default_alloc_foreign_symbol(
                                self.default_allocator,
                                interns.str(*symbol),
                            ) => {}
                        RCallee::Indirect { .. } | RCallee::Foreign { .. } => {
                            is_opaque = true;
                        }
                    },
                    OpKind::Drop { glue, .. } => match glue {
                        DropGlue::None => {}
                        DropGlue::Direct(d) => {
                            let Some(s) = interns.str(d.link_name) else {
                                is_opaque = true;
                                continue;
                            };
                            if let Some(&target_idx) = self.name_to_idx.get(s) {
                                self.add_edge(idx, target_idx);
                            } else {
                                is_opaque = true;
                            }
                        }
                        DropGlue::Dynamic => {
                            is_opaque = true;
                        }
                    },
                    OpKind::Host { .. } => {
                        is_opaque = true;
                    }
                    OpKind::Intrinsic {
                        name: iname,
                        fallback,
                        ..
                    } => {
                        let iname_str = interns.str(*iname).unwrap_or("");
                        if is_pure_non_borrowing_intrinsic(iname_str) {
                            continue;
                        }
                        if let Some(d) = fallback {
                            if let Some(&target_idx) = interns
                                .str(d.link_name)
                                .and_then(|s| self.name_to_idx.get(s))
                            {
                                self.add_edge(idx, target_idx);
                                continue;
                            }
                        }
                        is_opaque = true;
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
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
        }
        is_opaque
    }

    fn scan_item(&mut self, idx: EffectFnIdx, name: &JsName) {
        let view = self.reach.view;
        let discovery = view.discovery;
        if let Some(info) = discovery.supported_rc_items.get(name) {
            if view.active_rc.contains(&info.rc_ty) {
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
            for ident in crate::analysis::reach::native_body_idents(native) {
                if let Some(&target_idx) = self.name_to_idx.get(ident.as_str()) {
                    self.add_edge(idx, target_idx);
                }
            }
            return;
        }
        let Some(item) = self.reach.table.get(name) else {
            self.initial[idx].opaque = true;
            return;
        };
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
                self.initial[idx].opaque = true;
            }
            return;
        };
        let Some(interns) = item.jir.interns() else {
            self.initial[idx].opaque = true;
            return;
        };
        if self.scan_func_ops(idx, func, interns) {
            self.initial[idx].opaque = true;
        }
    }
}

impl<F: Borrow<Func>> ReachabilityCx<'_, F> {
    pub(super) fn compute_call_effects(
        &self,
        reachable: &BTreeSet<JsName>,
        default_allocator: bool,
        vtable_idx: &CellVtableIndex,
    ) -> CallEffects {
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
            vtable_idx,
            name_to_idx,
            callees: IndexVec::from_elem(Vec::new(), n),
            rev_callers: IndexVec::from_elem(Vec::new(), n),
            initial: IndexVec::from_elem(FnBorrowEffect::bottom(), n),
        };
        for (i, &name) in names.iter().enumerate() {
            builder.scan_item(EffectFnIdx::new(i), name);
        }

        let CallEffectGraphBuilder {
            callees,
            rev_callers,
            initial,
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

        let mut effects = CallEffects::default();
        for (idx, eff) in solver.into_states().into_iter().enumerate() {
            let name = names[idx];
            if eff.opaque {
                effects.opaque.insert(name.clone());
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
}

/// Immutable per-iteration audit context shared by every [`RcCellAuditor`] and
/// [`GuardOverlapChecker`].
pub(super) struct RcCellAuditCx<'a> {
    pub(super) default_allocator: bool,
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) reachable: &'a BTreeSet<JsName>,
    pub(super) heap: &'a crate::analysis::heap::HeapPlan,
    pub(super) view: ActivePlanView<'a>,
    pub(super) effects: &'a CallEffects,
    pub(super) vtable_idx: &'a CellVtableIndex,
    pub(super) explain: bool,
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
            | GuardValClass::GuardRef(c)
            | GuardValClass::GuardResult(c)
            | GuardValClass::GuardErr(c)
            | GuardValClass::GuardErrRef(c) => {
                self.disq.cell.insert(c);
            }
            GuardValClass::None => {}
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
        // 1. Signature guard non-escape.
        self.audit_signature_guards();

        // 2. Structural & guard-escape audit over every op and terminator.
        let func = self.func;
        for block in &func.blocks {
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
    /// wrappers may never cross ordinary function boundaries (except `&PoisonError<G>` /
    /// `&TryLockError<G>` parameters such as `Debug::fmt`).
    fn audit_signature_guards(&mut self) {
        if !self.check_guards() {
            return;
        }
        let b = self.disq.cell.len();
        let types = self.types();
        let view = self.cx.view;
        for &arg_ty in &self.func.sig.arguments {
            self.type_memo
                .collect_sig_guards(types, arg_ty, view, true, &mut self.disq.cell);
        }
        self.type_memo.collect_sig_guards(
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
                self.disq_any_guard(self.val_guard(*v));
            }
            OpKind::Aggregate { ty, fields, .. } => self.audit_aggregate(*ty, fields),
            OpKind::Deref(v) => self.audit_deref(*v),
            OpKind::Repeat { v, .. }
            | OpKind::Unary { v, .. }
            | OpKind::VtableEq { fat: v, .. }
            | OpKind::SpillWrite { v, .. } => {
                self.disq_any_guard(self.val_guard(*v));
            }
            OpKind::StoreThrough { ptr, v } => {
                self.disq_any_guard(self.val_guard(*ptr));
                self.disq_any_guard(self.val_guard(*v));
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
            OpKind::CellStore { cell, v } => self.audit_cell_store(*cell, *v),
            OpKind::BorrowView { root, path, .. } => self.audit_borrow_view(root, path),
            OpKind::RawView { root, path, .. } => self.audit_raw_view(root, path),
            OpKind::Cast { kind, v, from, to } => self.audit_cast(op, kind, *v, *from, *to),
            OpKind::Call { callee, args, .. } => self.audit_call(op, callee, args),
            OpKind::Intrinsic {
                name: iname,
                types: itypes,
                args,
                ..
            } => self.audit_intrinsic(op, *iname, itypes, args),
            OpKind::Host { args, .. } => self.audit_host(op, args),
            OpKind::Drop { root, path, glue } => self.audit_drop(root, path, glue),
            OpKind::Assert { cond, .. } => self.disq_any_guard(self.val_guard(*cond)),
        }
    }

    fn audit_field(&mut self, base: ValueId, variant: Option<u32>, field: u32) {
        self.disq_direct_base_ty(base);
        match self.val_guard(base) {
            GuardValClass::GuardResult(c) => {
                if !matches!((variant, field), (Some(0 | 1), 0)) {
                    self.disq.cell.insert(c);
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
            | GuardValClass::GuardRef(c)
            | GuardValClass::GuardErrRef(c) => {
                self.disq.cell.insert(c);
            }
            GuardValClass::None => {}
        }
    }

    fn audit_discriminant(&mut self, base: ValueId) {
        self.disq_direct_base_ty(base);
        match self.val_guard(base) {
            GuardValClass::GuardResult(_) | GuardValClass::GuardErr(_) => {}
            GuardValClass::Guard(c)
            | GuardValClass::GuardRef(c)
            | GuardValClass::GuardErrRef(c) => {
                self.disq.cell.insert(c);
            }
            GuardValClass::None => {}
        }
    }

    fn audit_aggregate(&mut self, ty: TypeId, fields: &[ValueId]) {
        // Constructing `Rc`/`Arc`/cell/guard/lock-result/lock-err directly via an `Aggregate`
        // outside supported ops produces a baseline representation and must disqualify it.
        let view = self.cx.view;
        if view.active_rc.contains(&ty) {
            self.disq.rc.insert(ty);
        }
        if view.active_cell.contains(&ty) {
            self.disq.cell.insert(ty);
        }
        for map in [
            &view.discovery.guard_to_cell,
            &view.discovery.guard_result_to_cell,
            &view.discovery.guard_err_to_cell,
        ] {
            if let Some(&owner) = map.get(&ty) {
                if view.active_cell.contains(&owner) {
                    self.disq.cell.insert(owner);
                }
            }
        }
        for &f in fields {
            self.disq_any_guard(self.val_guard(f));
        }
    }

    fn audit_deref(&mut self, v: ValueId) {
        match self.val_guard(v) {
            // `<TryLockError<G> as Debug>::fmt` derefs `&TryLockError<G>` to read its discriminant.
            GuardValClass::GuardErrRef(_) | GuardValClass::None => {}
            GuardValClass::Guard(c)
            | GuardValClass::GuardRef(c)
            | GuardValClass::GuardResult(c)
            | GuardValClass::GuardErr(c) => {
                self.disq.cell.insert(c);
            }
        }
    }

    fn audit_cell_store(&mut self, cell: CellId, v: ValueId) {
        match (self.cell_guard(cell), self.val_guard(v)) {
            (GuardValClass::Guard(c1), GuardValClass::Guard(c2)) if c1 == c2 => {}
            (GuardValClass::GuardResult(c1), GuardValClass::GuardResult(c2)) if c1 == c2 => {}
            (GuardValClass::GuardErr(c1), GuardValClass::GuardErr(c2)) if c1 == c2 => {}
            (GuardValClass::None, GuardValClass::None) => {}
            (g1, g2) => {
                self.disq_any_guard(g1);
                self.disq_any_guard(g2);
            }
        }
    }

    fn audit_borrow_view(&mut self, root: &Root, path: &[Proj]) {
        let Some(rty) = root_ty_of(self.func, root) else {
            return;
        };
        let _ = audit_place_path(self.types(), rty, path, self.cx.view, self.disq);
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
            GuardValClass::GuardRef(c) => {
                if !(path.is_empty() || matches!(path, [Proj::Deref])) {
                    self.disq.cell.insert(c);
                }
            }
            GuardValClass::GuardResult(c) => {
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

    fn audit_raw_view(&mut self, root: &Root, path: &[Proj]) {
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
            for map in [
                &view.discovery.guard_to_cell,
                &view.discovery.guard_result_to_cell,
                &view.discovery.guard_err_to_cell,
            ] {
                if let Some(&owner) = map.get(&ft) {
                    if view.active_cell.contains(&owner) {
                        self.disq.cell.insert(owner);
                    }
                }
            }
            // Taking a raw pointer directly to a cell (e.g. `as_ptr` or layout-offset observation)
            // disqualifies it.
            let fp = types.peeled(ft);
            if view.active_cell.contains(&fp) {
                self.disq.cell.insert(fp);
            }
        }
    }

    fn audit_cast(&mut self, op: &Op, kind: &CastKind, v: ValueId, from: TypeId, to: TypeId) {
        let types = self.types();
        let view = self.cx.view;
        let allow_guard_err_unsize = *kind == CastKind::PointerCoercion
            && matches!(self.val_guard(v), GuardValClass::GuardErrRef(_))
            && is_safe_ref_to_dyn_coercion(types, from, to);
        if !allow_guard_err_unsize {
            self.disq_any_guard(self.val_guard(v));
        }
        match kind {
            CastKind::Subtype
            | CastKind::IntToInt
            | CastKind::FloatToInt
            | CastKind::FloatToFloat
            | CastKind::IntToFloat => {}
            CastKind::PointerCoercion => {
                let safe_ref_dyn = is_safe_ref_to_dyn_coercion(types, from, to);
                if is_array_to_slice_coercion(types, from, to)
                    || is_same_pointee_mut_to_const_coercion(types, from, to)
                    || is_fn_item_to_fn_ptr_coercion(types, from, to)
                {
                    // Preserves element/pointee types identically (no `CoerceUnsized` type change
                    // on any nested `RefCell`/`Mutex`/`RwLock`).
                } else if safe_ref_dyn {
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
                            if let Some(&owner) = view.discovery.guard_to_cell.get(&check_ty) {
                                if view.active_cell.contains(&owner) {
                                    self.disq.cell.insert(owner);
                                }
                            }
                            if let Some(&owner) = view.discovery.guard_result_to_cell.get(&check_ty)
                            {
                                if view.active_cell.contains(&owner) {
                                    self.disq.cell.insert(owner);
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
                ) {
                    self.type_memo
                        .collect_mentioned_targets(types, from, view, self.disq);
                    self.type_memo
                        .collect_mentioned_targets(types, to, view, self.disq);
                }
            }
        }
    }

    fn audit_call(&mut self, op: &Op, callee: &RCallee, args: &[ValueId]) {
        let view = self.cx.view;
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
                GuardValClass::Guard(c) | GuardValClass::GuardResult(c) => {
                    self.disq.cell.insert(c);
                }
                GuardValClass::GuardRef(c) => {
                    let ok = idx == 0
                        && cell_info.is_some_and(|info| {
                            info.cell_ty == c
                                && matches!(
                                    info.op,
                                    CellOpKind::RefDeref
                                        | CellOpKind::RefMutDeref
                                        | CellOpKind::RefMutDerefMut
                                        | CellOpKind::GuardDropGlue
                                )
                        });
                    if !ok {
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
                GuardValClass::GuardRef(c)
                | GuardValClass::GuardErr(c)
                | GuardValClass::GuardErrRef(c) => {
                    self.disq.cell.insert(c);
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
            | IntrinsicId::Forget => true,
            // Fail closed on transmutes, byte comparisons/writes, volatile/atomic ops,
            // pointer-metadata/mask/aggregate ops, and arbitrary callbacks.
            IntrinsicId::SubPtr
            | IntrinsicId::Transmute
            | IntrinsicId::TransmuteUnchecked
            | IntrinsicId::PtrGuaranteedCmp
            | IntrinsicId::PtrMetadata
            | IntrinsicId::PtrMask
            | IntrinsicId::AggregateRawPtr
            | IntrinsicId::SliceGetUnchecked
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

    fn audit_host(&mut self, op: &Op, args: &[ValueId]) {
        let types = self.types();
        let view = self.cx.view;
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
        let _ = audit_place_path(types, rty, path, view, self.disq);
        let is_cell_drop = |cell_ty: TypeId, expected: CellOpKind| {
            matches!(glue, DropGlue::Direct(d) if self
                .interns
                .str(d.link_name)
                .and_then(|s| view.discovery.supported_cell_items.get(s))
                .is_some_and(|info| info.cell_ty == cell_ty && info.op == expected))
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
            GuardValClass::GuardRef(c) | GuardValClass::GuardErrRef(c) => {
                self.disq.cell.insert(c);
            }
            GuardValClass::None => {}
        }
    }

    fn audit_term(&mut self, term: &RTerm) {
        match term {
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) | RTerm::Switch { scrut: v, .. } => {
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
            | OpKind::VtableEq { .. } => {
                format!("op:{:?}", std::mem::discriminant(&op.kind))
            }
        }
    }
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
    entry_states: IndexVec<RBlockId, Option<GuardFlowState>>,
    worklist: Worklist<RBlockId>,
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
        let mut entry_states = IndexVec::from_elem(None, n_blocks);
        let mut worklist = Worklist::new(n_blocks);
        if n_blocks > 0 {
            let entry = RBlockId(0);
            entry_states[entry] = Some(GuardFlowState::default());
            worklist.push(entry);
        }
        Self {
            cx,
            func_name,
            func,
            interns,
            disq_cell,
            discr_of_guard_result,
            entry_states,
            worklist,
        }
    }

    fn run(mut self) {
        while let Some(bb) = self.worklist.pop_front() {
            self.process_block(bb);
        }
    }

    fn check_call_conflict(
        &mut self,
        state: &GuardFlowState,
        callee_shared: Option<&BTreeSet<TypeId>>,
        callee_excl: Option<&BTreeSet<TypeId>>,
        callee_opaque: bool,
    ) {
        if state.active.is_empty() {
            return;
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
                return;
            }
        }
        if let Some(info) = view.discovery.supported_cell_items.get(s) {
            if view.active_cell.contains(&info.cell_ty) {
                match info.op {
                    CellOpKind::Borrow | CellOpKind::TryBorrow => {
                        let this_tok = GuardToken {
                            block: bi as u32,
                            op_idx: oi as u32,
                            cell_ty: info.cell_ty,
                            is_mut: false,
                        };
                        if state.active.contains(&this_tok)
                            || state
                                .active
                                .iter()
                                .any(|t| t.cell_ty == info.cell_ty && t.is_mut)
                        {
                            self.disq_cell.insert(info.cell_ty);
                        }
                    }
                    CellOpKind::BorrowMut | CellOpKind::TryBorrowMut | CellOpKind::Replace => {
                        if state.active.iter().any(|t| t.cell_ty == info.cell_ty) {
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
                        self.check_call_conflict(state, c_shared, c_excl, c_opaque);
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
            );
        } else if !self.cx.table.get(s).is_some_and(|callee_item| {
            crate::analysis::heap::is_dead_native_hook_item(self.cx.heap, callee_item)
        }) {
            self.check_call_conflict(state, None, None, true);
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

    fn check_op_conflicts(&mut self, bi: usize, oi: usize, op: &Op, state: &GuardFlowState) {
        let view = self.cx.view;
        match &op.kind {
            OpKind::Call { callee, .. } => match callee {
                RCallee::Direct { link_name, .. } => {
                    let Some(s) = self.interns.str(*link_name) else {
                        self.check_call_conflict(state, None, None, true);
                        return;
                    };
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
                        self.check_call_conflict(state, None, None, true);
                    }
                }
                RCallee::Runtime { .. } | RCallee::Nop => {}
                RCallee::Foreign { symbol, .. }
                    if is_default_alloc_foreign_symbol(
                        self.cx.default_allocator,
                        self.interns.str(*symbol),
                    ) => {}
                RCallee::Indirect { .. } | RCallee::Foreign { .. } => {
                    self.check_call_conflict(state, None, None, true);
                }
            },
            OpKind::Drop { glue, .. } => match glue {
                DropGlue::None => {}
                DropGlue::Direct(d) => {
                    let Some(s) = self.interns.str(d.link_name) else {
                        self.check_call_conflict(state, None, None, true);
                        return;
                    };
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
                        if view.active_rc.contains(&info.rc_ty) {
                            return;
                        }
                    }
                    if let Some(target) = self.cx.reachable.get(s) {
                        self.check_call_conflict(
                            state,
                            self.cx.effects.shared.get(target),
                            self.cx.effects.exclusive.get(target),
                            self.cx.effects.opaque.contains(target),
                        );
                    } else {
                        self.check_call_conflict(state, None, None, true);
                    }
                }
                DropGlue::Dynamic => {
                    self.check_call_conflict(state, None, None, true);
                }
            },
            OpKind::Host { .. } => {
                self.check_call_conflict(state, None, None, true);
            }
            OpKind::Assert { .. } => {
                self.check_poison_on_possible_panic(state);
            }
            OpKind::Intrinsic {
                name: iname,
                fallback,
                ..
            } => {
                let iname_str = self.interns.str(*iname).unwrap_or("");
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
                        );
                        return;
                    }
                }
                self.check_call_conflict(state, None, None, true);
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

    fn apply_op_state(&mut self, bi: usize, oi: usize, op: &Op, state: &mut GuardFlowState) {
        let view = self.cx.view;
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
                        state.active.insert(tok);
                        if let Some(res) = op.result {
                            state
                                .roots
                                .insert(GuardLoc::Value(res), RootTokenState::One(tok));
                        } else {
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
                }
            }
            OpKind::Field {
                base,
                variant: Some(0),
                field: 0,
            } => {
                if let (Some(res), Some(base_ty)) = (op.result, self.func.ty(*base)) {
                    if matches!(
                        classify_guard_ty(
                            &self.interns.types,
                            base_ty,
                            view.active_cell,
                            view.discovery,
                        ),
                        GuardValClass::GuardResult(_)
                    ) {
                        if let Some(&st) = state.roots.get(&GuardLoc::Value(*base)) {
                            state.roots.insert(GuardLoc::Value(res), st);
                        }
                    }
                }
            }
            OpKind::CellAlloc(cell) => {
                if let Some(st) = state.roots.remove(&GuardLoc::Cell(*cell)) {
                    match st {
                        RootTokenState::One(tok) if state.active.contains(&tok) => {
                            self.disq_cell.insert(tok.cell_ty);
                        }
                        RootTokenState::Ambiguous => {
                            for tok in &state.active {
                                self.disq_cell.insert(tok.cell_ty);
                            }
                        }
                        RootTokenState::One(_) => {}
                    }
                }
            }
            OpKind::CellStore { cell, v } => {
                if let Some(&prev) = state.roots.get(&GuardLoc::Cell(*cell)) {
                    match prev {
                        RootTokenState::One(tok) if state.active.contains(&tok) => {
                            self.disq_cell.insert(tok.cell_ty);
                        }
                        RootTokenState::Ambiguous => {
                            for tok in &state.active {
                                self.disq_cell.insert(tok.cell_ty);
                            }
                        }
                        RootTokenState::One(_) => {}
                    }
                }
                if let Some(&st) = state.roots.get(&GuardLoc::Value(*v)) {
                    state.roots.insert(GuardLoc::Cell(*cell), st);
                } else {
                    state.roots.remove(&GuardLoc::Cell(*cell));
                }
            }
            OpKind::CellLoad(cell) => {
                if let Some(res) = op.result {
                    if let Some(&st) = state.roots.get(&GuardLoc::Cell(*cell)) {
                        state.roots.insert(GuardLoc::Value(res), st);
                    }
                }
            }
            OpKind::Drop {
                root,
                path,
                glue: DropGlue::Direct(d),
            } => {
                let info = self
                    .interns
                    .str(d.link_name)
                    .and_then(|s| view.discovery.supported_cell_items.get(s))
                    .filter(|info| view.active_cell.contains(&info.cell_ty));
                let releases_guard = info.is_some_and(|info| {
                    (path.is_empty()
                        && matches!(
                            info.op,
                            CellOpKind::GuardDropGlue | CellOpKind::GuardResultDropGlue
                        ))
                        || (matches!(
                            path.as_slice(),
                            [Proj::Downcast { variant: 0 }, Proj::Field { field: 0, .. }]
                        ) && info.op == CellOpKind::GuardDropGlue)
                });
                if releases_guard {
                    let info = info.expect("checked");
                    let loc = match root {
                        Root::Value(v) => GuardLoc::Value(*v),
                        Root::Cell(c) => GuardLoc::Cell(*c),
                    };
                    match state.roots.get(&loc).copied() {
                        Some(RootTokenState::One(tok)) if tok.cell_ty == info.cell_ty => {
                            state.active.remove(&tok);
                        }
                        _ => {
                            self.disq_cell.insert(info.cell_ty);
                        }
                    }
                }
            }
            // Other ops neither acquire/release guards nor move guard tokens between SSA roots.
            OpKind::Call { .. }
            | OpKind::Field { .. }
            | OpKind::Drop { .. }
            | OpKind::Const(_)
            | OpKind::Aggregate { .. }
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
            | OpKind::VtableEq { .. } => {}
        }
    }

    fn propagate(&mut self, target: &BlockTarget, edge_state: &GuardFlowState) {
        let mapped = edge_state.map_edge(&self.func.blocks[target.block].params, &target.args);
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
            | OpKind::VtableEq { .. } => {
                format!("{:?}", std::mem::discriminant(&op.kind))
            }
        }
    }

    fn process_block(&mut self, bb: RBlockId) {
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
            self.apply_op_state(bi, oi, op, &mut state);
            if self.cx.explain && self.disq_cell.len() > b2 {
                eprintln!(
                    "[rc_cell.overlap] in {} bb{bi}#{oi} apply_op_state disq",
                    self.func_name
                );
            }
        }
        let invoke_oi = block.plain_ops.len();
        match &block.term {
            RTerm::Goto(target) => {
                self.propagate(target, &state);
            }
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                let live_ok_only =
                    self.discr_of_guard_result
                        .get(scrut)
                        .and_then(|&(base, cell_ty)| {
                            matches!(
                                state.roots.get(&GuardLoc::Value(base)),
                                Some(RootTokenState::One(tok)) if tok.cell_ty == cell_ty
                            )
                            .then(|| {
                                cases
                                    .iter()
                                    .find(|c| c.value == 0)
                                    .map_or(default, |c| &c.target)
                            })
                        });
                if let Some(ok_target) = live_ok_only {
                    self.propagate(ok_target, &state);
                } else {
                    for c in cases {
                        self.propagate(&c.target, &state);
                    }
                    self.propagate(default, &state);
                }
            }
            RTerm::Invoke { op, normal, unwind } => {
                let raw_op = op.as_op();
                self.check_op_conflicts(bi, invoke_oi, raw_op, &state);
                // Any active exclusive lock on a poison-tracking `Mutex`/`RwLock` that crosses
                // an unwind edge would poison the lock if the invoke throws -> fail closed.
                self.check_poison_on_possible_panic(&state);
                // Unwind edge sees pre-op state (a throwing borrow did NOT acquire a guard;
                // a throwing drop conservatively retains the guard).
                self.propagate(unwind, &state);
                self.apply_op_state(bi, invoke_oi, raw_op, &mut state);
                self.propagate(normal, &state);
            }
            RTerm::Return(_) | RTerm::Throw(_) => {
                for tok in &state.active {
                    self.disq_cell.insert(tok.cell_ty);
                }
            }
            RTerm::Unreachable => {}
        }
    }
}

/// Maps `Discriminant(res)` values (and copies/moves thereof) back to `(res, cell_ty)` when `res`
/// is a `GuardResult` (`LockResult<G>` / `TryLockResult<G>`), so `Switch` only propagates into the
/// live `Ok` (variant 0) arm and ignores the unreachable `Err` arm.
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
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    discr_of_guard_result
}
