//! Whole-type `rcfree` (`Rc<T, Global>` / `Arc<T, Global>`) refcount elision and `cell_form`
//! (`RefCell<T>`) non-reentrant borrow-flag & guard elision.
//!
//! Runs inside `plan::native_types::plan_and_commit` in a single joint fixpoint over reachable
//! items (excluding already-committed `NativeBody` collections/box drops and active candidate
//! bodies):
//!
//! 1. **`cell_form` (`RefCell<T>`)**: proves that every reachable use of `RefCell<T>` stays within
//!    supported operations (`new`, `borrow`, `borrow_mut`, `into_inner`, `get_mut`, `replace`,
//!    `Ref::deref`, `RefMut::deref`, `RefMut::deref_mut`, and drop glues), that `Ref`/`RefMut`
//!    guards never escape their creating function, and via transitive call-graph effect summaries
//!    plus a per-function forward CFG worklist (including unwind edges) that no conflicting borrow
//!    can ever execute while a guard is live. Replaces `RefCell<T>` with `{ value }`, guards with
//!    the cell object itself (zero guard allocation, zero borrow counter, no-op guard drops), and
//!    records no-op drop glues for `opt::prune_drops`.
//! 2. **`rcfree` (`Rc<T, Global>` / `Arc<T, Global>`)**: under the default global allocator, proves
//!    coinductively that `T` has no observable `Drop` side effects and that every reachable use of
//!    `Rc<T>`/`Arc<T>` stays within `new`, `clone`, `deref`/`as_ref`/`borrow`, and `drop` (never
//!    observing `strong_count`, `weak_count`, `Weak`, `get_mut`, `make_mut`, `try_unwrap`,
//!    `into_raw`, `from_raw`, `as_ptr`, `ptr_eq`, unsizing, casts, or host boundaries). Replaces
//!    the refcounted heap header with `{ ptr }` (target object for indirect `T`, `{ $b: [v], $o: 0 }`
//!    for direct/ZST `T`), eliminating all refcount updates, heap registration, and drop glues.
//!
//! Both passes emit `NativeBody` replacements (so indirect calls and vtables remain sound) AND
//! populate `ReprOutcome::rc_cell_ops` so Phase C lowers direct call sites inline with zero JS
//! function call overhead.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use mires_jir_ssa::repr::{
    BlockTarget, CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_jsast::{jsast, ptr};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, CastKind, ConstTree, DropGlue, StandardOperation, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, NominalAbi, PinnedBoundary, RepresentationCandidate, TypeId,
    TypeKind, TypeTable,
};

use crate::analysis::type_escape::TypeTableKey;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::link::compile::ReprDecision;
use crate::plan::native_types::{NativeBody, ReprCx, ReprOutcome};

/// Direct call-site inline lowering metadata for a committed `rcfree` or `cell_form` item.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RcCellInlineOp {
    pub op: StandardOperation,
    pub payload_indirect: bool,
    pub payload_zst: bool,
    /// True when `Rc<T>` / `Arc<T>` itself was newtype-erased to a direct JS carrier by
    /// `enum_repr` (so `&Rc<T>` is a `{ $b, $o }` slot holding the target directly, with zero
    /// `{ ptr }` wrapper object).
    pub rc_direct: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RcOpKind {
    New,
    Clone,
    Deref,
    Drop,
    DropGlue,
}

impl RcOpKind {
    fn as_std_op(self) -> Option<StandardOperation> {
        match self {
            Self::New => Some(StandardOperation::RcNew),
            Self::Clone => Some(StandardOperation::RcClone),
            Self::Deref => Some(StandardOperation::RcDeref),
            Self::Drop => Some(StandardOperation::RcDrop),
            Self::DropGlue => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CellOpKind {
    New,
    Borrow,
    BorrowMut,
    IntoInner,
    GetMut,
    Replace,
    RefDeref,
    RefMutDeref,
    RefMutDerefMut,
    DropGlue,
    GuardDropGlue,
}

impl CellOpKind {
    fn as_std_op(self) -> Option<StandardOperation> {
        match self {
            Self::New => Some(StandardOperation::RefCellNew),
            Self::Borrow => Some(StandardOperation::RefCellBorrow),
            Self::BorrowMut => Some(StandardOperation::RefCellBorrowMut),
            Self::IntoInner => Some(StandardOperation::RefCellIntoInner),
            Self::GetMut => Some(StandardOperation::RefCellGetMut),
            Self::Replace => Some(StandardOperation::RefCellReplace),
            Self::RefDeref => Some(StandardOperation::RefCellRefDeref),
            Self::RefMutDeref => Some(StandardOperation::RefCellRefMutDeref),
            Self::RefMutDerefMut => Some(StandardOperation::RefCellRefMutDerefMut),
            Self::DropGlue | Self::GuardDropGlue => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SupportedRcItem {
    rc_ty: TypeId,
    op: RcOpKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SupportedCellItem {
    cell_ty: TypeId,
    op: CellOpKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PlanState {
    Active,
    Declined(&'static str),
}

impl PlanState {
    #[inline]
    const fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }
}

#[derive(Clone, Debug)]
struct RcCandidate {
    is_arc: bool,
    rc_direct: bool,
    payload_ty: TypeId,
    payload_indirect: bool,
    payload_zst: bool,
    state: PlanState,
}

#[derive(Clone, Debug)]
struct CellCandidate {
    payload_ty: TypeId,
    payload_indirect: bool,
    payload_zst: bool,
    payload_needs_drop: bool,
    elem_drop_glue: Option<JsName>,
    guard_tys: BTreeSet<TypeId>,
    state: PlanState,
}

fn rc_cell_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| std::env::var_os("MIRES_DISABLE_RC_CELL").is_some())
}

fn deref_peeled(table: &TypeTable, ty: TypeId) -> TypeId {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            table.peeled(*pointee)
        }
        _ => peeled,
    }
}

/// Unwraps a direct `Reference` or `RawPointer` layer WITHOUT peeling nominal ADTs such as
/// newtype-erased `Rc<T>` / `Arc<T>` into their inner `NonNull<RcInner<T>>` raw pointer.
fn deref_unpeeled(table: &TypeTable, ty: TypeId) -> TypeId {
    match table.get(ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => ty,
    }
}

fn adt_first_arg(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    match table.get(ty).map(|d| &d.kind) {
        Some(TypeKind::Adt { args, .. }) => args.first().copied(),
        _ => None,
    }
}

fn payload_facts(table: &TypeTable, payload_ty: TypeId) -> Option<(bool, bool, bool)> {
    let desc = table.get(payload_ty)?;
    if !desc.layout.is_sized() {
        return None;
    }
    let peeled = table.peeled(payload_ty);
    let indirect = table.is_indirect(peeled);
    let zst = table.is_zst(peeled);
    let needs_drop = desc.layout.needs_drop();
    Some((indirect, zst, needs_drop))
}

fn valid_rc_ty(table: &TypeTable, ty: TypeId) -> Option<(bool, bool, TypeId, bool, bool)> {
    let desc = table.get(ty)?;
    let is_arc = match desc.candidate() {
        RepresentationCandidate::Rc => false,
        RepresentationCandidate::Arc => true,
        _ => return None,
    };
    if desc.allocator() != AllocatorIdentity::Global
        || desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
    {
        return None;
    }
    let rc_direct = !table.is_indirect(ty);
    let payload_ty = adt_first_arg(table, ty)?;
    let (indirect, zst, _) = payload_facts(table, payload_ty)?;
    Some((is_arc, rc_direct, payload_ty, indirect, zst))
}

fn valid_refcell_ty(table: &TypeTable, ty: TypeId) -> Option<(TypeId, bool, bool, bool)> {
    let desc = table.get(ty)?;
    if desc.candidate() != RepresentationCandidate::RefCell
        || desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
    {
        return None;
    }
    let payload_ty = adt_first_arg(table, ty)?;
    let (indirect, zst, needs_drop) = payload_facts(table, payload_ty)?;
    Some((payload_ty, indirect, zst, needs_drop))
}

struct Discovery {
    rc_candidates: BTreeMap<TypeId, RcCandidate>,
    cell_candidates: BTreeMap<TypeId, CellCandidate>,
    supported_rc_items: BTreeMap<JsName, SupportedRcItem>,
    supported_cell_items: BTreeMap<JsName, SupportedCellItem>,
    guard_to_cell: BTreeMap<TypeId, TypeId>,
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass discovery registers Rc/Arc and RefCell ops, payloads, and guard relations together"
)]
fn discover_candidates(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    default_allocator: bool,
    existing_bodies: &BTreeMap<JsName, NativeBody>,
) -> Discovery {
    let mut rc_candidates: BTreeMap<TypeId, RcCandidate> = BTreeMap::new();
    let mut cell_candidates: BTreeMap<TypeId, CellCandidate> = BTreeMap::new();
    let mut supported_rc_items: BTreeMap<JsName, SupportedRcItem> = BTreeMap::new();
    let mut supported_cell_items: BTreeMap<JsName, SupportedCellItem> = BTreeMap::new();
    let mut payload_to_cell: BTreeMap<TypeId, Option<TypeId>> = BTreeMap::new();
    let mut guard_to_cell: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    let mut pending_guards: Vec<(JsName, TypeId, CellOpKind, TypeId)> = Vec::new();

    // Pass 1: discover `Rc`/`Arc` items and direct `RefCell` items, plus defer `Ref`/`RefMut`
    // items until every `RefCell<T>` -> payload mapping is collected.
    for name in live {
        if existing_bodies.contains_key(name) {
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body_ref), Some(interns)) = (item.jir.body_ref(), item.jir.interns()) else {
            continue;
        };
        let Some(sig) = body_ref.fn_signature() else {
            continue;
        };
        if sig.abi.spread.is_some() {
            continue;
        }
        let types = &interns.types;
        match body_ref.semantic() {
            Some(BodySemantic::Standard(op)) => match op {
                StandardOperation::RcNew
                | StandardOperation::RcClone
                | StandardOperation::RcDeref
                | StandardOperation::RcDrop => {
                    if !default_allocator
                        || sig.abi.caller_location
                        || sig.arguments.len() != 1
                        || sig.abi.parameters != 1
                    {
                        continue;
                    }
                    let (rc_ty, kind) = match op {
                        StandardOperation::RcNew => (sig.result, RcOpKind::New),
                        StandardOperation::RcClone => {
                            (deref_unpeeled(types, sig.arguments[0]), RcOpKind::Clone)
                        }
                        StandardOperation::RcDeref => {
                            (deref_unpeeled(types, sig.arguments[0]), RcOpKind::Deref)
                        }
                        StandardOperation::RcDrop => {
                            (deref_unpeeled(types, sig.arguments[0]), RcOpKind::Drop)
                        }
                        _ => unreachable!(),
                    };
                    let Some((is_arc, rc_direct, payload_ty, payload_indirect, payload_zst)) =
                        valid_rc_ty(types, rc_ty)
                    else {
                        continue;
                    };
                    rc_candidates.entry(rc_ty).or_insert(RcCandidate {
                        is_arc,
                        rc_direct,
                        payload_ty,
                        payload_indirect,
                        payload_zst,
                        state: PlanState::Active,
                    });
                    supported_rc_items.insert(name.clone(), SupportedRcItem { rc_ty, op: kind });
                }
                StandardOperation::RefCellNew
                | StandardOperation::RefCellBorrow
                | StandardOperation::RefCellBorrowMut
                | StandardOperation::RefCellIntoInner
                | StandardOperation::RefCellGetMut
                | StandardOperation::RefCellReplace => {
                    let expected_args = usize::from(if op == StandardOperation::RefCellReplace {
                        2u8
                    } else {
                        1u8
                    });
                    let expected_abi_params = expected_args + usize::from(sig.abi.caller_location);
                    if sig.arguments.len() != expected_args
                        || usize::from(sig.abi.parameters) != expected_abi_params
                    {
                        continue;
                    }
                    let (cell_ty, kind) = match op {
                        StandardOperation::RefCellNew => {
                            (types.peeled(sig.result), CellOpKind::New)
                        }
                        StandardOperation::RefCellBorrow => {
                            (deref_peeled(types, sig.arguments[0]), CellOpKind::Borrow)
                        }
                        StandardOperation::RefCellBorrowMut => {
                            (deref_peeled(types, sig.arguments[0]), CellOpKind::BorrowMut)
                        }
                        StandardOperation::RefCellIntoInner => {
                            (types.peeled(sig.arguments[0]), CellOpKind::IntoInner)
                        }
                        StandardOperation::RefCellGetMut => {
                            (deref_peeled(types, sig.arguments[0]), CellOpKind::GetMut)
                        }
                        StandardOperation::RefCellReplace => {
                            (deref_peeled(types, sig.arguments[0]), CellOpKind::Replace)
                        }
                        _ => unreachable!(),
                    };
                    let Some((payload_ty, payload_indirect, payload_zst, payload_needs_drop)) =
                        valid_refcell_ty(types, cell_ty)
                    else {
                        continue;
                    };
                    let peeled_payload = types.peeled(payload_ty);
                    let elem_drop_glue = if payload_needs_drop {
                        cx.drop_glue
                            .get(&payload_ty)
                            .or_else(|| cx.drop_glue.get(&peeled_payload))
                            .and_then(|g| live.get(g.as_str()).cloned())
                    } else {
                        None
                    };
                    let entry = cell_candidates
                        .entry(cell_ty)
                        .or_insert_with(|| CellCandidate {
                            payload_ty,
                            payload_indirect,
                            payload_zst,
                            payload_needs_drop,
                            elem_drop_glue,
                            guard_tys: BTreeSet::new(),
                            state: PlanState::Active,
                        });
                    payload_to_cell
                        .entry(peeled_payload)
                        .and_modify(|slot| {
                            if *slot != Some(cell_ty) {
                                *slot = None;
                            }
                        })
                        .or_insert(Some(cell_ty));
                    if matches!(kind, CellOpKind::Borrow | CellOpKind::BorrowMut) {
                        let guard_ty = types.peeled(sig.result);
                        if matches!(
                            types.get(guard_ty).map(|d| d.candidate()),
                            Some(
                                RepresentationCandidate::RefCellRef
                                    | RepresentationCandidate::RefCellRefMut
                            )
                        ) {
                            entry.guard_tys.insert(guard_ty);
                            guard_to_cell.insert(guard_ty, cell_ty);
                        }
                    }
                    supported_cell_items
                        .insert(name.clone(), SupportedCellItem { cell_ty, op: kind });
                }
                StandardOperation::RefCellRefDeref
                | StandardOperation::RefCellRefMutDeref
                | StandardOperation::RefCellRefMutDerefMut => {
                    if sig.abi.caller_location
                        || sig.arguments.len() != 1
                        || sig.abi.parameters != 1
                    {
                        continue;
                    }
                    let guard_ty = deref_peeled(types, sig.arguments[0]);
                    let Some(payload_ty) = adt_first_arg(types, guard_ty) else {
                        continue;
                    };
                    let kind = match op {
                        StandardOperation::RefCellRefDeref => CellOpKind::RefDeref,
                        StandardOperation::RefCellRefMutDeref => CellOpKind::RefMutDeref,
                        StandardOperation::RefCellRefMutDerefMut => CellOpKind::RefMutDerefMut,
                        _ => unreachable!(),
                    };
                    pending_guards.push((name.clone(), guard_ty, kind, types.peeled(payload_ty)));
                }
                _ => {}
            },
            Some(BodySemantic::DropGlue { ty, .. }) => {
                if sig.abi.caller_location || sig.arguments.len() != 1 || sig.abi.parameters != 1 {
                    continue;
                }
                // Check UNPEELED `ty`: a single-field newtype with its own `impl Drop`
                // (`struct R(Rc<T>)`) peels to `Rc<T>`, so peeling here would mistake
                // `DropGlue(R)` for `DropGlue(Rc<T>)` and delete user destructors.
                let Some(desc) = types.get(ty) else {
                    continue;
                };
                match desc.candidate() {
                    RepresentationCandidate::Rc | RepresentationCandidate::Arc
                        if default_allocator =>
                    {
                        if let Some((
                            is_arc,
                            rc_direct,
                            payload_ty,
                            payload_indirect,
                            payload_zst,
                        )) = valid_rc_ty(types, ty)
                        {
                            rc_candidates.entry(ty).or_insert(RcCandidate {
                                is_arc,
                                rc_direct,
                                payload_ty,
                                payload_indirect,
                                payload_zst,
                                state: PlanState::Active,
                            });
                            supported_rc_items.insert(
                                name.clone(),
                                SupportedRcItem {
                                    rc_ty: ty,
                                    op: RcOpKind::DropGlue,
                                },
                            );
                        }
                    }
                    RepresentationCandidate::RefCell => {
                        if let Some((
                            payload_ty,
                            payload_indirect,
                            payload_zst,
                            payload_needs_drop,
                        )) = valid_refcell_ty(types, ty)
                        {
                            let peeled_payload = types.peeled(payload_ty);
                            let elem_drop_glue = if payload_needs_drop {
                                cx.drop_glue
                                    .get(&payload_ty)
                                    .or_else(|| cx.drop_glue.get(&peeled_payload))
                                    .and_then(|g| live.get(g.as_str()).cloned())
                            } else {
                                None
                            };
                            cell_candidates.entry(ty).or_insert_with(|| CellCandidate {
                                payload_ty,
                                payload_indirect,
                                payload_zst,
                                payload_needs_drop,
                                elem_drop_glue,
                                guard_tys: BTreeSet::new(),
                                state: PlanState::Active,
                            });
                            payload_to_cell
                                .entry(peeled_payload)
                                .and_modify(|slot| {
                                    if *slot != Some(ty) {
                                        *slot = None;
                                    }
                                })
                                .or_insert(Some(ty));
                            supported_cell_items.insert(
                                name.clone(),
                                SupportedCellItem {
                                    cell_ty: ty,
                                    op: CellOpKind::DropGlue,
                                },
                            );
                        }
                    }
                    RepresentationCandidate::RefCellRef
                    | RepresentationCandidate::RefCellRefMut => {
                        if let Some(payload_ty) = adt_first_arg(types, ty) {
                            pending_guards.push((
                                name.clone(),
                                ty,
                                CellOpKind::GuardDropGlue,
                                types.peeled(payload_ty),
                            ));
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    // Pass 2: attach `Ref`/`RefMut` deref and drop-glue items to their unique owning `RefCell<T>`.
    for (name, guard_ty, kind, peeled_payload) in pending_guards {
        let cell_ty = guard_to_cell
            .get(&guard_ty)
            .copied()
            .or_else(|| payload_to_cell.get(&peeled_payload).and_then(|opt| *opt));
        let Some(cell_ty) = cell_ty else {
            continue;
        };
        if let Some(cand) = cell_candidates.get_mut(&cell_ty) {
            cand.guard_tys.insert(guard_ty);
            guard_to_cell.insert(guard_ty, cell_ty);
            supported_cell_items.insert(name, SupportedCellItem { cell_ty, op: kind });
        }
    }

    // Also associate any `Ref`/`RefMut` `TypeId` appearing in any live item's `TypeTable` whose
    // payload matches a candidate `RefCell<T>` (catches guards produced by unsupported methods
    // like `try_borrow`, `Ref::map`, etc.).
    for name in live {
        let Some(interns) = table.get(name).and_then(|i| i.jir.interns()) else {
            continue;
        };
        let types = &interns.types;
        for desc in types.iter() {
            if !matches!(
                desc.candidate(),
                RepresentationCandidate::RefCellRef | RepresentationCandidate::RefCellRefMut
            ) {
                continue;
            }
            let guard_ty = types.peeled(desc.id);
            if guard_to_cell.contains_key(&guard_ty) {
                continue;
            }
            let Some(payload_ty) = adt_first_arg(types, guard_ty) else {
                continue;
            };
            if let Some(Some(cell_ty)) = payload_to_cell.get(&types.peeled(payload_ty)) {
                if let Some(cand) = cell_candidates.get_mut(cell_ty) {
                    cand.guard_tys.insert(guard_ty);
                    guard_to_cell.insert(guard_ty, *cell_ty);
                }
            }
        }
    }

    Discovery {
        rc_candidates,
        cell_candidates,
        supported_rc_items,
        supported_cell_items,
        guard_to_cell,
    }
}

/// Coinductive drop-free check for `ty` under `default_allocator` and the current `active_rc` set.
/// Returns `true` only when dropping a value of type `ty` has NO observable user `Drop` side
/// effects (never runs custom `Drop::drop` impls and never observes deallocation via raw pointers).
fn payload_is_drop_free(
    table: &TypeTable,
    raw_ty: TypeId,
    active_rc: &BTreeSet<TypeId>,
    default_allocator: bool,
    heap: &crate::analysis::heap::HeapPlan,
) -> bool {
    if !default_allocator {
        return false;
    }
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![raw_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = table.get(ty) else {
            return false;
        };
        if !desc.layout.needs_drop() {
            continue;
        }
        if desc.layout.has_own_drop() {
            let peeled = table.peeled(ty);
            if active_rc.contains(&ty) || active_rc.contains(&peeled) {
                continue;
            }
            match &desc.kind {
                TypeKind::Adt { args, .. } if desc.allocator() == AllocatorIdentity::Global => {
                    match desc.candidate() {
                        RepresentationCandidate::String if !heap.non_rc_raw_alloc_reachable => {
                            continue;
                        }
                        RepresentationCandidate::Vec if !heap.non_rc_raw_alloc_reachable => {
                            if let Some(&elem) = args.first() {
                                stack.push(elem);
                                continue;
                            }
                            return false;
                        }
                        RepresentationCandidate::Box
                            if heap.typed_heap_enabled && !heap.non_rc_raw_alloc_reachable =>
                        {
                            if let Some(&elem) = args.first() {
                                stack.push(elem);
                                continue;
                            }
                            return false;
                        }
                        _ => return false,
                    }
                }
                _ => return false,
            }
        }
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
            continue;
        }
        match &desc.kind {
            TypeKind::Tuple(fields) => {
                for &f in fields {
                    stack.push(f);
                }
            }
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                stack.push(*element);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for f in fields {
                    stack.push(f.ty);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                for v in variants {
                    for f in &v.fields {
                        stack.push(f.ty);
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

fn collect_const_tree_links<'a>(
    tree: &'a ConstTree,
    interns: &'a Interns,
    out: &mut BTreeSet<&'a str>,
) {
    let mut stack: Vec<&'a ConstTree> = vec![tree];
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

/// Computes the reachable item set from program roots without descending into active `rcfree` or
/// `cell_form` candidate bodies (while still enqueuing any required `RefCell<T>` element drop
/// glues and walking identifiers of already-committed `outcome.bodies`).
#[expect(
    clippy::too_many_arguments,
    reason = "reachability BFS reads whole-program tables, candidate sets, and committed bodies"
)]
fn reachable_excluding_active<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    existing_bodies: &BTreeMap<JsName, NativeBody>,
    discovery: &Discovery,
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
    cell_drop_is_noop: &BTreeSet<TypeId>,
) -> BTreeSet<JsName> {
    let mut seen: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: VecDeque<JsName> = VecDeque::new();
    for seed in crate::analysis::reach::root_seeds(table, &cx.opts.roots, false) {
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
                if info.op == CellOpKind::DropGlue && !cell_drop_is_noop.contains(&info.cell_ty) {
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
        if let Some(native) = existing_bodies.get(&name) {
            for ident in crate::analysis::reach::native_body_idents(native) {
                if let Some(target) = live.get(ident.as_str()) {
                    if seen.insert(target.clone()) {
                        queue.push_back(target.clone());
                    }
                }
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

        let mut dead_fallbacks: Vec<&str> = Vec::new();
        let mut direct_targets: Vec<&str> = Vec::new();
        if let (Some(Ok(func)), Some(interns)) = (funcs.get(&name), item.jir.interns()) {
            let func: &Func = func.borrow();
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
                        _ => {}
                    }
                }
            }
            if !dead_fallbacks.is_empty() {
                let mut live_in_func: BTreeSet<&str> = direct_targets.iter().copied().collect();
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
                            _ => {}
                        }
                        if let Some(res) = op.result {
                            if let Some(ty) =
                                func.values.get(res).map(|v| interns.types.peeled(v.ty))
                            {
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
        }

        for referenced in &item.refs {
            if !dead_fallbacks.is_empty() && dead_fallbacks.contains(&referenced.as_str()) {
                continue;
            }
            if live.contains(referenced) {
                if table.get(referenced).is_some_and(|callee| {
                    crate::analysis::heap::is_dead_native_hook_item(heap, callee)
                }) {
                    continue;
                }
                if seen.insert(referenced.clone()) {
                    queue.push_back(referenced.clone());
                }
            }
        }
        for target_str in direct_targets {
            if let Some(target) = live.get(target_str) {
                if table.get(target).is_some_and(|callee| {
                    crate::analysis::heap::is_dead_native_hook_item(heap, callee)
                }) {
                    continue;
                }
                if seen.insert(target.clone()) {
                    queue.push_back(target.clone());
                }
            }
        }
    }
    seen
}

/// Per-iteration monotone memo over `(TypeTableKey, TypeId)` preventing repeated full ADT/enum
/// graph walks across ops and functions in large recursive AST crates.
#[derive(Default)]
struct RcCellTypeMemo {
    mentioned: HashMap<TypeTableKey, HashSet<TypeId>>,
    sig_guards: HashMap<TypeTableKey, HashSet<TypeId>>,
}

impl RcCellTypeMemo {
    /// Walks every type reachable from `root_ty` (including references, pointers, ADTs, and ADT
    /// type args) and records any active `Rc`/`Arc`, `RefCell`, or guard `TypeId` encountered.
    #[expect(
        clippy::too_many_arguments,
        reason = "monotone type walk checks active Rc/RefCell/guard sets into caller disqualification sets"
    )]
    fn collect_mentioned_targets(
        &mut self,
        types: &TypeTable,
        root_ty: TypeId,
        active_rc: &BTreeSet<TypeId>,
        active_cell: &BTreeSet<TypeId>,
        guard_to_cell: &BTreeMap<TypeId, TypeId>,
        disq_rc: &mut BTreeSet<TypeId>,
        disq_cell: &mut BTreeSet<TypeId>,
    ) {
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
            if let Some(&owner) = guard_to_cell.get(&peeled) {
                if active_cell.contains(&owner) {
                    disq_cell.insert(owner);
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
                | TypeKind::Slice(pointee) => {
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
                _ => {}
            }
        }
    }

    fn collect_sig_guards(
        &mut self,
        types: &TypeTable,
        root_ty: TypeId,
        active_cell: &BTreeSet<TypeId>,
        guard_to_cell: &BTreeMap<TypeId, TypeId>,
        disq_cell: &mut BTreeSet<TypeId>,
    ) {
        if active_cell.is_empty() || guard_to_cell.is_empty() {
            return;
        }
        let visited = self.sig_guards.entry(TypeTableKey::of(types)).or_default();
        if !visited.insert(root_ty) {
            return;
        }
        let mut stack = vec![root_ty];
        while let Some(ty) = stack.pop() {
            let peeled = types.peeled(ty);
            if let Some(&owner) = guard_to_cell.get(&peeled) {
                if active_cell.contains(&owner) {
                    disq_cell.insert(owner);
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
                | TypeKind::Slice(pointee) => {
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
                TypeKind::Adt { args, .. } => {
                    for &a in args {
                        if visited.insert(a) {
                            stack.push(a);
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// True iff `tree` has NO runtime aggregate/slot/global payload that could hold a materialized
/// `Rc`/`Arc`/`RefCell`/`Ref`/`RefMut` value (e.g. `Option::<Rc<T>>::None`, `Unit`, `Scalar`).
fn const_tree_is_rc_cell_free(tree: &ConstTree) -> bool {
    let mut stack: Vec<&ConstTree> = vec![tree];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. } => {}
            ConstTree::Variant { fields, .. } if fields.is_empty() => {}
            _ => return false,
        }
    }
    true
}

fn is_array_to_slice_coercion(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let from_d = types.get(from);
    let to_d = types.get(to);
    let (Some(from_p), Some(to_p)) = (
        from_d.and_then(|d| match d.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                Some(pointee)
            }
            _ => None,
        }),
        to_d.and_then(|d| match d.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                Some(pointee)
            }
            _ => None,
        }),
    ) else {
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GuardValClass {
    None,
    Guard(TypeId),
    GuardRef(TypeId),
}

fn classify_guard_ty(
    types: &TypeTable,
    ty: TypeId,
    active_cell: &BTreeSet<TypeId>,
    guard_to_cell: &BTreeMap<TypeId, TypeId>,
) -> GuardValClass {
    if active_cell.is_empty() || guard_to_cell.is_empty() {
        return GuardValClass::None;
    }
    let peeled = types.peeled(ty);
    if let Some(&owner) = guard_to_cell.get(&peeled) {
        if active_cell.contains(&owner) {
            return GuardValClass::Guard(owner);
        }
    }
    if let Some(TypeKind::Reference { pointee, .. }) = types.get(peeled).map(|d| &d.kind) {
        let p = types.peeled(*pointee);
        if let Some(&owner) = guard_to_cell.get(&p) {
            if active_cell.contains(&owner) {
                return GuardValClass::GuardRef(owner);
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
            _ => None,
        },
        Proj::Field { ty, .. } => Some(*ty),
        Proj::Index(_) | Proj::ConstantIndex { .. } => match desc.kind {
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => Some(element),
            _ => None,
        },
        Proj::Subslice { .. } | Proj::Downcast { .. } => Some(peeled),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "place-path audit checks active Rc/RefCell/guard sets against projections"
)]
fn audit_place_path(
    types: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
    guard_to_cell: &BTreeMap<TypeId, TypeId>,
    disq_rc: &mut BTreeSet<TypeId>,
    disq_cell: &mut BTreeSet<TypeId>,
) -> Option<TypeId> {
    let mut cur = root_ty;
    for proj in path {
        if matches!(proj, Proj::Field { .. }) {
            // Check UNPEELED `cur`: accessing `.0` on a user newtype `struct R(Rc<T>)` does not
            // read `Rc<T>`'s private fields.
            if active_rc.contains(&cur) {
                disq_rc.insert(cur);
            }
            if active_cell.contains(&cur) {
                disq_cell.insert(cur);
            }
            if let Some(&owner) = guard_to_cell.get(&cur) {
                if active_cell.contains(&owner) {
                    disq_cell.insert(owner);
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

#[derive(Default)]
struct CallEffects {
    shared: BTreeMap<JsName, BTreeSet<TypeId>>,
    exclusive: BTreeMap<JsName, BTreeSet<TypeId>>,
    opaque: BTreeSet<JsName>,
}

fn is_pure_non_borrowing_intrinsic(name: &str) -> bool {
    mires_object::jir::semantic::intrinsic_never_uses_fallback(name)
        || matches!(
            name,
            "size_of"
                | "min_align_of"
                | "align_of"
                | "needs_drop"
                | "discriminant_value"
                | "type_id"
                | "type_name"
                | "likely"
                | "unlikely"
                | "assume"
                | "unreachable"
                | "abort"
                | "black_box"
                | "forget"
                | "caller_location"
                | "ctpop"
                | "ctlz"
                | "ctlz_nonzero"
                | "cttz"
                | "cttz_nonzero"
                | "bswap"
                | "bitreverse"
                | "rotate_left"
                | "rotate_right"
                | "wrapping_add"
                | "wrapping_sub"
                | "wrapping_mul"
                | "saturating_add"
                | "saturating_sub"
                | "unchecked_add"
                | "unchecked_sub"
                | "unchecked_mul"
                | "unchecked_div"
                | "unchecked_rem"
                | "unchecked_shl"
                | "unchecked_shr"
                | "exact_div"
                | "add_with_overflow"
                | "sub_with_overflow"
                | "mul_with_overflow"
                | "carrying_mul_add"
                | "select_unpredictable"
                | "sqrtf32"
                | "sqrtf64"
                | "fabsf32"
                | "fabsf64"
                | "copysignf32"
                | "copysignf64"
                | "floorf32"
                | "floorf64"
                | "ceilf32"
                | "ceilf64"
                | "truncf32"
                | "truncf64"
                | "roundf32"
                | "roundf64"
                | "round_ties_even_f32"
                | "round_ties_even_f64"
                | "minnumf32"
                | "minnumf64"
                | "maxnumf32"
                | "maxnumf64"
                | "fmaf32"
                | "fmaf64"
                | "fmuladdf32"
                | "fmuladdf64"
                | "powif32"
                | "powif64"
                | "powf32"
                | "powf64"
                | "expf32"
                | "expf64"
                | "exp2f32"
                | "exp2f64"
                | "logf32"
                | "logf64"
                | "log10f32"
                | "log10f64"
                | "log2f32"
                | "log2f64"
                | "sinf32"
                | "sinf64"
                | "cosf32"
                | "cosf64"
                | "float_to_int_unchecked"
        )
}

#[expect(
    clippy::too_many_arguments,
    reason = "interprocedural effect summary merges reachable call edges across candidate sets"
)]
fn compute_call_effects<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    existing_bodies: &BTreeMap<JsName, NativeBody>,
    discovery: &Discovery,
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
    cell_drop_is_noop: &BTreeSet<TypeId>,
) -> CallEffects {
    let names: Vec<&JsName> = reachable.iter().collect();
    let n = names.len();
    let name_to_idx: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, name)| (name.as_str(), i))
        .collect();
    let mut rev_callers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut opaque: Vec<bool> = vec![false; n];
    let mut shared: Vec<BTreeSet<TypeId>> = vec![BTreeSet::new(); n];
    let mut exclusive: Vec<BTreeSet<TypeId>> = vec![BTreeSet::new(); n];
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut in_queue: Vec<bool> = vec![false; n];
    let heap = cx.heap;

    let enqueue = |idx: usize, queue: &mut VecDeque<usize>, in_queue: &mut [bool]| {
        if !in_queue[idx] {
            in_queue[idx] = true;
            queue.push_back(idx);
        }
    };
    let add_rev_edge = |callee_idx: usize, caller_idx: usize, rev_callers: &mut [Vec<usize>]| {
        let edges = &mut rev_callers[callee_idx];
        if edges.last().copied() != Some(caller_idx) {
            edges.push(caller_idx);
        }
    };

    for (idx, &name) in names.iter().enumerate() {
        if let Some(info) = discovery.supported_rc_items.get(name) {
            if active_rc.contains(&info.rc_ty) {
                continue;
            }
        }
        if let Some(info) = discovery.supported_cell_items.get(name) {
            if active_cell.contains(&info.cell_ty) {
                match info.op {
                    CellOpKind::Borrow => {
                        shared[idx].insert(info.cell_ty);
                        enqueue(idx, &mut queue, &mut in_queue);
                    }
                    CellOpKind::BorrowMut | CellOpKind::Replace => {
                        exclusive[idx].insert(info.cell_ty);
                        enqueue(idx, &mut queue, &mut in_queue);
                    }
                    CellOpKind::DropGlue if !cell_drop_is_noop.contains(&info.cell_ty) => {
                        if let Some(glue) = discovery
                            .cell_candidates
                            .get(&info.cell_ty)
                            .and_then(|c| c.elem_drop_glue.as_ref())
                        {
                            if let Some(&target_idx) = name_to_idx.get(glue.as_str()) {
                                add_rev_edge(target_idx, idx, &mut rev_callers);
                            } else {
                                opaque[idx] = true;
                                enqueue(idx, &mut queue, &mut in_queue);
                            }
                        }
                    }
                    _ => {}
                }
                continue;
            }
        }
        if let Some(native) = existing_bodies.get(name) {
            for ident in crate::analysis::reach::native_body_idents(native) {
                if let Some(&target_idx) = name_to_idx.get(ident.as_str()) {
                    add_rev_edge(target_idx, idx, &mut rev_callers);
                }
            }
            continue;
        }
        let Some(item) = table.get(name) else {
            opaque[idx] = true;
            enqueue(idx, &mut queue, &mut in_queue);
            continue;
        };
        if crate::analysis::heap::is_dead_native_hook_item(heap, item) {
            continue;
        }
        if let Some(elem_ty) = crate::analysis::heap::native_vec_drop_glue_elem(heap, item) {
            if let Some(interns) = item.jir.interns() {
                if let Some(&target_idx) = cx
                    .drop_glue
                    .get(&elem_ty)
                    .or_else(|| cx.drop_glue.get(&interns.types.peeled(elem_ty)))
                    .and_then(|g| name_to_idx.get(g.as_str()))
                {
                    add_rev_edge(target_idx, idx, &mut rev_callers);
                }
            }
            continue;
        }
        let Some(Ok(func)) = funcs.get(name) else {
            if item.jir.body_ref().and_then(|b| b.fn_signature()).is_some() {
                opaque[idx] = true;
                enqueue(idx, &mut queue, &mut in_queue);
            }
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            opaque[idx] = true;
            enqueue(idx, &mut queue, &mut in_queue);
            continue;
        };
        let func: &Func = func.borrow();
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
                            if let Some(&target_idx) = name_to_idx.get(s) {
                                add_rev_edge(target_idx, idx, &mut rev_callers);
                            } else if !table.get(s).is_some_and(|callee_item| {
                                crate::analysis::heap::is_dead_native_hook_item(heap, callee_item)
                            }) {
                                is_opaque = true;
                            }
                        }
                        RCallee::Runtime { .. } | RCallee::Nop => {}
                        RCallee::Indirect { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Foreign { .. } => {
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
                            if let Some(&target_idx) = name_to_idx.get(s) {
                                add_rev_edge(target_idx, idx, &mut rev_callers);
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
                            if let Some(&target_idx) =
                                interns.str(d.link_name).and_then(|s| name_to_idx.get(s))
                            {
                                add_rev_edge(target_idx, idx, &mut rev_callers);
                                continue;
                            }
                        }
                        is_opaque = true;
                    }
                    _ => {}
                }
            }
        }
        if is_opaque {
            opaque[idx] = true;
            enqueue(idx, &mut queue, &mut in_queue);
        }
    }

    // Bottom-up propagation over deduplicated reverse call graph to fixpoint.
    while let Some(callee) = queue.pop_front() {
        in_queue[callee] = false;
        let callee_opaque = opaque[callee];
        let has_shared = !shared[callee].is_empty();
        let has_excl = !exclusive[callee].is_empty();
        for &caller in &rev_callers[callee] {
            if caller == callee {
                continue;
            }
            let mut changed = false;
            if callee_opaque && !opaque[caller] {
                opaque[caller] = true;
                changed = true;
            }
            if has_shared {
                let s_copy: Vec<TypeId> = shared[callee].iter().copied().collect();
                let dst = &mut shared[caller];
                for c in s_copy {
                    if dst.insert(c) {
                        changed = true;
                    }
                }
            }
            if has_excl {
                let e_copy: Vec<TypeId> = exclusive[callee].iter().copied().collect();
                let dst = &mut exclusive[caller];
                for c in e_copy {
                    if dst.insert(c) {
                        changed = true;
                    }
                }
            }
            if changed {
                enqueue(caller, &mut queue, &mut in_queue);
            }
        }
    }

    let mut effects = CallEffects::default();
    for (idx, &name) in names.iter().enumerate() {
        if opaque[idx] {
            effects.opaque.insert(name.clone());
        }
        if !shared[idx].is_empty() {
            effects
                .shared
                .insert(name.clone(), std::mem::take(&mut shared[idx]));
        }
        if !exclusive[idx].is_empty() {
            effects
                .exclusive
                .insert(name.clone(), std::mem::take(&mut exclusive[idx]));
        }
    }
    effects
}

/// Checks one reachable `Func` for structural legality of `active_rc` and `active_cell`, guard
/// non-escape, and (via a forward CFG worklist) non-overlapping borrows.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "per-function audit checks structural ops, guard escape, and CFG borrow overlap"
)]
fn audit_function(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    discovery: &Discovery,
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
    effects: &CallEffects,
    type_memo: &mut RcCellTypeMemo,
    disq_rc: &mut BTreeSet<TypeId>,
    disq_cell: &mut BTreeSet<TypeId>,
) {
    let types = &interns.types;
    let guard_to_cell = &discovery.guard_to_cell;

    // 1. Signature guard non-escape: guards (`Ref`/`RefMut`) and references to guards may never
    //    cross ordinary function boundaries.
    if !active_cell.is_empty() && !guard_to_cell.is_empty() {
        for &arg_ty in func
            .sig
            .arguments
            .iter()
            .chain(std::iter::once(&func.sig.result))
        {
            type_memo.collect_sig_guards(types, arg_ty, active_cell, guard_to_cell, disq_cell);
        }
    }

    let check_guards = !active_cell.is_empty() && !guard_to_cell.is_empty();
    let val_guard = |v: ValueId| -> GuardValClass {
        if !check_guards {
            return GuardValClass::None;
        }
        func.ty(v).map_or(GuardValClass::None, |ty| {
            classify_guard_ty(types, ty, active_cell, guard_to_cell)
        })
    };
    let cell_guard = |c: CellId| -> GuardValClass {
        if !check_guards {
            return GuardValClass::None;
        }
        func.cells.get(c).map_or(GuardValClass::None, |cell| {
            classify_guard_ty(types, cell.ty, active_cell, guard_to_cell)
        })
    };

    let mut has_active_cell_borrow = false;

    // 2. Structural & guard-escape audit over every op and terminator.
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(tree) => {
                    if let Some(res) = op.result {
                        if let Some(res_ty) = func.ty(res) {
                            if !const_tree_is_rc_cell_free(tree) {
                                type_memo.collect_mentioned_targets(
                                    types,
                                    res_ty,
                                    active_rc,
                                    active_cell,
                                    guard_to_cell,
                                    disq_rc,
                                    disq_cell,
                                );
                            }
                        }
                    }
                }
                OpKind::Copy(_) | OpKind::Move(_) => {}
                OpKind::Field { base, .. }
                | OpKind::Discriminant(base)
                | OpKind::SetDiscriminant { base, .. } => {
                    if let Some(b_ty) = func.ty(*base) {
                        if active_rc.contains(&b_ty) {
                            disq_rc.insert(b_ty);
                        }
                        if active_cell.contains(&b_ty) {
                            disq_cell.insert(b_ty);
                        }
                        if let Some(&owner) = guard_to_cell.get(&b_ty) {
                            if active_cell.contains(&owner) {
                                disq_cell.insert(owner);
                            }
                        }
                    }
                    match val_guard(*base) {
                        GuardValClass::Guard(c) | GuardValClass::GuardRef(c) => {
                            disq_cell.insert(c);
                        }
                        GuardValClass::None => {}
                    }
                }
                OpKind::SetField { base, v, .. } => {
                    if let Some(b_ty) = func.ty(*base) {
                        if active_rc.contains(&b_ty) {
                            disq_rc.insert(b_ty);
                        }
                        if active_cell.contains(&b_ty) {
                            disq_cell.insert(b_ty);
                        }
                        if let Some(&owner) = guard_to_cell.get(&b_ty) {
                            if active_cell.contains(&owner) {
                                disq_cell.insert(owner);
                            }
                        }
                    }
                    for val in [*base, *v] {
                        match val_guard(val) {
                            GuardValClass::Guard(c) | GuardValClass::GuardRef(c) => {
                                disq_cell.insert(c);
                            }
                            GuardValClass::None => {}
                        }
                    }
                }
                OpKind::Aggregate { ty, fields, .. } => {
                    // Constructing `Rc`/`Arc`/`RefCell`/`Ref`/`RefMut` directly via an `Aggregate`
                    // outside supported ops (e.g. `Arc::from(Box<T>)`, `UniqueArc::into_arc`,
                    // `Ref::map`) produces a baseline representation and must disqualify it.
                    if active_rc.contains(ty) {
                        disq_rc.insert(*ty);
                    }
                    if active_cell.contains(ty) {
                        disq_cell.insert(*ty);
                    }
                    if let Some(&owner) = guard_to_cell.get(ty) {
                        if active_cell.contains(&owner) {
                            disq_cell.insert(owner);
                        }
                    }
                    for &f in fields {
                        match val_guard(f) {
                            GuardValClass::Guard(c) | GuardValClass::GuardRef(c) => {
                                disq_cell.insert(c);
                            }
                            GuardValClass::None => {}
                        }
                    }
                }
                OpKind::Repeat { v, .. }
                | OpKind::Deref(v)
                | OpKind::Unary { v, .. }
                | OpKind::SpillWrite { v, .. } => match val_guard(*v) {
                    GuardValClass::Guard(c) | GuardValClass::GuardRef(c) => {
                        disq_cell.insert(c);
                    }
                    GuardValClass::None => {}
                },
                OpKind::StoreThrough { ptr, v } => {
                    for val in [*ptr, *v] {
                        match val_guard(val) {
                            GuardValClass::Guard(c) | GuardValClass::GuardRef(c) => {
                                disq_cell.insert(c);
                            }
                            GuardValClass::None => {}
                        }
                    }
                }
                OpKind::Binary { l, r, .. } => {
                    for val in [*l, *r] {
                        match val_guard(val) {
                            GuardValClass::Guard(c) | GuardValClass::GuardRef(c) => {
                                disq_cell.insert(c);
                            }
                            GuardValClass::None => {}
                        }
                    }
                }
                OpKind::SliceView { ptr, len } => {
                    for val in [*ptr, *len] {
                        match val_guard(val) {
                            GuardValClass::Guard(c) | GuardValClass::GuardRef(c) => {
                                disq_cell.insert(c);
                            }
                            GuardValClass::None => {}
                        }
                    }
                }
                OpKind::CellAlloc(_) | OpKind::CellLoad(_) | OpKind::SpillRead(_) => {}
                OpKind::CellStore { cell, v } => match (cell_guard(*cell), val_guard(*v)) {
                    (GuardValClass::Guard(c1), GuardValClass::Guard(c2)) if c1 == c2 => {}
                    (GuardValClass::None, GuardValClass::None) => {}
                    (g1, g2) => {
                        for g in [g1, g2] {
                            if let GuardValClass::Guard(c) | GuardValClass::GuardRef(c) = g {
                                disq_cell.insert(c);
                            }
                        }
                    }
                },
                OpKind::BorrowView { root, path, .. } => {
                    if let Some(rty) = root_ty_of(func, root) {
                        let _ = audit_place_path(
                            types,
                            rty,
                            path,
                            active_rc,
                            active_cell,
                            guard_to_cell,
                            disq_rc,
                            disq_cell,
                        );
                        match classify_guard_ty(types, rty, active_cell, guard_to_cell) {
                            GuardValClass::Guard(c) => {
                                if !path.is_empty() {
                                    disq_cell.insert(c);
                                }
                            }
                            GuardValClass::GuardRef(c) => {
                                let ok =
                                    path.is_empty() || matches!(path.as_slice(), [Proj::Deref]);
                                if !ok {
                                    disq_cell.insert(c);
                                }
                            }
                            GuardValClass::None => {}
                        }
                    }
                }
                OpKind::RawView { root, path, .. } => {
                    if let Some(rty) = root_ty_of(func, root) {
                        let final_ty = audit_place_path(
                            types,
                            rty,
                            path,
                            active_rc,
                            active_cell,
                            guard_to_cell,
                            disq_rc,
                            disq_cell,
                        );
                        match classify_guard_ty(types, rty, active_cell, guard_to_cell) {
                            GuardValClass::Guard(c) | GuardValClass::GuardRef(c) => {
                                disq_cell.insert(c);
                            }
                            GuardValClass::None => {}
                        }
                        if let Some(ft) = final_ty {
                            let fp = types.peeled(ft);
                            if let Some(&owner) = guard_to_cell.get(&fp) {
                                if active_cell.contains(&owner) {
                                    disq_cell.insert(owner);
                                }
                            }
                            // Taking a raw pointer directly to `RefCell<T>` (e.g. `as_ptr` or
                            // layout-offset observation) disqualifies `RefCell<T>`.
                            if active_cell.contains(&fp) {
                                disq_cell.insert(fp);
                            }
                        }
                    }
                }
                OpKind::Cast { kind, v, from, to } => {
                    match val_guard(*v) {
                        GuardValClass::Guard(c) | GuardValClass::GuardRef(c) => {
                            disq_cell.insert(c);
                        }
                        GuardValClass::None => {}
                    }
                    match kind {
                        CastKind::Subtype
                        | CastKind::IntToInt
                        | CastKind::FloatToInt
                        | CastKind::FloatToFloat
                        | CastKind::IntToFloat => {}
                        CastKind::PointerCoercion => {
                            if !is_array_to_slice_coercion(types, *from, *to) {
                                for ty in [*from, *to] {
                                    if active_rc.contains(&ty) {
                                        disq_rc.insert(ty);
                                    }
                                    let raw_p = deref_unpeeled(types, ty);
                                    if active_rc.contains(&raw_p) {
                                        disq_rc.insert(raw_p);
                                    }
                                    let p = deref_peeled(types, ty);
                                    if active_rc.contains(&p) {
                                        disq_rc.insert(p);
                                    }
                                    if active_cell.contains(&p) {
                                        disq_cell.insert(p);
                                    }
                                    if let Some(&owner) = guard_to_cell.get(&p) {
                                        if active_cell.contains(&owner) {
                                            disq_cell.insert(owner);
                                        }
                                    }
                                }
                            }
                        }
                        CastKind::DynUpcast { .. } => {
                            for ty in [*from, *to] {
                                if active_rc.contains(&ty) {
                                    disq_rc.insert(ty);
                                }
                                let raw_p = deref_unpeeled(types, ty);
                                if active_rc.contains(&raw_p) {
                                    disq_rc.insert(raw_p);
                                }
                                let p = deref_peeled(types, ty);
                                if active_rc.contains(&p) {
                                    disq_rc.insert(p);
                                }
                                if active_cell.contains(&p) {
                                    disq_cell.insert(p);
                                }
                            }
                        }
                        CastKind::Transmute
                        | CastKind::PtrToPtr
                        | CastKind::PointerExposeProvenance
                        | CastKind::PointerWithExposedProvenance
                        | CastKind::FnPtrToPtr => {
                            type_memo.collect_mentioned_targets(
                                types,
                                *from,
                                active_rc,
                                active_cell,
                                guard_to_cell,
                                disq_rc,
                                disq_cell,
                            );
                            type_memo.collect_mentioned_targets(
                                types,
                                *to,
                                active_rc,
                                active_cell,
                                guard_to_cell,
                                disq_rc,
                                disq_cell,
                            );
                        }
                    }
                }
                OpKind::Call { callee, args, .. } => {
                    let cell_info = match callee {
                        RCallee::Direct { link_name, .. } => interns
                            .str(*link_name)
                            .and_then(|s| discovery.supported_cell_items.get(s))
                            .filter(|info| active_cell.contains(&info.cell_ty)),
                        _ => None,
                    };
                    if let Some(info) = cell_info {
                        if matches!(
                            info.op,
                            CellOpKind::Borrow | CellOpKind::BorrowMut | CellOpKind::Replace
                        ) {
                            has_active_cell_borrow = true;
                        }
                    }
                    // Verify guard values/refs only flow into supported guard ops.
                    for (idx, &arg) in args.iter().enumerate() {
                        match val_guard(arg) {
                            GuardValClass::Guard(c) => {
                                disq_cell.insert(c);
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
                                    disq_cell.insert(c);
                                }
                            }
                            GuardValClass::None => {}
                        }
                    }
                    // Verify any call producing a guard is an active `RefCell::borrow{,_mut}`.
                    if let Some(res) = op.result {
                        match val_guard(res) {
                            GuardValClass::Guard(c) => {
                                let ok = cell_info.is_some_and(|info| {
                                    info.cell_ty == c
                                        && matches!(
                                            info.op,
                                            CellOpKind::Borrow | CellOpKind::BorrowMut
                                        )
                                });
                                if !ok {
                                    disq_cell.insert(c);
                                }
                            }
                            GuardValClass::GuardRef(c) => {
                                disq_cell.insert(c);
                            }
                            GuardValClass::None => {}
                        }
                    }
                }
                OpKind::Intrinsic {
                    name: iname,
                    types: itypes,
                    args,
                    ..
                } => {
                    for &arg in args {
                        match val_guard(arg) {
                            GuardValClass::Guard(c) | GuardValClass::GuardRef(c) => {
                                disq_cell.insert(c);
                            }
                            GuardValClass::None => {}
                        }
                    }
                    let iname_str = interns.str(*iname).unwrap_or("");
                    let safe_value_intrinsic = matches!(
                        iname_str,
                        "read_via_copy"
                            | "write_via_move"
                            | "typed_swap_nonoverlapping"
                            | "size_of"
                            | "min_align_of"
                            | "align_of"
                            | "needs_drop"
                            | "type_id"
                            | "type_name"
                            | "black_box"
                            | "forget"
                    );
                    if !safe_value_intrinsic {
                        for &t in itypes {
                            type_memo.collect_mentioned_targets(
                                types,
                                t,
                                active_rc,
                                active_cell,
                                guard_to_cell,
                                disq_rc,
                                disq_cell,
                            );
                        }
                        for &a in args {
                            if let Some(at) = func.ty(a) {
                                type_memo.collect_mentioned_targets(
                                    types,
                                    at,
                                    active_rc,
                                    active_cell,
                                    guard_to_cell,
                                    disq_rc,
                                    disq_cell,
                                );
                            }
                        }
                        if let Some(rt) = op.result.and_then(|r| func.ty(r)) {
                            type_memo.collect_mentioned_targets(
                                types,
                                rt,
                                active_rc,
                                active_cell,
                                guard_to_cell,
                                disq_rc,
                                disq_cell,
                            );
                        }
                    }
                }
                OpKind::Host { args, .. } => {
                    for &a in args {
                        if let Some(at) = func.ty(a) {
                            type_memo.collect_mentioned_targets(
                                types,
                                at,
                                active_rc,
                                active_cell,
                                guard_to_cell,
                                disq_rc,
                                disq_cell,
                            );
                        }
                    }
                    if let Some(rt) = op.result.and_then(|r| func.ty(r)) {
                        type_memo.collect_mentioned_targets(
                            types,
                            rt,
                            active_rc,
                            active_cell,
                            guard_to_cell,
                            disq_rc,
                            disq_cell,
                        );
                    }
                }
                OpKind::Drop { root, path, glue } => {
                    if let Some(rty) = root_ty_of(func, root) {
                        let _ = audit_place_path(
                            types,
                            rty,
                            path,
                            active_rc,
                            active_cell,
                            guard_to_cell,
                            disq_rc,
                            disq_cell,
                        );
                        match classify_guard_ty(types, rty, active_cell, guard_to_cell) {
                            GuardValClass::Guard(c) => {
                                let ok = path.is_empty()
                                    && matches!(glue, DropGlue::Direct(d) if interns
                                    .str(d.link_name)
                                    .and_then(|s| discovery.supported_cell_items.get(s))
                                    .is_some_and(|info| {
                                        info.cell_ty == c
                                            && info.op == CellOpKind::GuardDropGlue
                                    }));
                                if !ok {
                                    disq_cell.insert(c);
                                }
                            }
                            GuardValClass::GuardRef(c) => {
                                disq_cell.insert(c);
                            }
                            GuardValClass::None => {}
                        }
                    }
                }
                OpKind::Assert { cond, .. } => match val_guard(*cond) {
                    GuardValClass::Guard(c) | GuardValClass::GuardRef(c) => {
                        disq_cell.insert(c);
                    }
                    GuardValClass::None => {}
                },
            }
        }
        match &block.term {
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) | RTerm::Switch { scrut: v, .. } => {
                match val_guard(*v) {
                    GuardValClass::Guard(c) | GuardValClass::GuardRef(c) => {
                        disq_cell.insert(c);
                    }
                    GuardValClass::None => {}
                }
            }
            _ => {}
        }
    }

    // 3. Forward CFG worklist for guard-overlap / re-entrancy checking (only when this function
    //    actually borrows an active `RefCell<T>`).
    if has_active_cell_borrow {
        check_func_guard_overlap(
            func,
            interns,
            table,
            reachable,
            heap,
            discovery,
            active_rc,
            active_cell,
            effects,
            disq_cell,
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "CFG dataflow checks borrow overlap against interprocedural effect summaries"
)]
fn check_func_guard_overlap(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    discovery: &Discovery,
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
    effects: &CallEffects,
    disq_cell: &mut BTreeSet<TypeId>,
) {
    let n_blocks = func.blocks.len();
    if n_blocks == 0 {
        return;
    }
    let mut entry_states: Vec<Option<GuardFlowState>> = vec![None; n_blocks];
    entry_states[0] = Some(GuardFlowState::default());
    let mut queue: VecDeque<usize> = VecDeque::from([0usize]);
    let mut in_queue: Vec<bool> = vec![false; n_blocks];
    in_queue[0] = true;

    let check_call_conflict = |state: &GuardFlowState,
                               callee_shared: Option<&BTreeSet<TypeId>>,
                               callee_excl: Option<&BTreeSet<TypeId>>,
                               callee_opaque: bool,
                               disq_cell: &mut BTreeSet<TypeId>| {
        if state.active.is_empty() {
            return;
        }
        for tok in &state.active {
            if disq_cell.contains(&tok.cell_ty) {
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
                disq_cell.insert(tok.cell_ty);
            }
        }
    };

    let check_op_conflicts = |bi: usize,
                              oi: usize,
                              op: &Op,
                              state: &GuardFlowState,
                              disq_cell: &mut BTreeSet<TypeId>| {
        match &op.kind {
            OpKind::Call { callee, .. } => match callee {
                RCallee::Direct { link_name, .. } => {
                    let Some(s) = interns.str(*link_name) else {
                        check_call_conflict(state, None, None, true, disq_cell);
                        return;
                    };
                    if let Some(info) = discovery.supported_rc_items.get(s) {
                        if active_rc.contains(&info.rc_ty) {
                            return;
                        }
                    }
                    if let Some(info) = discovery.supported_cell_items.get(s) {
                        if active_cell.contains(&info.cell_ty) {
                            match info.op {
                                CellOpKind::Borrow => {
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
                                        disq_cell.insert(info.cell_ty);
                                    }
                                }
                                CellOpKind::BorrowMut | CellOpKind::Replace => {
                                    if state.active.iter().any(|t| t.cell_ty == info.cell_ty) {
                                        disq_cell.insert(info.cell_ty);
                                    }
                                }
                                CellOpKind::New
                                | CellOpKind::IntoInner
                                | CellOpKind::GetMut
                                | CellOpKind::RefDeref
                                | CellOpKind::RefMutDeref
                                | CellOpKind::RefMutDerefMut
                                | CellOpKind::GuardDropGlue => {}
                                CellOpKind::DropGlue => {
                                    let c_shared = effects.shared.get(s);
                                    let c_excl = effects.exclusive.get(s);
                                    let c_opaque = effects.opaque.contains(s);
                                    check_call_conflict(
                                        state, c_shared, c_excl, c_opaque, disq_cell,
                                    );
                                }
                            }
                            return;
                        }
                    }
                    if let Some(target) = reachable.get(s) {
                        check_call_conflict(
                            state,
                            effects.shared.get(target),
                            effects.exclusive.get(target),
                            effects.opaque.contains(target),
                            disq_cell,
                        );
                    } else if !table.get(s).is_some_and(|callee_item| {
                        crate::analysis::heap::is_dead_native_hook_item(heap, callee_item)
                    }) {
                        check_call_conflict(state, None, None, true, disq_cell);
                    }
                }
                RCallee::Runtime { .. } | RCallee::Nop => {}
                RCallee::Indirect { .. } | RCallee::Virtual { .. } | RCallee::Foreign { .. } => {
                    check_call_conflict(state, None, None, true, disq_cell);
                }
            },
            OpKind::Drop { glue, .. } => match glue {
                DropGlue::None => {}
                DropGlue::Direct(d) => {
                    let Some(s) = interns.str(d.link_name) else {
                        check_call_conflict(state, None, None, true, disq_cell);
                        return;
                    };
                    if let Some(info) = discovery.supported_cell_items.get(s) {
                        if active_cell.contains(&info.cell_ty)
                            && info.op == CellOpKind::GuardDropGlue
                        {
                            return;
                        }
                    }
                    if let Some(info) = discovery.supported_rc_items.get(s) {
                        if active_rc.contains(&info.rc_ty) {
                            return;
                        }
                    }
                    if let Some(target) = reachable.get(s) {
                        check_call_conflict(
                            state,
                            effects.shared.get(target),
                            effects.exclusive.get(target),
                            effects.opaque.contains(target),
                            disq_cell,
                        );
                    } else {
                        check_call_conflict(state, None, None, true, disq_cell);
                    }
                }
                DropGlue::Dynamic => {
                    check_call_conflict(state, None, None, true, disq_cell);
                }
            },
            OpKind::Host { .. } => {
                check_call_conflict(state, None, None, true, disq_cell);
            }
            OpKind::Intrinsic {
                name: iname,
                fallback,
                ..
            } => {
                let iname_str = interns.str(*iname).unwrap_or("");
                if is_pure_non_borrowing_intrinsic(iname_str) {
                    return;
                }
                if let Some(d) = fallback {
                    if let Some(target) = interns.str(d.link_name).and_then(|s| reachable.get(s)) {
                        check_call_conflict(
                            state,
                            effects.shared.get(target),
                            effects.exclusive.get(target),
                            effects.opaque.contains(target),
                            disq_cell,
                        );
                        return;
                    }
                }
                check_call_conflict(state, None, None, true, disq_cell);
            }
            _ => {}
        }
    };

    let apply_op_state = |bi: usize,
                          oi: usize,
                          op: &Op,
                          state: &mut GuardFlowState,
                          disq_cell: &mut BTreeSet<TypeId>| {
        match &op.kind {
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } => {
                if let Some(info) = interns
                    .str(*link_name)
                    .and_then(|s| discovery.supported_cell_items.get(s))
                    .filter(|info| active_cell.contains(&info.cell_ty))
                {
                    if matches!(info.op, CellOpKind::Borrow | CellOpKind::BorrowMut) {
                        let tok = GuardToken {
                            block: bi as u32,
                            op_idx: oi as u32,
                            cell_ty: info.cell_ty,
                            is_mut: info.op == CellOpKind::BorrowMut,
                        };
                        state.active.insert(tok);
                        if let Some(res) = op.result {
                            state
                                .roots
                                .insert(GuardLoc::Value(res), RootTokenState::One(tok));
                        } else {
                            // Discarded guard without drop -> fail closed.
                            disq_cell.insert(info.cell_ty);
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
            OpKind::CellAlloc(cell) => {
                if let Some(st) = state.roots.remove(&GuardLoc::Cell(*cell)) {
                    match st {
                        RootTokenState::One(tok) if state.active.contains(&tok) => {
                            disq_cell.insert(tok.cell_ty);
                        }
                        RootTokenState::Ambiguous => {
                            for tok in &state.active {
                                disq_cell.insert(tok.cell_ty);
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
                            disq_cell.insert(tok.cell_ty);
                        }
                        RootTokenState::Ambiguous => {
                            for tok in &state.active {
                                disq_cell.insert(tok.cell_ty);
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
            } if path.is_empty() => {
                if let Some(info) = interns
                    .str(d.link_name)
                    .and_then(|s| discovery.supported_cell_items.get(s))
                    .filter(|info| {
                        active_cell.contains(&info.cell_ty) && info.op == CellOpKind::GuardDropGlue
                    })
                {
                    let loc = match root {
                        Root::Value(v) => GuardLoc::Value(*v),
                        Root::Cell(c) => GuardLoc::Cell(*c),
                    };
                    match state.roots.get(&loc).copied() {
                        Some(RootTokenState::One(tok)) if tok.cell_ty == info.cell_ty => {
                            state.active.remove(&tok);
                        }
                        _ => {
                            disq_cell.insert(info.cell_ty);
                        }
                    }
                }
            }
            _ => {}
        }
    };

    let propagate = |target: &BlockTarget,
                     edge_state: &GuardFlowState,
                     entry_states: &mut [Option<GuardFlowState>],
                     queue: &mut VecDeque<usize>,
                     in_queue: &mut [bool]| {
        let idx = target.block.0 as usize;
        let mapped = edge_state.map_edge(&func.blocks[target.block].params, &target.args);
        let changed = match &mut entry_states[idx] {
            None => {
                entry_states[idx] = Some(mapped);
                true
            }
            Some(existing) => existing.join_from(&mapped),
        };
        if changed && !in_queue[idx] {
            in_queue[idx] = true;
            queue.push_back(idx);
        }
    };

    while let Some(bi) = queue.pop_front() {
        in_queue[bi] = false;
        let Some(mut state) = entry_states[bi].clone() else {
            continue;
        };
        let block = &func.blocks[RBlockId(bi as u32)];
        for (oi, op) in block.plain_ops.iter().enumerate() {
            check_op_conflicts(bi, oi, op, &state, disq_cell);
            apply_op_state(bi, oi, op, &mut state, disq_cell);
        }
        let invoke_oi = block.plain_ops.len();
        match &block.term {
            RTerm::Goto(target) => {
                propagate(target, &state, &mut entry_states, &mut queue, &mut in_queue);
            }
            RTerm::Switch { cases, default, .. } => {
                for c in cases {
                    propagate(
                        &c.target,
                        &state,
                        &mut entry_states,
                        &mut queue,
                        &mut in_queue,
                    );
                }
                propagate(
                    default,
                    &state,
                    &mut entry_states,
                    &mut queue,
                    &mut in_queue,
                );
            }
            RTerm::Invoke { op, normal, unwind } => {
                let raw_op = op.as_op();
                check_op_conflicts(bi, invoke_oi, raw_op, &state, disq_cell);
                // Unwind edge sees pre-op state (a throwing borrow did NOT acquire a guard;
                // a throwing drop conservatively retains the guard).
                propagate(unwind, &state, &mut entry_states, &mut queue, &mut in_queue);
                apply_op_state(bi, invoke_oi, raw_op, &mut state, disq_cell);
                propagate(normal, &state, &mut entry_states, &mut queue, &mut in_queue);
            }
            RTerm::Return(_) | RTerm::Throw(_) => {
                for tok in &state.active {
                    disq_cell.insert(tok.cell_ty);
                }
            }
            RTerm::Unreachable => {}
        }
    }
}

fn build_rc_native_body(cand: &RcCandidate, op: RcOpKind) -> NativeBody {
    let p0 = "$native0".to_owned();
    let arg0 = jsast::id("$native0");
    match op {
        RcOpKind::New => {
            let target = if cand.payload_indirect {
                arg0
            } else if cand.payload_zst {
                ptr::slot(jsast::array(vec![jsast::undefined()]), jsast::num(0))
            } else {
                ptr::slot(jsast::array(vec![arg0]), jsast::num(0))
            };
            let ret = if cand.rc_direct {
                target
            } else {
                jsast::object_of(vec![("ptr", target)])
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(ret)],
            }
        }
        RcOpKind::Clone => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(if cand.rc_direct {
                jsast::index(ptr::slot_buf(arg0.clone()), ptr::slot_off(arg0))
            } else {
                jsast::object_of(vec![("ptr", jsast::member(arg0, "ptr"))])
            })],
        },
        RcOpKind::Deref => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(if cand.rc_direct {
                jsast::index(ptr::slot_buf(arg0.clone()), ptr::slot_off(arg0))
            } else {
                jsast::member(arg0, "ptr")
            })],
        },
        RcOpKind::Drop | RcOpKind::DropGlue => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret_void()],
        },
    }
}

fn build_cell_native_body(cand: &CellCandidate, op: CellOpKind, drop_is_noop: bool) -> NativeBody {
    let p0 = "$native0".to_owned();
    let arg0 = jsast::id("$native0");
    let deref_expr = |recv: jsast::Expr| {
        if cand.payload_indirect {
            jsast::member(recv, "value")
        } else {
            ptr::slot(recv, jsast::string("value"))
        }
    };
    match op {
        CellOpKind::New => {
            let val = if cand.payload_zst {
                jsast::undefined()
            } else {
                arg0
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(jsast::object_of(vec![("value", val)]))],
            }
        }
        CellOpKind::Borrow | CellOpKind::BorrowMut => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(arg0)],
        },
        CellOpKind::IntoInner => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(jsast::member(arg0, "value"))],
        },
        CellOpKind::GetMut
        | CellOpKind::RefDeref
        | CellOpKind::RefMutDeref
        | CellOpKind::RefMutDerefMut => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(deref_expr(arg0))],
        },
        CellOpKind::Replace => {
            let new_val = if cand.payload_zst {
                jsast::undefined()
            } else {
                jsast::id("$native1")
            };
            NativeBody {
                parameters: vec![p0, "$native1".to_owned()],
                statements: vec![
                    jsast::const_("$old", jsast::member(arg0.clone(), "value")),
                    jsast::expr_stmt(jsast::assign(
                        jsast::AssignTarget::member(arg0, "value"),
                        new_val,
                    )),
                    jsast::ret(jsast::id("$old")),
                ],
            }
        }
        CellOpKind::GuardDropGlue => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret_void()],
        },
        CellOpKind::DropGlue => {
            if drop_is_noop {
                NativeBody {
                    parameters: vec![p0],
                    statements: vec![jsast::ret_void()],
                }
            } else {
                let glue = cand
                    .elem_drop_glue
                    .as_ref()
                    .expect("invariant: non-noop RefCell drop glue must have elem_drop_glue");
                NativeBody {
                    parameters: vec![p0],
                    statements: vec![
                        jsast::expr_stmt(jsast::call(
                            jsast::id(glue.as_str()),
                            vec![deref_expr(arg0)],
                        )),
                        jsast::ret_void(),
                    ],
                }
            }
        }
    }
}

/// Runs the joint `cell_form` + `rcfree` whole-type planner and commits surviving `Rc`/`Arc` and
/// `RefCell` replacements directly into `outcome`.
#[expect(
    clippy::too_many_lines,
    reason = "joint monotone fixpoint and NativeBody/inline-op commitment for Rc/Arc and RefCell"
)]
pub(crate) fn plan_and_commit<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    default_allocator: bool,
    outcome: &mut ReprOutcome,
) {
    if !cx.opts.is_optimized() || rc_cell_disabled() {
        return;
    }

    let mut discovery = discover_candidates(table, live, cx, default_allocator, &outcome.bodies);
    if discovery.rc_candidates.is_empty() && discovery.cell_candidates.is_empty() {
        return;
    }

    // Joint monotone fixpoint over `rc_candidates` and `cell_candidates`.
    let (final_reachable, final_cell_drop_noop) = loop {
        let active_rc: BTreeSet<TypeId> = discovery
            .rc_candidates
            .iter()
            .filter_map(|(&ty, c)| c.state.is_active().then_some(ty))
            .collect();
        let active_cell: BTreeSet<TypeId> = discovery
            .cell_candidates
            .iter()
            .filter_map(|(&ty, c)| c.state.is_active().then_some(ty))
            .collect();

        if active_rc.is_empty() && active_cell.is_empty() {
            break (BTreeSet::new(), BTreeSet::new());
        }

        let mut demoted = false;

        // 1. Coinductive payload drop-free check for active `Rc`/`Arc` and `RefCell` drop elision.
        let mut cell_drop_is_noop: BTreeSet<TypeId> = BTreeSet::new();
        for (&rc_ty, cand) in &mut discovery.rc_candidates {
            if !cand.state.is_active() {
                continue;
            }
            let sample_types = discovery
                .supported_rc_items
                .iter()
                .filter(|(_, info)| info.rc_ty == rc_ty)
                .filter_map(|(n, _)| table.get(n)?.jir.interns())
                .find(|interns| interns.types.get(cand.payload_ty).is_some());
            let Some(interns) = sample_types else {
                cand.state = PlanState::Declined("legality.missing-jir missing Rc payload type");
                demoted = true;
                continue;
            };
            if !payload_is_drop_free(
                &interns.types,
                cand.payload_ty,
                &active_rc,
                default_allocator,
                cx.heap,
            ) {
                cand.state =
                    PlanState::Declined("legality.observable-drop Rc payload has observable Drop");
                demoted = true;
            }
        }
        for (&cell_ty, cand) in &mut discovery.cell_candidates {
            if !cand.state.is_active() {
                continue;
            }
            if !cand.payload_needs_drop {
                cell_drop_is_noop.insert(cell_ty);
                continue;
            }
            let sample_types = discovery
                .supported_cell_items
                .iter()
                .filter(|(_, info)| info.cell_ty == cell_ty)
                .filter_map(|(n, _)| table.get(n)?.jir.interns())
                .find(|interns| interns.types.get(cand.payload_ty).is_some());
            if let Some(interns) = sample_types {
                if payload_is_drop_free(
                    &interns.types,
                    cand.payload_ty,
                    &active_rc,
                    default_allocator,
                    cx.heap,
                ) {
                    cell_drop_is_noop.insert(cell_ty);
                    continue;
                }
            }
            if cand.elem_drop_glue.is_none() {
                cand.state =
                    PlanState::Declined("legality.drop-glue missing RefCell payload drop glue");
                demoted = true;
            }
        }
        if demoted {
            continue;
        }

        // 2. Reachability excluding active `Rc`/`RefCell` bodies and committed `outcome.bodies`.
        let reachable = reachable_excluding_active(
            table,
            funcs,
            live,
            cx,
            &outcome.bodies,
            &discovery,
            &active_rc,
            &active_cell,
            &cell_drop_is_noop,
        );

        // 3. Interprocedural call-effect summary (only needed when at least one `RefCell` is active).
        let effects = if active_cell.is_empty() {
            CallEffects::default()
        } else {
            compute_call_effects(
                table,
                funcs,
                &reachable,
                cx,
                &outcome.bodies,
                &discovery,
                &active_rc,
                &active_cell,
                &cell_drop_is_noop,
            )
        };

        // 4. Audit every reachable item.
        let mut disq_rc: BTreeSet<TypeId> = BTreeSet::new();
        let mut disq_cell: BTreeSet<TypeId> = BTreeSet::new();
        let mut type_memo = RcCellTypeMemo::default();
        let heap = cx.heap;

        for name in &reachable {
            if disq_rc.len() == active_rc.len() && disq_cell.len() == active_cell.len() {
                break;
            }
            let Some(item) = table.get(name) else {
                continue;
            };
            let Some(interns) = item.jir.interns() else {
                continue;
            };
            let types = &interns.types;

            if item.linkage.is_exported() || item.linkage.is_root() {
                if let Some(body) = item.jir.body_ref() {
                    if let Some(sig) = body.fn_signature() {
                        for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                            type_memo.collect_mentioned_targets(
                                types,
                                ty,
                                &active_rc,
                                &active_cell,
                                &discovery.guard_to_cell,
                                &mut disq_rc,
                                &mut disq_cell,
                            );
                        }
                    } else if let Some(st) = body.as_static() {
                        type_memo.collect_mentioned_targets(
                            types,
                            st.ty,
                            &active_rc,
                            &active_cell,
                            &discovery.guard_to_cell,
                            &mut disq_rc,
                            &mut disq_cell,
                        );
                    } else if let Some(vt) = body.as_vtable() {
                        type_memo.collect_mentioned_targets(
                            types,
                            vt.concrete,
                            &active_rc,
                            &active_cell,
                            &discovery.guard_to_cell,
                            &mut disq_rc,
                            &mut disq_cell,
                        );
                    }
                }
            }

            if discovery
                .supported_rc_items
                .get(name)
                .is_some_and(|info| active_rc.contains(&info.rc_ty))
                || discovery
                    .supported_cell_items
                    .get(name)
                    .is_some_and(|info| active_cell.contains(&info.cell_ty))
                || outcome.bodies.contains_key(name)
                || crate::analysis::heap::is_dead_native_hook_item(heap, item)
                || crate::analysis::heap::native_vec_drop_glue_elem(heap, item).is_some()
            {
                continue;
            }

            let func: &Func = match funcs.get(name) {
                Some(Ok(func)) => func.borrow(),
                _ => {
                    if let Some(body) = item.jir.body() {
                        match body {
                            Body::Static(st) => {
                                if st.mutable || !const_tree_is_rc_cell_free(&st.init) {
                                    type_memo.collect_mentioned_targets(
                                        types,
                                        st.ty,
                                        &active_rc,
                                        &active_cell,
                                        &discovery.guard_to_cell,
                                        &mut disq_rc,
                                        &mut disq_cell,
                                    );
                                }
                            }
                            Body::Vtable(vt) => {
                                if active_rc.contains(&vt.concrete) {
                                    disq_rc.insert(vt.concrete);
                                }
                                let p = types.peeled(vt.concrete);
                                if active_rc.contains(&p) {
                                    disq_rc.insert(p);
                                }
                                if active_cell.contains(&p) {
                                    disq_cell.insert(p);
                                }
                                if let Some(&owner) = discovery.guard_to_cell.get(&p) {
                                    if active_cell.contains(&owner) {
                                        disq_cell.insert(owner);
                                    }
                                }
                                let method_ok = |s: &str| {
                                    let Some(t) = reachable.get(s) else {
                                        return false;
                                    };
                                    outcome.bodies.contains_key(t)
                                        || discovery
                                            .supported_rc_items
                                            .get(t)
                                            .is_some_and(|i| active_rc.contains(&i.rc_ty))
                                        || discovery
                                            .supported_cell_items
                                            .get(t)
                                            .is_some_and(|i| active_cell.contains(&i.cell_ty))
                                        || funcs.get(t).is_some_and(Result::is_ok)
                                };
                                let all_ok = vt.drop_in_place.as_ref().is_none_or(|d| {
                                    interns.str(d.link_name).is_some_and(method_ok)
                                }) && vt.methods.iter().all(|m| match m {
                                    VtableMethod::Vacant | VtableMethod::TraitVPtr(_) => true,
                                    VtableMethod::Method(r) => {
                                        interns.str(r.link_name).is_some_and(method_ok)
                                    }
                                });
                                if !all_ok {
                                    type_memo.collect_mentioned_targets(
                                        types,
                                        vt.concrete,
                                        &active_rc,
                                        &active_cell,
                                        &discovery.guard_to_cell,
                                        &mut disq_rc,
                                        &mut disq_cell,
                                    );
                                }
                            }
                            Body::Function(fn_body) => {
                                for &ty in fn_body
                                    .signature
                                    .arguments
                                    .iter()
                                    .chain(std::iter::once(&fn_body.signature.result))
                                    .chain(fn_body.locals.iter().map(|l| &l.ty))
                                {
                                    type_memo.collect_mentioned_targets(
                                        types,
                                        ty,
                                        &active_rc,
                                        &active_cell,
                                        &discovery.guard_to_cell,
                                        &mut disq_rc,
                                        &mut disq_cell,
                                    );
                                }
                            }
                        }
                    }
                    continue;
                }
            };

            audit_function(
                func,
                interns,
                table,
                &reachable,
                heap,
                &discovery,
                &active_rc,
                &active_cell,
                &effects,
                &mut type_memo,
                &mut disq_rc,
                &mut disq_cell,
            );
        }

        for ty in disq_rc {
            if let Some(cand) = discovery.rc_candidates.get_mut(&ty) {
                if cand.state.is_active() {
                    cand.state = PlanState::Declined(
                        "legality.rc-observed Rc/Arc observed by unsupported op, cast, or escape",
                    );
                    demoted = true;
                }
            }
        }
        for ty in disq_cell {
            if let Some(cand) = discovery.cell_candidates.get_mut(&ty) {
                if cand.state.is_active() {
                    cand.state = PlanState::Declined(
                        "legality.refcell-overlap RefCell observed by unsupported op, escaping guard, or overlapping borrow",
                    );
                    demoted = true;
                }
            }
        }

        if !demoted {
            break (reachable, cell_drop_is_noop);
        }
    };

    // Commit surviving `rcfree` candidates.
    let mut rc_items_by_ty: BTreeMap<TypeId, Vec<(JsName, RcOpKind)>> = BTreeMap::new();
    for name in &final_reachable {
        if let Some(info) = discovery.supported_rc_items.get(name) {
            rc_items_by_ty
                .entry(info.rc_ty)
                .or_default()
                .push((name.clone(), info.op));
        }
    }
    for (&rc_ty, cand) in &discovery.rc_candidates {
        let items_for_ty = rc_items_by_ty.get(&rc_ty);
        let subject = format!(
            "{}#{:016x}",
            if cand.is_arc { "Arc" } else { "Rc" },
            rc_ty.0 as u64
        );
        let alternatives = vec!["baseline".to_owned(), "rcfree".to_owned()];
        match cand.state {
            PlanState::Active => {
                let Some(items_list) = items_for_ty.filter(|v| !v.is_empty()) else {
                    continue;
                };
                let mut touched_set = BTreeSet::new();
                for (name, op) in items_list {
                    let body = build_rc_native_body(cand, *op);
                    outcome.bodies.insert(name.clone(), body);
                    outcome.touched.insert(name.clone());
                    touched_set.insert(name.clone());
                    if let Some(std_op) = op.as_std_op() {
                        outcome.rc_cell_ops.insert(
                            name.clone(),
                            RcCellInlineOp {
                                op: std_op,
                                payload_indirect: cand.payload_indirect,
                                payload_zst: cand.payload_zst,
                                rc_direct: cand.rc_direct,
                            },
                        );
                    }
                    if matches!(op, RcOpKind::Drop | RcOpKind::DropGlue) {
                        outcome.noop_drop_glues.insert(name.clone());
                    }
                }
                outcome.committed_native_types.insert(rc_ty);
                outcome.committed_rc_cell_types.insert(rc_ty);
                outcome.block.committed += 1;
                outcome.block.decisions.push(ReprDecision::committed(
                    subject,
                    "rcfree",
                    "rcfree",
                    alternatives,
                    touched_set,
                ));
            }
            PlanState::Declined(reason) => {
                let items_set: BTreeSet<JsName> = items_for_ty
                    .into_iter()
                    .flatten()
                    .map(|(n, _)| n.clone())
                    .collect();
                outcome.block.decisions.push(ReprDecision::declined(
                    subject,
                    "rcfree",
                    reason.to_owned(),
                    alternatives,
                    items_set,
                ));
            }
        }
    }

    // Commit surviving `cell_form` candidates.
    let mut cell_items_by_ty: BTreeMap<TypeId, Vec<(JsName, CellOpKind)>> = BTreeMap::new();
    for name in &final_reachable {
        if let Some(info) = discovery.supported_cell_items.get(name) {
            cell_items_by_ty
                .entry(info.cell_ty)
                .or_default()
                .push((name.clone(), info.op));
        }
    }
    for (&cell_ty, cand) in &discovery.cell_candidates {
        let items_for_ty = cell_items_by_ty.get(&cell_ty);
        let subject = format!("RefCell#{:016x}", cell_ty.0 as u64);
        let alternatives = vec!["baseline".to_owned(), "cell_form".to_owned()];
        match cand.state {
            PlanState::Active => {
                let Some(items_list) = items_for_ty.filter(|v| !v.is_empty()) else {
                    continue;
                };
                let drop_is_noop = final_cell_drop_noop.contains(&cell_ty);
                let mut touched_set = BTreeSet::new();
                for (name, op) in items_list {
                    let body = build_cell_native_body(cand, *op, drop_is_noop);
                    outcome.bodies.insert(name.clone(), body);
                    outcome.touched.insert(name.clone());
                    touched_set.insert(name.clone());
                    if let Some(std_op) = op.as_std_op() {
                        outcome.rc_cell_ops.insert(
                            name.clone(),
                            RcCellInlineOp {
                                op: std_op,
                                payload_indirect: cand.payload_indirect,
                                payload_zst: cand.payload_zst,
                                rc_direct: false,
                            },
                        );
                    }
                    if *op == CellOpKind::GuardDropGlue
                        || (*op == CellOpKind::DropGlue && drop_is_noop)
                    {
                        outcome.noop_drop_glues.insert(name.clone());
                    }
                }
                outcome.committed_native_types.insert(cell_ty);
                outcome.committed_rc_cell_types.insert(cell_ty);
                for &g_ty in &cand.guard_tys {
                    outcome.committed_native_types.insert(g_ty);
                    outcome.committed_rc_cell_types.insert(g_ty);
                }
                outcome.block.committed += 1;
                outcome.block.decisions.push(ReprDecision::committed(
                    subject,
                    "cell_form",
                    "cell_form",
                    alternatives,
                    touched_set,
                ));
            }
            PlanState::Declined(reason) => {
                let items_set: BTreeSet<JsName> = items_for_ty
                    .into_iter()
                    .flatten()
                    .map(|(n, _)| n.clone())
                    .collect();
                outcome.block.decisions.push(ReprDecision::declined(
                    subject,
                    "cell_form",
                    reason.to_owned(),
                    alternatives,
                    items_set,
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::heap::HeapPlan;
    use crate::item::Linkage as ItemLinkage;
    use crate::lower::js::host::DropGlueIndex;
    use crate::opts::Opts;
    use mires_jir_ssa::repr::FuncBuilder;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::AllocatorProvider;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, DefinitionId, DirectItemRef, DropGlueLoop, FnBody, InlineHint,
        ItemId, Signature,
    };
    use mires_object::jir::types::{
        AdtMeta, DropKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
        PointerForm, TypeDescriptor,
    };
    use mires_object::object::ItemKind;

    const O: OriginId = OriginId(0);

    fn mk_desc(
        id: u128,
        kind: TypeKind,
        size: u64,
        is_indirect: bool,
        drop: DropKind,
    ) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        let align = std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap();
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, align).with_drop(drop),
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        }
    }

    fn mk_ref(interns: &mut Interns, id: u128, pointee: TypeId, mutable: bool) -> TypeId {
        let mut r = mk_desc(
            id,
            TypeKind::Reference { pointee, mutable },
            4,
            false,
            DropKind::None,
        );
        r.js.pointer_form = Some(PointerForm::Slot);
        interns.types.insert(r);
        TypeId(id)
    }

    fn mk_sig(arguments: Vec<TypeId>, result: TypeId, caller_location: bool) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: u16::try_from(arguments.len() + usize::from(caller_location)).unwrap(),
                spread: None,
                caller_location,
                inline: InlineHint::None,
            },
            arguments,
            result,
        }
    }

    fn mk_item_id(h: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: u128::from(h),
        }
    }

    fn mk_direct_ref(interns: &mut Interns, name: &str, h: u64) -> DirectItemRef {
        DirectItemRef {
            item: mk_item_id(h),
            link_name: interns.intern_str(name),
        }
    }

    fn mk_item(
        name: &str,
        id_hash: u64,
        interns: &Interns,
        semantic: BodySemantic,
        sig: Signature,
        refs: Vec<&str>,
        root: bool,
    ) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: refs
                .into_iter()
                .map(|r| JsName::new(r.to_owned()))
                .collect(),
            zombies: Vec::new(),
            linkage: if root {
                ItemLinkage::rooted(name.into())
            } else {
                ItemLinkage::internal()
            },
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from(name),
                    Some(mk_item_id(id_hash)),
                ),
                Body::Function(FnBody {
                    item: mk_item_id(id_hash),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic,
                    signature: sig,
                }),
                crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                std::sync::Arc::new(interns.clone()),
            ),
        }
    }

    fn mk_rc_ty(interns: &mut Interns, id: u128, payload: TypeId) -> TypeId {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id as u64,
                },
                args: vec![payload],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            4,
            true,
            DropKind::Own,
        );
        d.adt_meta_mut().unwrap().candidate = RepresentationCandidate::Rc;
        d.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        interns.types.insert(d);
        TypeId(id)
    }

    fn mk_refcell_bundle(
        interns: &mut Interns,
        base: u128,
        payload: TypeId,
    ) -> (TypeId, TypeId, TypeId) {
        let cell_drop = if interns
            .types
            .get(payload)
            .is_some_and(|d| d.layout.needs_drop())
        {
            DropKind::Structural
        } else {
            DropKind::None
        };
        let cell_ty = TypeId(base);
        let mut cell = mk_desc(
            base,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: base as u64,
                },
                args: vec![payload],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            8,
            true,
            cell_drop,
        );
        cell.adt_meta_mut().unwrap().candidate = RepresentationCandidate::RefCell;
        interns.types.insert(cell);

        let guard_ty = TypeId(base + 1);
        let mut guard = mk_desc(
            base + 1,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: (base + 1) as u64,
                },
                args: vec![payload],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            8,
            true,
            DropKind::Structural,
        );
        guard.adt_meta_mut().unwrap().candidate = RepresentationCandidate::RefCellRef;
        interns.types.insert(guard);

        let guard_mut_ty = TypeId(base + 2);
        let mut guard_mut = mk_desc(
            base + 2,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: (base + 2) as u64,
                },
                args: vec![payload],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            8,
            true,
            DropKind::Structural,
        );
        guard_mut.adt_meta_mut().unwrap().candidate = RepresentationCandidate::RefCellRefMut;
        interns.types.insert(guard_mut);

        (cell_ty, guard_ty, guard_mut_ty)
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "synthetic JIR fixture covering drop-free, observable-drop, and field-observed Rc cases"
    )]
    fn rcfree_commits_drop_free_payload_and_declines_observable_drop_or_field_obs() {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let i32_ty = TypeId(2);
        let drop_ty = TypeId(3);
        interns.types.insert(mk_desc(
            1,
            TypeKind::Tuple(vec![]),
            0,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 3,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            4,
            true,
            DropKind::Own,
        ));

        let rc_ok = mk_rc_ty(&mut interns, 10, i32_ty);
        let rc_ok_ref = mk_ref(&mut interns, 11, rc_ok, false);
        let rc_ok_mut = mk_ref(&mut interns, 12, rc_ok, true);
        let i32_ref = mk_ref(&mut interns, 13, i32_ty, false);

        let rc_drop = mk_rc_ty(&mut interns, 20, drop_ty);
        let rc_drop_mut = mk_ref(&mut interns, 21, rc_drop, true);

        let rc_obs = mk_rc_ty(&mut interns, 30, i32_ty);
        let rc_obs_ref = mk_ref(&mut interns, 31, rc_obs, false);
        let rc_obs_mut = mk_ref(&mut interns, 32, rc_obs, true);

        let d_new = mk_direct_ref(&mut interns, "rc_ok_new", 101);
        let d_clone = mk_direct_ref(&mut interns, "rc_ok_clone", 102);
        let d_deref = mk_direct_ref(&mut interns, "rc_ok_deref", 103);
        let d_dg = mk_direct_ref(&mut interns, "rc_ok_dg", 104);
        let d_drop_new = mk_direct_ref(&mut interns, "rc_drop_new", 201);
        let d_obs_new = mk_direct_ref(&mut interns, "rc_obs_new", 301);
        let d_obs_sc = mk_direct_ref(&mut interns, "rc_obs_strong_count", 302);

        let entry_sig = mk_sig(vec![], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let b0 = FuncBuilder::ENTRY;
        let c42 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 }),
            i32_ty,
            O,
        );
        let r1 = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_new.item,
                    link_name: d_new.link_name,
                },
                args: vec![c42],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
            },
            rc_ok,
            O,
        );
        let r1_ref = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(r1),
                path: vec![],
                mutable: false,
            },
            rc_ok_ref,
            O,
        );
        let r2 = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_clone.item,
                    link_name: d_clone.link_name,
                },
                args: vec![r1_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcClone),
            },
            rc_ok,
            O,
        );
        let _ = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_deref.item,
                    link_name: d_deref.link_name,
                },
                args: vec![r1_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            i32_ref,
            O,
        );
        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(r2),
                path: vec![],
                glue: DropGlue::Direct(d_dg),
            },
            O,
        );
        let _ = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_drop_new.item,
                    link_name: d_drop_new.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            rc_drop,
            O,
        );
        let obs_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_obs_new.item,
                    link_name: d_obs_new.link_name,
                },
                args: vec![c42],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
            },
            rc_obs,
            O,
        );
        let obs_ref = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(obs_v),
                path: vec![],
                mutable: false,
            },
            rc_obs_ref,
            O,
        );
        let _ = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_obs_sc.item,
                    link_name: d_obs_sc.link_name,
                },
                args: vec![obs_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            i32_ty,
            O,
        );
        eb.terminate(b0, RTerm::Return(None));

        let sc_sig = mk_sig(vec![rc_obs_ref], i32_ty, false);
        let mut scb = FuncBuilder::new(d_obs_sc.item, sc_sig.clone());
        let sb0 = FuncBuilder::ENTRY;
        let sc_arg = scb.param(rc_obs_ref, O);
        let deref_rc = scb.op(sb0, OpKind::Deref(sc_arg), rc_obs, O);
        let f0 = scb.op(
            sb0,
            OpKind::Field {
                base: deref_rc,
                variant: None,
                field: 0,
            },
            i32_ty,
            O,
        );
        scb.terminate(sb0, RTerm::Return(Some(f0)));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec![
                    "rc_ok_new",
                    "rc_ok_clone",
                    "rc_ok_deref",
                    "rc_ok_dg",
                    "rc_drop_new",
                    "rc_obs_new",
                    "rc_obs_strong_count",
                ],
                true,
            ),
            mk_item(
                "rc_ok_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![i32_ty], rc_ok, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_ok_clone",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RcClone),
                mk_sig(vec![rc_ok_ref], rc_ok, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_ok_deref",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![rc_ok_ref], i32_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_ok_dg",
                104,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_ok,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![rc_ok_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_drop_new",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![drop_ty], rc_drop, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_drop_dg",
                202,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_drop,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![rc_drop_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_obs_new",
                301,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![i32_ty], rc_obs, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_obs_strong_count",
                302,
                &interns,
                BodySemantic::Ordinary,
                sc_sig,
                vec![],
                false,
            ),
            mk_item(
                "rc_obs_dg",
                303,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_obs,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![rc_obs_mut], unit, false),
                vec![],
                false,
            ),
        ];

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(
            JsName::new("rc_obs_strong_count".to_owned()),
            Ok(scb.finish()),
        );

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);

        assert!(
            outcome.committed_rc_cell_types.contains(&rc_ok),
            "drop-free non-observed Rc<i32> must commit to rcfree"
        );
        assert!(
            outcome.noop_drop_glues.contains("rc_ok_dg"),
            "committed rcfree DropGlue must be seeded into noop_drop_glues"
        );
        assert!(
            outcome.rc_cell_ops.contains_key("rc_ok_new")
                && outcome.rc_cell_ops.contains_key("rc_ok_clone")
                && outcome.rc_cell_ops.contains_key("rc_ok_deref"),
            "committed rcfree ops must populate inline call-site table"
        );
        assert!(
            !outcome.committed_rc_cell_types.contains(&rc_drop),
            "Rc<DropType> with observable Drop must stay on baseline"
        );
        assert!(
            !outcome.committed_rc_cell_types.contains(&rc_obs),
            "Rc observed via field read (strong_count) must stay on baseline"
        );
    }

    #[expect(
        clippy::too_many_lines,
        reason = "synthetic JIR fixture covering sequential, overlapping, escaping, and reentrant RefCell scenarios"
    )]
    fn run_refcell_scenario(overlapping: bool, escaping: bool, reentrant_helper: bool) -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let i32_ty = TypeId(2);
        let pair_ty = TypeId(3);
        interns.types.insert(mk_desc(
            1,
            TypeKind::Tuple(vec![]),
            0,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        let (cell_ty, _guard_ty, guard_mut_ty) = mk_refcell_bundle(&mut interns, 10, i32_ty);
        let cell_ref = mk_ref(&mut interns, 14, cell_ty, false);
        let cell_mut = mk_ref(&mut interns, 15, cell_ty, true);
        let guard_mut_ref = mk_ref(&mut interns, 16, guard_mut_ty, true);
        let i32_mut_ref = mk_ref(&mut interns, 17, i32_ty, true);
        interns.types.insert(mk_desc(
            3,
            TypeKind::Tuple(vec![guard_mut_ty, i32_ty]),
            12,
            true,
            DropKind::Structural,
        ));

        let d_new = mk_direct_ref(&mut interns, "cell_new", 101);
        let d_bm = mk_direct_ref(&mut interns, "cell_borrow_mut", 102);
        let d_dm = mk_direct_ref(&mut interns, "guard_deref_mut", 103);
        let d_gdg = mk_direct_ref(&mut interns, "guard_dg", 104);
        let d_helper = mk_direct_ref(&mut interns, "helper", 105);

        let entry_sig = mk_sig(vec![], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let b0 = FuncBuilder::ENTRY;
        let c1 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            i32_ty,
            O,
        );
        let cell = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_new.item,
                    link_name: d_new.link_name,
                },
                args: vec![c1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
            },
            cell_ty,
            O,
        );
        let cref = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(cell),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let g1 = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_bm.item,
                    link_name: d_bm.link_name,
                },
                args: vec![cref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
            },
            guard_mut_ty,
            O,
        );
        if escaping {
            let _ = eb.op(
                b0,
                OpKind::Aggregate {
                    ty: pair_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![g1, c1],
                },
                pair_ty,
                O,
            );
        }
        if reentrant_helper {
            eb.effect(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_helper.item,
                        link_name: d_helper.link_name,
                    },
                    args: vec![cref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
        }
        if !overlapping {
            eb.effect(
                b0,
                OpKind::Drop {
                    root: Root::Value(g1),
                    path: vec![],
                    glue: DropGlue::Direct(d_gdg),
                },
                O,
            );
        }
        let g2 = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_bm.item,
                    link_name: d_bm.link_name,
                },
                args: vec![cref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
            },
            guard_mut_ty,
            O,
        );
        let g2_ref = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(g2),
                path: vec![],
                mutable: true,
            },
            guard_mut_ref,
            O,
        );
        let _ = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_dm.item,
                    link_name: d_dm.link_name,
                },
                args: vec![g2_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellRefMutDerefMut),
            },
            i32_mut_ref,
            O,
        );
        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(g2),
                path: vec![],
                glue: DropGlue::Direct(d_gdg),
            },
            O,
        );
        if overlapping {
            eb.effect(
                b0,
                OpKind::Drop {
                    root: Root::Value(g1),
                    path: vec![],
                    glue: DropGlue::Direct(d_gdg),
                },
                O,
            );
        }
        eb.terminate(b0, RTerm::Return(None));

        let helper_sig = mk_sig(vec![cell_ref], unit, false);
        let mut hb = FuncBuilder::new(d_helper.item, helper_sig.clone());
        let hb0 = FuncBuilder::ENTRY;
        let h_arg = hb.param(cell_ref, O);
        let hg = hb.op(
            hb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_bm.item,
                    link_name: d_bm.link_name,
                },
                args: vec![h_arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
            },
            guard_mut_ty,
            O,
        );
        hb.effect(
            hb0,
            OpKind::Drop {
                root: Root::Value(hg),
                path: vec![],
                glue: DropGlue::Direct(d_gdg),
            },
            O,
        );
        hb.terminate(hb0, RTerm::Return(None));

        let mut root_refs = vec!["cell_new", "cell_borrow_mut", "guard_deref_mut", "guard_dg"];
        if reentrant_helper {
            root_refs.push("helper");
        }
        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                root_refs,
                true,
            ),
            mk_item(
                "cell_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![i32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow_mut",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrowMut),
                mk_sig(vec![cell_ref], guard_mut_ty, true),
                vec![],
                false,
            ),
            mk_item(
                "guard_deref_mut",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellRefMutDerefMut),
                mk_sig(vec![guard_mut_ref], i32_mut_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                104,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_mut_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_mut_ref], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_dg",
                106,
                &interns,
                BodySemantic::DropGlue {
                    ty: cell_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![cell_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "helper",
                105,
                &interns,
                BodySemantic::Ordinary,
                helper_sig,
                vec!["cell_borrow_mut", "guard_dg"],
                false,
            ),
        ];

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(JsName::new("helper".to_owned()), Ok(hb.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        outcome.committed_rc_cell_types.contains(&cell_ty)
    }

    #[test]
    fn cell_form_commits_sequential_and_declines_overlap_escape_and_reentry() {
        assert!(
            run_refcell_scenario(false, false, false),
            "sequential non-overlapping borrow_mut must commit to cell_form"
        );
        assert!(
            !run_refcell_scenario(true, false, false),
            "overlapping borrow_mut must fail closed to baseline"
        );
        assert!(
            !run_refcell_scenario(false, true, false),
            "escaping RefMut in aggregate must fail closed to baseline"
        );
        assert!(
            !run_refcell_scenario(false, false, true),
            "re-entrant helper calling borrow_mut while guard is live must fail closed to baseline"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "synthetic JIR fixture for joint Rc<RefCell<Node>> fixpoint verification"
    )]
    fn joint_fixpoint_commits_cyclic_rc_refcell_node() {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let i32_ty = TypeId(2);
        let node_ty = TypeId(50);
        let cell_ty = TypeId(60);
        let rc_ty = TypeId(70);

        interns.types.insert(mk_desc(
            1,
            TypeKind::Tuple(vec![]),
            0,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        let f_val = interns.intern_str("val");
        let f_next = interns.intern_str("next");
        interns.types.insert(mk_desc(
            50,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 50,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_val),
                            ty: i32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_next),
                            ty: rc_ty,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            8,
            true,
            DropKind::Structural,
        ));
        let (built_cell, guard_ty, _) = mk_refcell_bundle(&mut interns, 60, node_ty);
        assert_eq!(built_cell, cell_ty);
        let built_rc = mk_rc_ty(&mut interns, 70, cell_ty);
        assert_eq!(built_rc, rc_ty);

        let rc_ref = mk_ref(&mut interns, 71, rc_ty, false);
        let rc_mut = mk_ref(&mut interns, 72, rc_ty, true);
        let cell_ref = mk_ref(&mut interns, 64, cell_ty, false);
        let cell_mut = mk_ref(&mut interns, 65, cell_ty, true);
        let guard_ref = mk_ref(&mut interns, 66, guard_ty, false);
        let node_ref = mk_ref(&mut interns, 67, node_ty, false);

        let d_rc_deref = mk_direct_ref(&mut interns, "rc_deref", 101);
        let d_borrow = mk_direct_ref(&mut interns, "cell_borrow", 103);
        let d_gderef = mk_direct_ref(&mut interns, "guard_deref", 104);
        let d_gdg = mk_direct_ref(&mut interns, "guard_dg", 105);
        let d_walk = mk_direct_ref(&mut interns, "walk", 106);

        let walk_sig = mk_sig(vec![rc_ref], unit, false);
        let mut wb = FuncBuilder::new(d_walk.item, walk_sig.clone());
        let b0 = FuncBuilder::ENTRY;
        let arg = wb.param(rc_ref, O);
        let cref = wb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_deref.item,
                    link_name: d_rc_deref.link_name,
                },
                args: vec![arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            cell_ref,
            O,
        );
        let g = wb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_borrow.item,
                    link_name: d_borrow.link_name,
                },
                args: vec![cref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
            },
            guard_ty,
            O,
        );
        let gref = wb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(g),
                path: vec![],
                mutable: false,
            },
            guard_ref,
            O,
        );
        let _ = wb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_gderef.item,
                    link_name: d_gderef.link_name,
                },
                args: vec![gref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellRefDeref),
            },
            node_ref,
            O,
        );
        wb.effect(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_walk.item,
                    link_name: d_walk.link_name,
                },
                args: vec![arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        wb.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(g),
                path: vec![],
                glue: DropGlue::Direct(d_gdg),
            },
            O,
        );
        wb.terminate(b0, RTerm::Return(None));

        let entry_sig = mk_sig(vec![], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["walk"],
                true,
            ),
            mk_item(
                "walk",
                106,
                &interns,
                BodySemantic::Ordinary,
                walk_sig,
                vec![
                    "rc_deref",
                    "rc_dg",
                    "cell_borrow",
                    "guard_deref",
                    "guard_dg",
                    "cell_dg",
                    "walk",
                ],
                false,
            ),
            mk_item(
                "rc_deref",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![rc_ref], cell_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_dg",
                102,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![rc_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_ty, true),
                vec![],
                false,
            ),
            mk_item(
                "guard_deref",
                104,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellRefDeref),
                mk_sig(vec![guard_ref], node_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                105,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_ref], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_dg",
                107,
                &interns,
                BodySemantic::DropGlue {
                    ty: cell_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![cell_mut], unit, false),
                vec![],
                false,
            ),
        ];

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(JsName::new("walk".to_owned()), Ok(wb.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);

        assert!(
            outcome.committed_rc_cell_types.contains(&rc_ty),
            "cyclic Rc<RefCell<Node>> must coinductively commit to rcfree"
        );
        assert!(
            outcome.committed_rc_cell_types.contains(&cell_ty),
            "recursive shared-borrow RefCell<Node> must commit to cell_form"
        );
        assert!(
            outcome.noop_drop_glues.contains("rc_dg")
                && outcome.noop_drop_glues.contains("guard_dg")
                && outcome.noop_drop_glues.contains("cell_dg"),
            "all three drop glues (Rc, Ref, RefCell) must become no-ops"
        );
    }
}
