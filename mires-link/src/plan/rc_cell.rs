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
    BlockTarget, CellId, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
    VerifiedFunc,
};
use mires_jsast::{jsast, ptr};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, CastKind, ConstTree, DefinitionId, DropGlue, StandardOperation,
    VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, IntRepr, NominalAbi,
    PinnedBoundary, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};
use mires_object::object::ItemKind;

use crate::analysis::type_escape::TypeTableKey;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::link::compile::ReprDecision;
use crate::lower::js::ast_util::{call_rt, TypedArrayKind};
use crate::plan::native_types::{NativeBody, ReprCx, ReprOutcome};
use mires_runtime::rt_helper::ShimHelper;

/// Exact JS encoding of `Result::Ok(val)` (variant 0) for a `Mutex`/`RwLock` method whose return
/// type is `LockResult<T>` or `TryLockResult<T>`, matching `plan::enum_repr`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LockOkRepr {
    /// Unboxed `Ok(val)` (`ErrBox`, `NullNiche`, or `SentinelNiche` with `some_variant == 0`).
    Bare,
    /// `NullNiche` where variant 0 (`Ok(())`) is `none_variant` (`null`).
    NullNone,
    /// Fieldless integer discriminant `0` (`IntTag { fieldless: true }` or `Number` with discr 0).
    IntTagZero,
    /// Tagged object with integer discriminant `0` and ZST payload (`{ TAG: 0 }`).
    IntTagEmptyObj,
    /// Tagged object with integer discriminant `0` and payload at `"_0"` (`true`) or `"0"` (`false`).
    IntTagField0 { key_is_underscore: bool },
    /// Fieldless string discriminant `"Ok"` (`Tag { fieldless: true }`).
    TagOkStr,
    /// Tagged object with string discriminant `"Ok"` and ZST payload (`{ TAG: "Ok" }`).
    TagOkEmptyObj,
    /// Tagged object with string discriminant `"Ok"` and payload at `"_0"` (`true`) or `"0"` (`false`).
    TagOkField0 { key_is_underscore: bool },
}

impl LockOkRepr {
    pub(crate) fn wrap_ok(self, val: jsast::Expr) -> jsast::Expr {
        match self {
            Self::Bare => val,
            Self::NullNone => jsast::null(),
            Self::IntTagZero => jsast::num(0),
            Self::IntTagEmptyObj => jsast::object_of(vec![("TAG", jsast::num(0))]),
            Self::IntTagField0 { key_is_underscore } => jsast::object_of(vec![
                ("TAG", jsast::num(0)),
                (if key_is_underscore { "_0" } else { "0" }, val),
            ]),
            Self::TagOkStr => jsast::string("Ok"),
            Self::TagOkEmptyObj => jsast::object_of(vec![("TAG", jsast::string("Ok"))]),
            Self::TagOkField0 { key_is_underscore } => jsast::object_of(vec![
                ("TAG", jsast::string("Ok")),
                (if key_is_underscore { "_0" } else { "0" }, val),
            ]),
        }
    }
}

/// Payload representation kind for a committed `rcfree` `Rc<T>` / `Arc<T>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RcPayloadKind {
    Sized {
        indirect: bool,
        zst: bool,
    },
    Slice {
        elem_ty: TypeId,
        elem_zst: bool,
        elem_align: u64,
        elem_indirect: bool,
        elem_ta: Option<TypedArrayKind>,
        elem_utf16_str: bool,
    },
    Str,
}

/// Direct call-site inline lowering metadata for a committed `rcfree` or `cell_form` item.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RcCellInlineOp {
    pub op: StandardOperation,
    pub payload_indirect: bool,
    pub payload_zst: bool,
    /// Structured payload kind for `rcfree` `Rc<T>` / `Arc<T>` operations (`None` for cell ops).
    pub(crate) rc_payload: Option<RcPayloadKind>,
    /// True when `Rc<T>` / `Arc<T>` itself was newtype-erased to a direct JS carrier by
    /// `enum_repr` (so `&Rc<T>` is a `{ $b, $o }` slot holding the target directly, with zero
    /// `{ ptr }` wrapper object).
    pub rc_direct: bool,
    /// True when the dereferenced guard type (`RwLockReadGuard`, or `MutexGuard`/`RwLockWriteGuard`
    /// under `panic=abort`) is direct (`!types.is_indirect(guard_ty)`), so `&guard`/`&mut guard`
    /// arrives as a `{ $b, $o }` slot holding the cell `{ value }`.
    pub guard_direct: bool,
    /// `Result::Ok` wrapper encoding for `Mutex`/`RwLock` operations returning `LockResult`/`TryLockResult`.
    pub lock_ok_repr: Option<LockOkRepr>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RcOpKind {
    New,
    Clone,
    Deref,
    Drop,
    DropGlue,
    FromVec,
    FromSliceCopy,
    FromBox,
    FromStr,
    FromString,
    SameAlloc,
}

impl RcOpKind {
    fn as_std_op(self) -> Option<StandardOperation> {
        match self {
            Self::New => Some(StandardOperation::RcNew),
            Self::Clone => Some(StandardOperation::RcClone),
            Self::Deref => Some(StandardOperation::RcDeref),
            Self::Drop => Some(StandardOperation::RcDrop),
            Self::FromVec => Some(StandardOperation::RcFromVec),
            Self::FromSliceCopy => Some(StandardOperation::RcFromSliceCopy),
            Self::FromBox => Some(StandardOperation::RcFromBox),
            Self::FromStr => Some(StandardOperation::RcFromStr),
            Self::FromString => Some(StandardOperation::RcFromString),
            Self::SameAlloc => Some(StandardOperation::RcSameAlloc),
            Self::DropGlue => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum CellKind {
    RefCell,
    Mutex,
    RwLock,
}

impl CellKind {
    const fn label(self) -> &'static str {
        match self {
            Self::RefCell => "RefCell",
            Self::Mutex => "Mutex",
            Self::RwLock => "RwLock",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CellOpKind {
    New,
    Borrow,
    BorrowMut,
    TryBorrow,
    TryBorrowMut,
    IntoInner,
    GetMut,
    Replace,
    IsPoisoned,
    ClearPoison,
    RefDeref,
    RefMutDeref,
    RefMutDerefMut,
    DropGlue,
    GuardDropGlue,
    GuardResultDropGlue,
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
    std_op: Option<StandardOperation>,
    guard_direct: bool,
    lock_ok_repr: Option<LockOkRepr>,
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
    payload_kind: RcPayloadKind,
    state: PlanState,
}

#[derive(Clone, Debug)]
struct CellCandidate {
    kind: CellKind,
    can_poison: bool,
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
    *DISABLED.get_or_init(|| crate::env::knob_enabled(crate::env::EnvKnob::DisableRcCell))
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
/// newtype-erased `Rc<T>` / `Arc<T>` or `RwLockReadGuard<'_, T>` into their inner field.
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

fn rc_payload_kind(
    table: &TypeTable,
    interns: &Interns,
    payload_ty: TypeId,
    fat_str: bool,
    utf16_str_enabled: bool,
) -> Option<RcPayloadKind> {
    let desc = table.get(payload_ty)?;
    if desc.layout.is_sized() {
        let peeled = table.peeled(payload_ty);
        return Some(RcPayloadKind::Sized {
            indirect: table.is_indirect(peeled),
            zst: table.is_zst(peeled),
        });
    }
    let peeled = table.peeled(payload_ty);
    match &table.get(peeled)?.kind {
        TypeKind::Slice(elem_ty) => {
            let elem_desc = table.get(*elem_ty)?;
            if !elem_desc.layout.is_sized() {
                return None;
            }
            let elem_peeled = table.peeled(*elem_ty);
            let elem_zst = table.is_zst(elem_peeled);
            let elem_align = elem_desc.layout.align().unwrap_or(1).max(1);
            let elem_indirect = table.is_indirect(elem_peeled) || table.needs_clone(elem_peeled);
            let elem_ta = (!elem_zst && !elem_indirect)
                .then(|| TypedArrayKind::from_native_vec_elem(table, interns, *elem_ty))
                .flatten();
            let elem_utf16_str =
                utf16_str_enabled && crate::analysis::utf16_str::is_u16_ty(table, *elem_ty);
            Some(RcPayloadKind::Slice {
                elem_ty: *elem_ty,
                elem_zst,
                elem_align,
                elem_indirect,
                elem_ta,
                elem_utf16_str,
            })
        }
        TypeKind::Str if !fat_str => Some(RcPayloadKind::Str),
        _ => None,
    }
}

fn valid_rc_ty(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    fat_str: bool,
    utf16_str_enabled: bool,
) -> Option<(bool, bool, TypeId, RcPayloadKind)> {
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
    let payload_kind = rc_payload_kind(table, interns, payload_ty, fat_str, utf16_str_enabled)?;
    Some((is_arc, rc_direct, payload_ty, payload_kind))
}

fn valid_cell_ty(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<(CellKind, bool, TypeId, bool, bool, bool)> {
    let desc = table.get(ty)?;
    let kind = match desc.candidate() {
        RepresentationCandidate::RefCell => CellKind::RefCell,
        RepresentationCandidate::Mutex => CellKind::Mutex,
        RepresentationCandidate::RwLock => CellKind::RwLock,
        _ => return None,
    };
    if desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || !table.is_indirect(ty)
    {
        return None;
    }
    let can_poison = match kind {
        CellKind::RefCell => false,
        CellKind::Mutex | CellKind::RwLock => match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } if !fields.is_empty() => fields.iter().any(|f| match f.key {
                FieldKey::Name(id) => interns.str(id) == Some("poisoned"),
                _ => false,
            }),
            _ => true,
        },
    };
    let payload_ty = adt_first_arg(table, ty)?;
    let (indirect, zst, needs_drop) = payload_facts(table, payload_ty)?;
    Some((kind, can_poison, payload_ty, indirect, zst, needs_drop))
}

fn guard_cell_kind(candidate: RepresentationCandidate) -> Option<CellKind> {
    match candidate {
        RepresentationCandidate::RefCellRef | RepresentationCandidate::RefCellRefMut => {
            Some(CellKind::RefCell)
        }
        RepresentationCandidate::MutexGuard => Some(CellKind::Mutex),
        RepresentationCandidate::RwLockReadGuard | RepresentationCandidate::RwLockWriteGuard => {
            Some(CellKind::RwLock)
        }
        _ => None,
    }
}

fn classify_lock_ok_repr(
    types: &TypeTable,
    interns: &Interns,
    result_ty: TypeId,
) -> Option<LockOkRepr> {
    let peeled = types.peeled(result_ty);
    let desc = types.get(peeled)?;
    if desc.tag_key().is_some() {
        return None;
    }
    let TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants,
                result_ok_variant,
                ..
            },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if *result_ok_variant != Some(0) || variants.len() != 2 {
        return None;
    }
    let [ok_field] = variants[0].fields.as_slice() else {
        return None;
    };
    let repr = types.enum_repr(peeled)?;
    let key_is_underscore = |key: FieldKey| match key {
        FieldKey::Name(id) => match interns.str(id) {
            Some("_0") => Some(true),
            Some("0") => Some(false),
            _ => None,
        },
        FieldKey::Index(0) => Some(false),
        _ => None,
    };
    match repr {
        EnumRepr::ErrBox {
            ok_variant: 0,
            ok_field: 0,
            ..
        }
        | EnumRepr::NullNiche {
            some_variant: 0,
            none_variant: 1,
        }
        | EnumRepr::SentinelNiche {
            some_variant: 0,
            none_variant: 1,
            some_field: 0,
        } => Some(LockOkRepr::Bare),
        EnumRepr::NullNiche {
            none_variant: 0,
            some_variant: 1,
        } => Some(LockOkRepr::NullNone),
        EnumRepr::IntTag { fieldless: true } => Some(LockOkRepr::IntTagZero),
        EnumRepr::IntTag { fieldless: false } => {
            if types.is_zst(ok_field.ty) || matches!(ok_field.key, FieldKey::Transparent) {
                Some(LockOkRepr::IntTagEmptyObj)
            } else {
                Some(LockOkRepr::IntTagField0 {
                    key_is_underscore: key_is_underscore(ok_field.key)?,
                })
            }
        }
        EnumRepr::Tag { fieldless: true } => {
            (interns.str(variants[0].name) == Some("Ok")).then_some(LockOkRepr::TagOkStr)
        }
        EnumRepr::Tag { fieldless: false } => {
            if interns.str(variants[0].name) != Some("Ok") {
                return None;
            }
            if types.is_zst(ok_field.ty) || matches!(ok_field.key, FieldKey::Transparent) {
                Some(LockOkRepr::TagOkEmptyObj)
            } else {
                Some(LockOkRepr::TagOkField0 {
                    key_is_underscore: key_is_underscore(ok_field.key)?,
                })
            }
        }
        EnumRepr::Number { width, .. }
            if width.int_repr() == IntRepr::Number
                && types.logical_discriminant(peeled, 0) == Some(0) =>
        {
            Some(LockOkRepr::IntTagZero)
        }
        _ => None,
    }
}

fn lock_result_guard_and_err_tys(
    types: &TypeTable,
    result_ty: TypeId,
    expected_kind: CellKind,
) -> Option<(TypeId, TypeId, Option<TypeId>)> {
    let desc = types.get(result_ty)?;
    let TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants,
                result_ok_variant,
                ..
            },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if *result_ok_variant != Some(0) || variants.len() != 2 {
        return None;
    }
    let [ok_field] = variants[0].fields.as_slice() else {
        return None;
    };
    let [err_field] = variants[1].fields.as_slice() else {
        return None;
    };
    let guard_ty = ok_field.ty;
    let guard_kind = types
        .get(guard_ty)
        .and_then(|d| guard_cell_kind(d.candidate()))?;
    if guard_kind != expected_kind {
        return None;
    }
    let err_ty = err_field.ty;
    let inner_poison_err = match types.get(err_ty).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants: ev, .. },
            ..
        }) => ev.first().and_then(|v| match v.fields.as_slice() {
            [f] => Some(f.ty),
            _ => None,
        }),
        _ => None,
    };
    Some((guard_ty, err_ty, inner_poison_err))
}

struct Discovery {
    rc_candidates: BTreeMap<TypeId, RcCandidate>,
    cell_candidates: BTreeMap<TypeId, CellCandidate>,
    supported_rc_items: BTreeMap<JsName, SupportedRcItem>,
    supported_cell_items: BTreeMap<JsName, SupportedCellItem>,
    /// Maps UNPEELED guard `TypeId` (`Ref`/`RefMut`/`MutexGuard`/`RwLockReadGuard`/
    /// `RwLockWriteGuard`) to its owning cell `TypeId`.
    guard_to_cell: BTreeMap<TypeId, TypeId>,
    /// Maps UNPEELED `LockResult<Guard>` / `TryLockResult<Guard>` `TypeId` to its owning cell.
    guard_result_to_cell: BTreeMap<TypeId, TypeId>,
    /// Maps UNPEELED `PoisonError<Guard>` / `TryLockError<Guard>` `TypeId` to its owning cell.
    guard_err_to_cell: BTreeMap<TypeId, TypeId>,
}

struct PendingGuardItem {
    name: JsName,
    guard_ty: TypeId,
    op: CellOpKind,
    std_op: Option<StandardOperation>,
    cell_kind: CellKind,
    peeled_payload: TypeId,
    guard_direct: bool,
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass discovery registers Rc/Arc and RefCell/Mutex/RwLock ops, payloads, and guard relations together"
)]
fn discover_candidates(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    default_allocator: bool,
    existing_bodies: &BTreeMap<JsName, NativeBody>,
    existing_ssa_bodies: &BTreeMap<JsName, VerifiedFunc<PreAbi>>,
) -> Discovery {
    let mut rc_candidates: BTreeMap<TypeId, RcCandidate> = BTreeMap::new();
    let mut cell_candidates: BTreeMap<TypeId, CellCandidate> = BTreeMap::new();
    let mut supported_rc_items: BTreeMap<JsName, SupportedRcItem> = BTreeMap::new();
    let mut supported_cell_items: BTreeMap<JsName, SupportedCellItem> = BTreeMap::new();
    let mut payload_to_cell: BTreeMap<(CellKind, TypeId), Option<TypeId>> = BTreeMap::new();
    let mut guard_to_cell: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    let mut guard_result_to_cell: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    let mut guard_err_to_cell: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    let mut pending_guards: Vec<PendingGuardItem> = Vec::new();
    let mut pending_other_drop_glues: Vec<(JsName, TypeId)> = Vec::new();

    // Pass 1: discover `Rc`/`Arc` items and direct `RefCell`/`Mutex`/`RwLock` items, plus defer
    // guard deref and drop-glue items until every `(CellKind, payload)` mapping is collected.
    for name in live {
        if existing_bodies.contains_key(name) || existing_ssa_bodies.contains_key(name) {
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
                | StandardOperation::RcDrop
                | StandardOperation::RcFromVec
                | StandardOperation::RcFromSliceCopy
                | StandardOperation::RcFromBox
                | StandardOperation::RcFromStr
                | StandardOperation::RcFromString
                | StandardOperation::RcSameAlloc => {
                    let expected_args = if op == StandardOperation::RcSameAlloc {
                        2
                    } else {
                        1
                    };
                    if !default_allocator
                        || sig.abi.caller_location
                        || sig.arguments.len() != expected_args
                        || usize::from(sig.abi.parameters) != expected_args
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
                        StandardOperation::RcFromVec => (sig.result, RcOpKind::FromVec),
                        StandardOperation::RcFromSliceCopy => (sig.result, RcOpKind::FromSliceCopy),
                        StandardOperation::RcFromBox => (sig.result, RcOpKind::FromBox),
                        StandardOperation::RcFromStr => (sig.result, RcOpKind::FromStr),
                        StandardOperation::RcFromString => (sig.result, RcOpKind::FromString),
                        StandardOperation::RcSameAlloc => {
                            let rc0 = deref_unpeeled(types, sig.arguments[0]);
                            let rc1 = deref_unpeeled(types, sig.arguments[1]);
                            if rc0 != rc1
                                || !types
                                    .get(types.peeled(sig.result))
                                    .is_some_and(|d| d.kind == TypeKind::Bool)
                            {
                                continue;
                            }
                            (rc0, RcOpKind::SameAlloc)
                        }
                        _ => unreachable!(),
                    };
                    let Some((is_arc, rc_direct, payload_ty, payload_kind)) = valid_rc_ty(
                        types,
                        interns,
                        rc_ty,
                        cx.heap.fat_str,
                        cx.heap.utf16_str_enabled,
                    ) else {
                        continue;
                    };
                    let decline_reason: Option<&'static str> = match kind {
                        RcOpKind::New => (!matches!(payload_kind, RcPayloadKind::Sized { .. }))
                            .then_some("legality.rc-new requires sized payload"),
                        RcOpKind::FromVec => match payload_kind {
                            RcPayloadKind::Slice { elem_ty, .. }
                                if cx.heap.is_native_vec_ty(types, sig.arguments[0])
                                    && crate::analysis::heap::global_vec_elem_ty(
                                        types,
                                        sig.arguments[0],
                                    )
                                    .is_some_and(|e| types.peeled(e) == types.peeled(elem_ty)) =>
                            {
                                None
                            }
                            _ => Some(
                                "legality.rc-from-vec requires native_vec_enabled and matching Vec<T>",
                            ),
                        },
                        RcOpKind::FromSliceCopy => match payload_kind {
                            RcPayloadKind::Slice {
                                elem_ty,
                                elem_indirect,
                                ..
                            } => {
                                let src_matches = matches!(
                                    types.get(deref_peeled(types, sig.arguments[0])).map(|d| &d.kind),
                                    Some(TypeKind::Slice(src_elem))
                                        if types.peeled(*src_elem) == types.peeled(elem_ty)
                                );
                                if !src_matches {
                                    Some("legality.rc-from-slice-copy mismatched slice argument")
                                } else if elem_indirect {
                                    Some("legality.rc-from-slice-copy indirect slice element")
                                } else {
                                    None
                                }
                            }
                            _ => Some("legality.rc-from-slice-copy requires slice payload"),
                        },
                        RcOpKind::FromBox => {
                            let arg0_desc = types.get(sig.arguments[0]);
                            let box_matches = arg0_desc.is_some_and(|d| {
                                d.candidate() == RepresentationCandidate::Box
                                    && d.allocator() == AllocatorIdentity::Global
                                    && adt_first_arg(types, sig.arguments[0]) == Some(payload_ty)
                            });
                            if !box_matches {
                                Some("legality.rc-from-box requires matching global Box<T>")
                            } else {
                                match payload_kind {
                                    RcPayloadKind::Slice { .. } | RcPayloadKind::Str => None,
                                    RcPayloadKind::Sized { .. } => {
                                        let is_array = matches!(
                                            types.get(types.peeled(payload_ty)).map(|d| &d.kind),
                                            Some(TypeKind::Array { .. })
                                        );
                                        if cx.heap.typed_heap_enabled
                                            && !cx.heap.non_rc_raw_alloc_reachable
                                            && !is_array
                                        {
                                            None
                                        } else {
                                            Some("legality.rc-from-box unsupported sized Box target")
                                        }
                                    }
                                }
                            }
                        }
                        RcOpKind::FromStr => {
                            let is_shared_str_arg = matches!(
                                types.get(types.peeled(sig.arguments[0])).map(|d| &d.kind),
                                Some(TypeKind::Reference {
                                    pointee,
                                    mutable: false,
                                }) if types
                                    .get(types.peeled(*pointee))
                                    .is_some_and(|p| p.kind == TypeKind::Str)
                            );
                            if payload_kind == RcPayloadKind::Str && is_shared_str_arg {
                                None
                            } else {
                                Some("legality.rc-from-str requires non-fat &str")
                            }
                        }
                        RcOpKind::FromString => {
                            let is_global_string = types.get(sig.arguments[0]).is_some_and(|d| {
                                d.candidate() == RepresentationCandidate::String
                                    && d.allocator() == AllocatorIdentity::Global
                            });
                            if payload_kind == RcPayloadKind::Str
                                && cx.heap.native_string_enabled
                                && is_global_string
                            {
                                None
                            } else {
                                Some(
                                    "legality.rc-from-string requires native_string_enabled and global String",
                                )
                            }
                        }
                        RcOpKind::Clone
                        | RcOpKind::Deref
                        | RcOpKind::Drop
                        | RcOpKind::DropGlue
                        | RcOpKind::SameAlloc => None,
                    };
                    if let Some(reason) = decline_reason {
                        rc_candidates
                            .entry(rc_ty)
                            .and_modify(|c| {
                                if c.state.is_active() {
                                    c.state = PlanState::Declined(reason);
                                }
                            })
                            .or_insert(RcCandidate {
                                is_arc,
                                rc_direct,
                                payload_ty,
                                payload_kind,
                                state: PlanState::Declined(reason),
                            });
                        continue;
                    }
                    rc_candidates.entry(rc_ty).or_insert(RcCandidate {
                        is_arc,
                        rc_direct,
                        payload_ty,
                        payload_kind,
                        state: PlanState::Active,
                    });
                    supported_rc_items.insert(name.clone(), SupportedRcItem { rc_ty, op: kind });
                }
                StandardOperation::RefCellNew
                | StandardOperation::RefCellBorrow
                | StandardOperation::RefCellBorrowMut
                | StandardOperation::RefCellIntoInner
                | StandardOperation::RefCellGetMut
                | StandardOperation::RefCellReplace
                | StandardOperation::MutexNew
                | StandardOperation::MutexLock
                | StandardOperation::MutexTryLock
                | StandardOperation::MutexIntoInner
                | StandardOperation::MutexGetMut
                | StandardOperation::MutexIsPoisoned
                | StandardOperation::MutexClearPoison
                | StandardOperation::RwLockNew
                | StandardOperation::RwLockRead
                | StandardOperation::RwLockTryRead
                | StandardOperation::RwLockWrite
                | StandardOperation::RwLockTryWrite
                | StandardOperation::RwLockIntoInner
                | StandardOperation::RwLockGetMut
                | StandardOperation::RwLockIsPoisoned
                | StandardOperation::RwLockClearPoison => {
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
                    let (cell_ty, kind, returns_lock_result, returns_guard_result) = match op {
                        StandardOperation::RefCellNew
                        | StandardOperation::MutexNew
                        | StandardOperation::RwLockNew => {
                            (types.peeled(sig.result), CellOpKind::New, false, false)
                        }
                        StandardOperation::RefCellBorrow => (
                            deref_peeled(types, sig.arguments[0]),
                            CellOpKind::Borrow,
                            false,
                            false,
                        ),
                        StandardOperation::RefCellBorrowMut => (
                            deref_peeled(types, sig.arguments[0]),
                            CellOpKind::BorrowMut,
                            false,
                            false,
                        ),
                        StandardOperation::RefCellIntoInner => (
                            types.peeled(sig.arguments[0]),
                            CellOpKind::IntoInner,
                            false,
                            false,
                        ),
                        StandardOperation::RefCellGetMut => (
                            deref_peeled(types, sig.arguments[0]),
                            CellOpKind::GetMut,
                            false,
                            false,
                        ),
                        StandardOperation::RefCellReplace => (
                            deref_peeled(types, sig.arguments[0]),
                            CellOpKind::Replace,
                            false,
                            false,
                        ),
                        StandardOperation::MutexLock | StandardOperation::RwLockWrite => (
                            deref_peeled(types, sig.arguments[0]),
                            CellOpKind::BorrowMut,
                            true,
                            true,
                        ),
                        StandardOperation::MutexTryLock | StandardOperation::RwLockTryWrite => (
                            deref_peeled(types, sig.arguments[0]),
                            CellOpKind::TryBorrowMut,
                            true,
                            true,
                        ),
                        StandardOperation::RwLockRead => (
                            deref_peeled(types, sig.arguments[0]),
                            CellOpKind::Borrow,
                            true,
                            true,
                        ),
                        StandardOperation::RwLockTryRead => (
                            deref_peeled(types, sig.arguments[0]),
                            CellOpKind::TryBorrow,
                            true,
                            true,
                        ),
                        StandardOperation::MutexIntoInner | StandardOperation::RwLockIntoInner => (
                            types.peeled(sig.arguments[0]),
                            CellOpKind::IntoInner,
                            true,
                            false,
                        ),
                        StandardOperation::MutexGetMut | StandardOperation::RwLockGetMut => (
                            deref_peeled(types, sig.arguments[0]),
                            CellOpKind::GetMut,
                            true,
                            false,
                        ),
                        StandardOperation::MutexIsPoisoned
                        | StandardOperation::RwLockIsPoisoned => (
                            deref_peeled(types, sig.arguments[0]),
                            CellOpKind::IsPoisoned,
                            false,
                            false,
                        ),
                        StandardOperation::MutexClearPoison
                        | StandardOperation::RwLockClearPoison => (
                            deref_peeled(types, sig.arguments[0]),
                            CellOpKind::ClearPoison,
                            false,
                            false,
                        ),
                        _ => unreachable!(),
                    };
                    let Some((
                        cell_kind,
                        can_poison,
                        payload_ty,
                        payload_indirect,
                        payload_zst,
                        payload_needs_drop,
                    )) = valid_cell_ty(types, interns, cell_ty)
                    else {
                        continue;
                    };
                    let lock_ok_repr = if returns_lock_result {
                        let Some(repr) = classify_lock_ok_repr(types, interns, sig.result) else {
                            continue;
                        };
                        Some(repr)
                    } else {
                        None
                    };
                    let guard_res_info = if returns_guard_result {
                        let Some(info) =
                            lock_result_guard_and_err_tys(types, sig.result, cell_kind)
                        else {
                            continue;
                        };
                        Some(info)
                    } else {
                        None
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
                            kind: cell_kind,
                            can_poison,
                            payload_ty,
                            payload_indirect,
                            payload_zst,
                            payload_needs_drop,
                            elem_drop_glue,
                            guard_tys: BTreeSet::new(),
                            state: PlanState::Active,
                        });
                    payload_to_cell
                        .entry((cell_kind, peeled_payload))
                        .and_modify(|slot| {
                            if *slot != Some(cell_ty) {
                                *slot = None;
                            }
                        })
                        .or_insert(Some(cell_ty));
                    if cell_kind == CellKind::RefCell
                        && matches!(kind, CellOpKind::Borrow | CellOpKind::BorrowMut)
                    {
                        let guard_ty = sig.result;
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
                    } else if let Some((guard_ty, err_ty, inner_poison_err)) = guard_res_info {
                        entry.guard_tys.insert(guard_ty);
                        guard_to_cell.insert(guard_ty, cell_ty);
                        guard_result_to_cell.insert(sig.result, cell_ty);
                        guard_err_to_cell.insert(err_ty, cell_ty);
                        if let Some(poison_ty) = inner_poison_err {
                            guard_err_to_cell.insert(poison_ty, cell_ty);
                        }
                    }
                    supported_cell_items.insert(
                        name.clone(),
                        SupportedCellItem {
                            cell_ty,
                            op: kind,
                            std_op: Some(op),
                            guard_direct: false,
                            lock_ok_repr,
                        },
                    );
                }
                StandardOperation::RefCellRefDeref
                | StandardOperation::RefCellRefMutDeref
                | StandardOperation::RefCellRefMutDerefMut
                | StandardOperation::MutexGuardDeref
                | StandardOperation::MutexGuardDerefMut
                | StandardOperation::RwLockReadGuardDeref
                | StandardOperation::RwLockWriteGuardDeref
                | StandardOperation::RwLockWriteGuardDerefMut => {
                    if sig.abi.caller_location
                        || sig.arguments.len() != 1
                        || sig.abi.parameters != 1
                    {
                        continue;
                    }
                    // Keep guard_ty UNPEELED: `RwLockReadGuard` (and `MutexGuard`/`RwLockWriteGuard`
                    // under `panic=abort`) peel to `&Lock<T>`.
                    let guard_ty = deref_unpeeled(types, sig.arguments[0]);
                    let Some(cell_kind) = types
                        .get(guard_ty)
                        .and_then(|d| guard_cell_kind(d.candidate()))
                    else {
                        continue;
                    };
                    let Some(payload_ty) = adt_first_arg(types, guard_ty) else {
                        continue;
                    };
                    let kind = match op {
                        StandardOperation::RefCellRefDeref
                        | StandardOperation::RwLockReadGuardDeref => CellOpKind::RefDeref,
                        StandardOperation::RefCellRefMutDeref
                        | StandardOperation::MutexGuardDeref
                        | StandardOperation::RwLockWriteGuardDeref => CellOpKind::RefMutDeref,
                        StandardOperation::RefCellRefMutDerefMut
                        | StandardOperation::MutexGuardDerefMut
                        | StandardOperation::RwLockWriteGuardDerefMut => CellOpKind::RefMutDerefMut,
                        _ => unreachable!(),
                    };
                    let guard_direct = !types.is_indirect(guard_ty);
                    pending_guards.push(PendingGuardItem {
                        name: name.clone(),
                        guard_ty,
                        op: kind,
                        std_op: Some(op),
                        cell_kind,
                        peeled_payload: types.peeled(payload_ty),
                        guard_direct,
                    });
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
                        if let Some((is_arc, rc_direct, payload_ty, payload_kind)) = valid_rc_ty(
                            types,
                            interns,
                            ty,
                            cx.heap.fat_str,
                            cx.heap.utf16_str_enabled,
                        ) {
                            rc_candidates.entry(ty).or_insert(RcCandidate {
                                is_arc,
                                rc_direct,
                                payload_ty,
                                payload_kind,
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
                    RepresentationCandidate::RefCell
                    | RepresentationCandidate::Mutex
                    | RepresentationCandidate::RwLock => {
                        if let Some((
                            cell_kind,
                            can_poison,
                            payload_ty,
                            payload_indirect,
                            payload_zst,
                            payload_needs_drop,
                        )) = valid_cell_ty(types, interns, ty)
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
                                kind: cell_kind,
                                can_poison,
                                payload_ty,
                                payload_indirect,
                                payload_zst,
                                payload_needs_drop,
                                elem_drop_glue,
                                guard_tys: BTreeSet::new(),
                                state: PlanState::Active,
                            });
                            payload_to_cell
                                .entry((cell_kind, peeled_payload))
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
                                    std_op: None,
                                    guard_direct: false,
                                    lock_ok_repr: None,
                                },
                            );
                        }
                    }
                    cand if guard_cell_kind(cand).is_some() => {
                        let cell_kind = guard_cell_kind(cand).expect("checked");
                        if let Some(payload_ty) = adt_first_arg(types, ty) {
                            pending_guards.push(PendingGuardItem {
                                name: name.clone(),
                                guard_ty: ty,
                                op: CellOpKind::GuardDropGlue,
                                std_op: None,
                                cell_kind,
                                peeled_payload: types.peeled(payload_ty),
                                guard_direct: !types.is_indirect(ty),
                            });
                        }
                    }
                    _ => {
                        if matches!(desc.kind, TypeKind::Adt { .. }) {
                            pending_other_drop_glues.push((name.clone(), ty));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Pass 2: attach guard deref and drop-glue items to their unique owning cell.
    for pg in pending_guards {
        let cell_ty = guard_to_cell.get(&pg.guard_ty).copied().or_else(|| {
            payload_to_cell
                .get(&(pg.cell_kind, pg.peeled_payload))
                .and_then(|opt| *opt)
        });
        let Some(cell_ty) = cell_ty else {
            continue;
        };
        if let Some(cand) = cell_candidates.get_mut(&cell_ty) {
            cand.guard_tys.insert(pg.guard_ty);
            guard_to_cell.insert(pg.guard_ty, cell_ty);
            supported_cell_items.insert(
                pg.name,
                SupportedCellItem {
                    cell_ty,
                    op: pg.op,
                    std_op: pg.std_op,
                    guard_direct: pg.guard_direct,
                    lock_ok_repr: None,
                },
            );
        }
    }

    // Also associate any unpeeled guard `TypeId` appearing in any live item's `TypeTable` whose
    // `(CellKind, payload)` matches a candidate cell (catches guards produced by unsupported
    // methods like `RefCell::try_borrow`, `Ref::map`, etc.).
    for name in live {
        let Some(interns) = table.get(name).and_then(|i| i.jir.interns()) else {
            continue;
        };
        let types = &interns.types;
        for desc in types.iter() {
            let Some(cell_kind) = guard_cell_kind(desc.candidate()) else {
                continue;
            };
            let guard_ty = desc.id;
            if guard_to_cell.contains_key(&guard_ty) {
                continue;
            }
            let Some(payload_ty) = adt_first_arg(types, guard_ty) else {
                continue;
            };
            if let Some(Some(cell_ty)) = payload_to_cell.get(&(cell_kind, types.peeled(payload_ty)))
            {
                if let Some(cand) = cell_candidates.get_mut(cell_ty) {
                    cand.guard_tys.insert(guard_ty);
                    guard_to_cell.insert(guard_ty, *cell_ty);
                }
            }
        }
    }

    // Attach `DropGlue(LockResult<Guard> | TryLockResult<Guard> | PoisonError<Guard> | TryLockError<Guard>)`.
    for (name, ty) in pending_other_drop_glues {
        let cell_ty = guard_result_to_cell
            .get(&ty)
            .copied()
            .or_else(|| guard_err_to_cell.get(&ty).copied());
        if let Some(cell_ty) = cell_ty {
            supported_cell_items.insert(
                name,
                SupportedCellItem {
                    cell_ty,
                    op: CellOpKind::GuardResultDropGlue,
                    std_op: None,
                    guard_direct: false,
                    lock_ok_repr: None,
                },
            );
        }
    }

    Discovery {
        rc_candidates,
        cell_candidates,
        supported_rc_items,
        supported_cell_items,
        guard_to_cell,
        guard_result_to_cell,
        guard_err_to_cell,
    }
}

/// Coinductive drop-free check for `ty` under `default_allocator` and the current `active_rc` set.
/// Returns `true` only when dropping a value of type `ty` has NO observable user `Drop` side
/// effects (never runs custom `Drop::drop` impls and never observes deallocation via raw pointers).
fn payload_is_drop_free(
    table: &TypeTable,
    raw_ty: TypeId,
    active_rc: &BTreeSet<TypeId>,
    committed_native_types: &BTreeSet<TypeId>,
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
        let peeled = table.peeled(ty);
        let is_committed_native =
            committed_native_types.contains(&ty) || committed_native_types.contains(&peeled);
        // Check unpeeled standard/host hash maps and sets before `has_own_drop()` so both
        // `mires_std` (`has_own_drop == false`, Vec-backed) and `std`/`hashbrown`
        // (`has_own_drop == true`) follow the same drop-freeness proof without bypassing
        // transparent user newtypes that carry their own `impl Drop`.
        if let TypeKind::Adt { args, .. } = &desc.kind {
            match desc.boundary_kind() {
                BoundaryKind::StdHashMap
                    if args.len() == 3
                        && desc.allocator() != AllocatorIdentity::Custom
                        && (!heap.non_rc_raw_alloc_reachable || is_committed_native) =>
                {
                    stack.push(args[0]);
                    stack.push(args[1]);
                    stack.push(args[2]);
                    continue;
                }
                BoundaryKind::StdHashSet
                    if args.len() == 2
                        && desc.allocator() != AllocatorIdentity::Custom
                        && (!heap.non_rc_raw_alloc_reachable || is_committed_native) =>
                {
                    stack.push(args[0]);
                    stack.push(args[1]);
                    continue;
                }
                BoundaryKind::HostHashMap if args.len() == 2 => {
                    stack.push(args[0]);
                    stack.push(args[1]);
                    continue;
                }
                BoundaryKind::HostHashSet if args.len() == 1 => {
                    stack.push(args[0]);
                    continue;
                }
                _ => {}
            }
        }
        if desc.layout.has_own_drop() {
            if active_rc.contains(&ty) || active_rc.contains(&peeled) {
                continue;
            }
            match &desc.kind {
                TypeKind::Adt { args, .. } if desc.allocator() == AllocatorIdentity::Global => {
                    match desc.candidate() {
                        RepresentationCandidate::String
                            if !heap.non_rc_raw_alloc_reachable || heap.native_string_enabled =>
                        {
                            continue;
                        }
                        RepresentationCandidate::Vec
                            if !heap.non_rc_raw_alloc_reachable
                                && (heap.is_native_vec_ty(table, ty)
                                    || (heap.is_unregistered_typed_heap()
                                        && !heap.has_vec_from_raw_disqualified())) =>
                        {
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
                        RepresentationCandidate::BTreeMap
                            if !heap.non_rc_raw_alloc_reachable || is_committed_native =>
                        {
                            if args.len() >= 2 {
                                stack.push(args[0]);
                                stack.push(args[1]);
                                continue;
                            }
                            return false;
                        }
                        _ => match desc.boundary_kind() {
                            BoundaryKind::BTreeMap
                                if !heap.non_rc_raw_alloc_reachable || is_committed_native =>
                            {
                                if args.len() >= 2 {
                                    stack.push(args[0]);
                                    stack.push(args[1]);
                                    continue;
                                }
                                return false;
                            }
                            BoundaryKind::BTreeSet
                                if !heap.non_rc_raw_alloc_reachable || is_committed_native =>
                            {
                                if let Some(&elem) = args.first() {
                                    stack.push(elem);
                                    continue;
                                }
                                return false;
                            }
                            _ => return false,
                        },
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
    existing_ssa_bodies: &BTreeMap<JsName, VerifiedFunc<PreAbi>>,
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
        if let Some(ssa_func) = existing_ssa_bodies.get(&name) {
            if let Some(interns) = table.get(&name).and_then(|item| item.jir.interns()) {
                for block in &ssa_func.as_func().blocks {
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
                            _ => None,
                        };
                        if let Some(target_str) = direct_name {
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
                            OpKind::VtableEq { vtable, .. } => {
                                if let Some(s) = interns.str(*vtable) {
                                    live_in_func.insert(s);
                                }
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
    /// type args) and records any active `Rc`/`Arc`, cell, or guard `TypeId` encountered.
    #[expect(
        clippy::too_many_arguments,
        reason = "monotone type walk checks active Rc/cell/guard sets into caller disqualification sets"
    )]
    fn collect_mentioned_targets(
        &mut self,
        types: &TypeTable,
        root_ty: TypeId,
        discovery: &Discovery,
        active_rc: &BTreeSet<TypeId>,
        active_cell: &BTreeSet<TypeId>,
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
        discovery: &Discovery,
        active_cell: &BTreeSet<TypeId>,
        allow_top_guard_err_ref: bool,
        disq_cell: &mut BTreeSet<TypeId>,
    ) {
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
                _ => {}
            }
        }
    }
}

/// Type-directed audit of a materialized `ConstTree`: only disqualifies active `Rc`/cell/guard
/// types that are actually populated in `tree` (so uninitialized `MaybeUninit<RwLock<T>>` /
/// `OnceLock::new()` with `ConstTree::Unit` or `Option::<Rc<T>>::None` with empty variant fields
/// do not falsely disqualify the wrapped type).
#[expect(
    clippy::too_many_arguments,
    reason = "type-directed const-tree walk checks active Rc/cell/guard sets into caller disqualification sets"
)]
fn audit_const_tree(
    tree: &ConstTree,
    root_ty: TypeId,
    types: &TypeTable,
    interns: &Interns,
    reachable: &BTreeSet<JsName>,
    discovery: &Discovery,
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
    type_memo: &mut RcCellTypeMemo,
    disq_rc: &mut BTreeSet<TypeId>,
    disq_cell: &mut BTreeSet<TypeId>,
) {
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
                    disq_rc.insert(ty);
                }
                if active_rc.contains(&peeled) {
                    disq_rc.insert(peeled);
                }
                if active_cell.contains(&peeled) {
                    disq_cell.insert(peeled);
                }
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
                    disq_rc.insert(ty);
                    disq_rc.insert(peeled);
                }
                if active_cell.contains(&peeled) {
                    disq_cell.insert(peeled);
                }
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
                if let Some(TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                }) = types.get(peeled).map(|d| &d.kind)
                {
                    if let Some(v) = variants.get(*variant as usize) {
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
                    disq_rc.insert(ty);
                    disq_rc.insert(peeled);
                }
                if active_cell.contains(&peeled) {
                    disq_cell.insert(peeled);
                }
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
                        _ => {}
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
            _ => {}
        }
        // Fallback for unrecognized/union/slot/dyn/global const trees: fail closed on `ty`.
        type_memo.collect_mentioned_targets(
            types,
            ty,
            discovery,
            active_rc,
            active_cell,
            disq_rc,
            disq_cell,
        );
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
        _ => None,
    }
}

fn func_calls_zeroed_alloc(func: &Func, interns: &Interns) -> bool {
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
                _ => {}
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
fn u8_ptr_only_flows_to_dealloc(func: &Func, interns: &Interns, root_val: Option<ValueId>) -> bool {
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
                let uses_tracked = match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) => tracked.contains(v),
                    OpKind::Cast {
                        kind:
                            CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::Subtype
                            | CastKind::Transmute,
                        v,
                        ..
                    } => tracked.contains(v),
                    OpKind::Aggregate { fields, .. } => fields.iter().any(|f| tracked.contains(f)),
                    OpKind::Field { base, .. } => tracked.contains(base),
                    OpKind::Binary { l, r, .. } => tracked.contains(l) || tracked.contains(r),
                    OpKind::Unary { v, .. }
                    | OpKind::Deref(v)
                    | OpKind::SpillWrite { v, .. }
                    | OpKind::Repeat { v, .. }
                    | OpKind::CellStore { v, .. } => tracked.contains(v),
                    OpKind::StoreThrough { ptr, v } => tracked.contains(ptr) || tracked.contains(v),
                    OpKind::SliceView { ptr, len } => {
                        tracked.contains(ptr) || tracked.contains(len)
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        ..
                    } => tracked.contains(v),
                    OpKind::Call { args, .. }
                    | OpKind::Intrinsic { args, .. }
                    | OpKind::Host { args, .. } => args.iter().any(|a| tracked.contains(a)),
                    OpKind::Assert { cond, .. } => tracked.contains(cond),
                    OpKind::NativeMap(op) => {
                        let mut hit = false;
                        op.action.for_each_use(|u| {
                            if tracked.contains(&u) {
                                hit = true;
                            }
                        });
                        hit
                    }
                    _ => false,
                };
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
                            _ => false,
                        };
                        if !is_dealloc {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            match &block.term {
                RTerm::Switch { scrut, .. } if tracked.contains(scrut) => return false,
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) if tracked.contains(v) => {
                    return false;
                }
                _ => {}
            }
            let mut follow_target = |t: &BlockTarget| {
                for (&param, &arg) in func.blocks[t.block].params.iter().zip(&t.args) {
                    if tracked.contains(&arg) && tracked.insert(param) {
                        changed = true;
                    }
                }
            };
            match &block.term {
                RTerm::Goto(t) => follow_target(t),
                RTerm::Switch { cases, default, .. } => {
                    for c in cases {
                        follow_target(&c.target);
                    }
                    follow_target(default);
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    follow_target(normal);
                    follow_target(unwind);
                }
                _ => {}
            }
        }
    }
    tracked.len() < 32
}

/// True when `CastKind::Transmute` or `CastKind::PtrToPtr` from `from` to `to` cannot observe or
/// reinterpret the internal representation of any active `Rc`/`Arc`/cell/guard.
#[expect(
    clippy::too_many_arguments,
    reason = "checks non-punning pointer/MaybeUninit/alloc casts against active Rc/cell/guard sets"
)]
fn is_harmless_rc_cell_cast(
    func: &Func,
    interns: &Interns,
    op_result: Option<ValueId>,
    kind: &CastKind,
    from: TypeId,
    to: TypeId,
    alloc_non_zeroed: bool,
    discovery: &Discovery,
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
) -> bool {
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
                    d.js.enum_repr,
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
    reason = "place-path audit checks active Rc/cell/guard sets against projections"
)]
fn audit_place_path(
    types: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    discovery: &Discovery,
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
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
            if let Some(&owner) = discovery.guard_to_cell.get(&cur) {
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

/// Reachable vtable index for resolving `RCallee::Virtual { slot, receiver }` during `cell_form`
/// interprocedural effect propagation and borrow-overlap checking. Fails closed to `None`
/// (opaque) whenever the closed-world vtable set for a principal cannot be proven complete.
#[derive(Default)]
struct CellVtableIndex {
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
            | TypeKind::Slice(pointee) => stack.push(*pointee),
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
            _ => {}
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

impl CellVtableIndex {
    #[expect(
        clippy::too_many_arguments,
        reason = "builds reachable closed-world vtable index across active candidate sets"
    )]
    fn build<F: Borrow<Func>>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        reachable: &BTreeSet<JsName>,
        heap: &crate::analysis::heap::HeapPlan,
        existing_bodies: &BTreeMap<JsName, NativeBody>,
        existing_ssa_bodies: &BTreeMap<JsName, VerifiedFunc<PreAbi>>,
        discovery: &Discovery,
        active_rc: &BTreeSet<TypeId>,
        active_cell: &BTreeSet<TypeId>,
    ) -> Self {
        let mut idx = Self::default();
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
                            _ => {}
                        }
                    }
                }
            }
        }
        idx
    }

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
struct CallEffects {
    shared: BTreeMap<JsName, BTreeSet<TypeId>>,
    exclusive: BTreeMap<JsName, BTreeSet<TypeId>>,
    opaque: BTreeSet<JsName>,
}

fn is_pure_non_borrowing_intrinsic(name: &str) -> bool {
    mires_object::jir::semantic::intrinsic_never_uses_fallback(name)
        || name.starts_with("atomic_")
        || matches!(
            name,
            "size_of"
                | "size_of_val"
                | "min_align_of"
                | "min_align_of_val"
                | "align_of"
                | "align_of_val"
                | "pref_align_of"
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
                | "assert_inhabited"
                | "assert_zero_valid"
                | "assert_mem_uninitialized_valid"
                | "copy"
                | "copy_nonoverlapping"
                | "write_bytes"
                | "compare_bytes"
                | "raw_eq"
                | "offset"
                | "arith_offset"
                | "ptr_offset_from"
                | "ptr_offset_from_unsigned"
                | "write_via_move"
                | "read_via_copy"
                | "typed_swap_nonoverlapping"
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

fn is_default_alloc_foreign_symbol(default_allocator: bool, symbol: Option<&str>) -> bool {
    default_allocator
        && matches!(
            symbol,
            Some("__rust_alloc" | "__rust_alloc_zeroed" | "__rust_realloc" | "__rust_dealloc")
        )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "interprocedural effect summary merges reachable call edges across candidate sets"
)]
fn compute_call_effects<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    default_allocator: bool,
    existing_bodies: &BTreeMap<JsName, NativeBody>,
    existing_ssa_bodies: &BTreeMap<JsName, VerifiedFunc<PreAbi>>,
    discovery: &Discovery,
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
    cell_drop_is_noop: &BTreeSet<TypeId>,
    vtable_idx: &CellVtableIndex,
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
                    CellOpKind::Borrow | CellOpKind::TryBorrow => {
                        shared[idx].insert(info.cell_ty);
                        enqueue(idx, &mut queue, &mut in_queue);
                    }
                    CellOpKind::BorrowMut | CellOpKind::TryBorrowMut | CellOpKind::Replace => {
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
        let Some(func): Option<&Func> = existing_ssa_bodies
            .get(name)
            .map(VerifiedFunc::as_func)
            .or_else(|| {
                funcs
                    .get(name)
                    .and_then(|r| r.as_ref().ok().map(Borrow::borrow))
            })
        else {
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
                        RCallee::Virtual { slot, receiver } => {
                            if let Some(targets) =
                                vtable_idx.resolve_targets(table, &interns.types, *slot, *receiver)
                            {
                                for s in targets {
                                    if let Some(&target_idx) = name_to_idx.get(s) {
                                        add_rev_edge(target_idx, idx, &mut rev_callers);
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
                                default_allocator,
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
    func_name: &str,
    alloc_non_zeroed: bool,
    default_allocator: bool,
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    discovery: &Discovery,
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
    effects: &CallEffects,
    vtable_idx: &CellVtableIndex,
    type_memo: &mut RcCellTypeMemo,
    disq_rc: &mut BTreeSet<TypeId>,
    disq_cell: &mut BTreeSet<TypeId>,
    explain: bool,
) {
    let types = &interns.types;
    let trace_new =
        |before: usize, disq: &BTreeSet<TypeId>, prev: &mut BTreeSet<TypeId>, tag: &str| {
            if explain && disq.len() > before {
                for &c in disq {
                    if prev.insert(c) {
                        eprintln!(
                            "[rc_cell.disq] cell#{:016x} in {func_name}: {tag}",
                            c.0 as u64
                        );
                    }
                }
            }
        };
    let mut prev_disq: BTreeSet<TypeId> = if explain {
        disq_cell.clone()
    } else {
        BTreeSet::new()
    };

    // 1. Signature guard non-escape: guards (`Ref`/`RefMut`/`MutexGuard`/`RwLock*Guard`) and
    //    `LockResult`/`TryLockResult` wrappers may never cross ordinary function boundaries
    //    (except `&PoisonError<G>`/`&TryLockError<G>` parameters such as `Debug::fmt`).
    if !active_cell.is_empty() && !discovery.guard_to_cell.is_empty() {
        let b = disq_cell.len();
        for &arg_ty in &func.sig.arguments {
            type_memo.collect_sig_guards(types, arg_ty, discovery, active_cell, true, disq_cell);
        }
        type_memo.collect_sig_guards(
            types,
            func.sig.result,
            discovery,
            active_cell,
            false,
            disq_cell,
        );
        trace_new(b, disq_cell, &mut prev_disq, "sig_guards");
    }

    let check_guards = !active_cell.is_empty() && !discovery.guard_to_cell.is_empty();
    let val_guard = |v: ValueId| -> GuardValClass {
        if !check_guards {
            return GuardValClass::None;
        }
        func.ty(v).map_or(GuardValClass::None, |ty| {
            classify_guard_ty(types, ty, active_cell, discovery)
        })
    };
    let cell_guard = |c: CellId| -> GuardValClass {
        if !check_guards {
            return GuardValClass::None;
        }
        func.cells.get(c).map_or(GuardValClass::None, |cell| {
            classify_guard_ty(types, cell.ty, active_cell, discovery)
        })
    };
    let disq_any_guard = |g: GuardValClass, disq_cell: &mut BTreeSet<TypeId>| match g {
        GuardValClass::Guard(c)
        | GuardValClass::GuardRef(c)
        | GuardValClass::GuardResult(c)
        | GuardValClass::GuardErr(c)
        | GuardValClass::GuardErrRef(c) => {
            disq_cell.insert(c);
        }
        GuardValClass::None => {}
    };

    let mut has_active_cell_borrow = false;

    // 2. Structural & guard-escape audit over every op and terminator.
    for block in &func.blocks {
        for op in block.all_ops() {
            let b_op = disq_cell.len();
            match &op.kind {
                OpKind::Const(tree) => {
                    if let Some(res) = op.result {
                        if let Some(res_ty) = func.ty(res) {
                            audit_const_tree(
                                tree,
                                res_ty,
                                types,
                                interns,
                                reachable,
                                discovery,
                                active_rc,
                                active_cell,
                                type_memo,
                                disq_rc,
                                disq_cell,
                            );
                        }
                    }
                }
                OpKind::Copy(_) | OpKind::Move(_) => {}
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    if let Some(b_ty) = func.ty(*base) {
                        if active_rc.contains(&b_ty) {
                            disq_rc.insert(b_ty);
                        }
                        if active_cell.contains(&b_ty) {
                            disq_cell.insert(b_ty);
                        }
                        if let Some(&owner) = discovery.guard_to_cell.get(&b_ty) {
                            if active_cell.contains(&owner) {
                                disq_cell.insert(owner);
                            }
                        }
                    }
                    match val_guard(*base) {
                        GuardValClass::GuardResult(c) => {
                            let ok = matches!((*variant, *field), (Some(0 | 1), 0));
                            if !ok {
                                disq_cell.insert(c);
                            }
                        }
                        GuardValClass::GuardErr(c) => {
                            // Unwrapping `TryLockError::Poisoned(PoisonError)` or
                            // `PoisonError::into_inner` in a dead `Err` arm.
                            let ok = matches!((*variant, *field), (Some(0) | None, 0));
                            if !ok {
                                disq_cell.insert(c);
                            }
                        }
                        other => disq_any_guard(other, disq_cell),
                    }
                }
                OpKind::Discriminant(base) => {
                    if let Some(b_ty) = func.ty(*base) {
                        if active_rc.contains(&b_ty) {
                            disq_rc.insert(b_ty);
                        }
                        if active_cell.contains(&b_ty) {
                            disq_cell.insert(b_ty);
                        }
                        if let Some(&owner) = discovery.guard_to_cell.get(&b_ty) {
                            if active_cell.contains(&owner) {
                                disq_cell.insert(owner);
                            }
                        }
                    }
                    match val_guard(*base) {
                        GuardValClass::GuardResult(_) | GuardValClass::GuardErr(_) => {}
                        other => disq_any_guard(other, disq_cell),
                    }
                }
                OpKind::SetDiscriminant { base, .. } => {
                    if let Some(b_ty) = func.ty(*base) {
                        if active_rc.contains(&b_ty) {
                            disq_rc.insert(b_ty);
                        }
                        if active_cell.contains(&b_ty) {
                            disq_cell.insert(b_ty);
                        }
                        if let Some(&owner) = discovery.guard_to_cell.get(&b_ty) {
                            if active_cell.contains(&owner) {
                                disq_cell.insert(owner);
                            }
                        }
                    }
                    disq_any_guard(val_guard(*base), disq_cell);
                }
                OpKind::SetField { base, v, .. } => {
                    if let Some(b_ty) = func.ty(*base) {
                        if active_rc.contains(&b_ty) {
                            disq_rc.insert(b_ty);
                        }
                        if active_cell.contains(&b_ty) {
                            disq_cell.insert(b_ty);
                        }
                        if let Some(&owner) = discovery.guard_to_cell.get(&b_ty) {
                            if active_cell.contains(&owner) {
                                disq_cell.insert(owner);
                            }
                        }
                    }
                    for val in [*base, *v] {
                        disq_any_guard(val_guard(val), disq_cell);
                    }
                }
                OpKind::Aggregate { ty, fields, .. } => {
                    // Constructing `Rc`/`Arc`/cell/guard/lock-result/lock-err directly via an
                    // `Aggregate` outside supported ops produces a baseline representation and
                    // must disqualify it.
                    if active_rc.contains(ty) {
                        disq_rc.insert(*ty);
                    }
                    if active_cell.contains(ty) {
                        disq_cell.insert(*ty);
                    }
                    for map in [
                        &discovery.guard_to_cell,
                        &discovery.guard_result_to_cell,
                        &discovery.guard_err_to_cell,
                    ] {
                        if let Some(&owner) = map.get(ty) {
                            if active_cell.contains(&owner) {
                                disq_cell.insert(owner);
                            }
                        }
                    }
                    for &f in fields {
                        disq_any_guard(val_guard(f), disq_cell);
                    }
                }
                OpKind::Deref(v) => match val_guard(*v) {
                    // `<TryLockError<G> as Debug>::fmt` derefs `&TryLockError<G>` to read its
                    // discriminant.
                    GuardValClass::GuardErrRef(_) => {}
                    other => disq_any_guard(other, disq_cell),
                },
                OpKind::Repeat { v, .. }
                | OpKind::Unary { v, .. }
                | OpKind::VtableEq { fat: v, .. }
                | OpKind::SpillWrite { v, .. } => {
                    disq_any_guard(val_guard(*v), disq_cell);
                }
                OpKind::StoreThrough { ptr, v } => {
                    for val in [*ptr, *v] {
                        disq_any_guard(val_guard(val), disq_cell);
                    }
                }
                OpKind::Binary { l, r, .. } => {
                    for val in [*l, *r] {
                        disq_any_guard(val_guard(val), disq_cell);
                    }
                }
                OpKind::SliceView { ptr, len } => {
                    for val in [*ptr, *len] {
                        disq_any_guard(val_guard(val), disq_cell);
                    }
                }
                OpKind::CellAlloc(_) | OpKind::CellLoad(_) | OpKind::SpillRead(_) => {}
                OpKind::NativeMap(op) => {
                    op.action
                        .for_each_use(|val| disq_any_guard(val_guard(val), disq_cell));
                }
                OpKind::CellStore { cell, v } => match (cell_guard(*cell), val_guard(*v)) {
                    (GuardValClass::Guard(c1), GuardValClass::Guard(c2)) if c1 == c2 => {}
                    (GuardValClass::GuardResult(c1), GuardValClass::GuardResult(c2))
                        if c1 == c2 => {}
                    (GuardValClass::GuardErr(c1), GuardValClass::GuardErr(c2)) if c1 == c2 => {}
                    (GuardValClass::None, GuardValClass::None) => {}
                    (g1, g2) => {
                        disq_any_guard(g1, disq_cell);
                        disq_any_guard(g2, disq_cell);
                    }
                },
                OpKind::BorrowView { root, path, .. } => {
                    if let Some(rty) = root_ty_of(func, root) {
                        let _ = audit_place_path(
                            types,
                            rty,
                            path,
                            discovery,
                            active_rc,
                            active_cell,
                            disq_rc,
                            disq_cell,
                        );
                        match classify_guard_ty(types, rty, active_cell, discovery) {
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
                            GuardValClass::GuardResult(c) => {
                                let ok = matches!(
                                    path.as_slice(),
                                    [
                                        Proj::Downcast { variant: 0 | 1 },
                                        Proj::Field { field: 0, .. }
                                    ]
                                );
                                if !ok {
                                    disq_cell.insert(c);
                                }
                            }
                            GuardValClass::GuardErr(c) => {
                                let ok = path.is_empty()
                                    || matches!(
                                        path.as_slice(),
                                        [
                                            Proj::Downcast { variant: 0 },
                                            Proj::Field { field: 0, .. }
                                        ]
                                    );
                                if !ok {
                                    disq_cell.insert(c);
                                }
                            }
                            GuardValClass::GuardErrRef(c) => {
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
                            discovery,
                            active_rc,
                            active_cell,
                            disq_rc,
                            disq_cell,
                        );
                        disq_any_guard(
                            classify_guard_ty(types, rty, active_cell, discovery),
                            disq_cell,
                        );
                        if let Some(ft) = final_ty {
                            for map in [
                                &discovery.guard_to_cell,
                                &discovery.guard_result_to_cell,
                                &discovery.guard_err_to_cell,
                            ] {
                                if let Some(&owner) = map.get(&ft) {
                                    if active_cell.contains(&owner) {
                                        disq_cell.insert(owner);
                                    }
                                }
                            }
                            // Taking a raw pointer directly to a cell (e.g. `as_ptr` or
                            // layout-offset observation) disqualifies it.
                            let fp = types.peeled(ft);
                            if active_cell.contains(&fp) {
                                disq_cell.insert(fp);
                            }
                        }
                    }
                }
                OpKind::Cast { kind, v, from, to } => {
                    let allow_guard_err_unsize = *kind == CastKind::PointerCoercion
                        && matches!(val_guard(*v), GuardValClass::GuardErrRef(_))
                        && is_safe_ref_to_dyn_coercion(types, *from, *to);
                    if !allow_guard_err_unsize {
                        disq_any_guard(val_guard(*v), disq_cell);
                    }
                    match kind {
                        CastKind::Subtype
                        | CastKind::IntToInt
                        | CastKind::FloatToInt
                        | CastKind::FloatToFloat
                        | CastKind::IntToFloat => {}
                        CastKind::PointerCoercion => {
                            let safe_ref_dyn = is_safe_ref_to_dyn_coercion(types, *from, *to);
                            if is_array_to_slice_coercion(types, *from, *to)
                                || is_same_pointee_mut_to_const_coercion(types, *from, *to)
                                || is_fn_item_to_fn_ptr_coercion(types, *from, *to)
                            {
                                // Preserves element/pointee types identically (no `CoerceUnsized`
                                // type change on any nested `RefCell`/`Mutex`/`RwLock`).
                            } else if safe_ref_dyn {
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
                                    for check_ty in [ty, raw_p] {
                                        if let Some(&owner) = discovery.guard_to_cell.get(&check_ty)
                                        {
                                            if active_cell.contains(&owner) {
                                                disq_cell.insert(owner);
                                            }
                                        }
                                        if let Some(&owner) =
                                            discovery.guard_result_to_cell.get(&check_ty)
                                        {
                                            if active_cell.contains(&owner) {
                                                disq_cell.insert(owner);
                                            }
                                        }
                                        if !allow_guard_err_unsize {
                                            if let Some(&owner) =
                                                discovery.guard_err_to_cell.get(&check_ty)
                                            {
                                                if active_cell.contains(&owner) {
                                                    disq_cell.insert(owner);
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                // Structural `CoerceUnsized` (e.g. `Rc<RefCell<[T; N]>> ->
                                // Rc<RefCell<[T]>>`, `Box<Mutex<Concrete>> -> Box<Mutex<dyn Tr>>`)
                                // or `&T -> *const T` can change a nested cell's monomorphic
                                // `TypeId` into an unsized baseline cell: fail closed on every
                                // active `Rc`/cell/guard mentioned in `from` or `to`.
                                type_memo.collect_mentioned_targets(
                                    types,
                                    *from,
                                    discovery,
                                    active_rc,
                                    active_cell,
                                    disq_rc,
                                    disq_cell,
                                );
                                type_memo.collect_mentioned_targets(
                                    types,
                                    *to,
                                    discovery,
                                    active_rc,
                                    active_cell,
                                    disq_rc,
                                    disq_cell,
                                );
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
                            }
                        }
                        CastKind::Transmute
                        | CastKind::PtrToPtr
                        | CastKind::PointerExposeProvenance
                        | CastKind::PointerWithExposedProvenance
                        | CastKind::FnPtrToPtr => {
                            if !is_harmless_rc_cell_cast(
                                func,
                                interns,
                                op.result,
                                kind,
                                *from,
                                *to,
                                alloc_non_zeroed,
                                discovery,
                                active_rc,
                                active_cell,
                            ) {
                                type_memo.collect_mentioned_targets(
                                    types,
                                    *from,
                                    discovery,
                                    active_rc,
                                    active_cell,
                                    disq_rc,
                                    disq_cell,
                                );
                                type_memo.collect_mentioned_targets(
                                    types,
                                    *to,
                                    discovery,
                                    active_rc,
                                    active_cell,
                                    disq_rc,
                                    disq_cell,
                                );
                            }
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
                            CellOpKind::Borrow
                                | CellOpKind::BorrowMut
                                | CellOpKind::TryBorrow
                                | CellOpKind::TryBorrowMut
                                | CellOpKind::Replace
                        ) {
                            has_active_cell_borrow = true;
                        }
                    }
                    // Verify guard values/refs only flow into supported guard ops.
                    for (idx, &arg) in args.iter().enumerate() {
                        match val_guard(arg) {
                            GuardValClass::Guard(c) | GuardValClass::GuardResult(c) => {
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
                            GuardValClass::GuardErr(c) | GuardValClass::GuardErrRef(c) => {
                                // Only allowed when passing `PoisonError<G>` / `TryLockError<G>`
                                // (by value or `&`) to a direct reachable function (whose body is
                                // audited, e.g. `core::result::unwrap_failed` or `Debug::fmt` in
                                // the unreachable `Err` arm).
                                let ok = match callee {
                                    RCallee::Direct { link_name, .. } => interns
                                        .str(*link_name)
                                        .is_some_and(|s| reachable.contains(s)),
                                    _ => false,
                                };
                                if !ok {
                                    disq_cell.insert(c);
                                }
                            }
                            GuardValClass::None => {}
                        }
                    }
                    // Verify any call producing a guard or `LockResult`/`TryLockResult` is an
                    // active supported cell borrow op.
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
                                    disq_cell.insert(c);
                                }
                            }
                            GuardValClass::GuardRef(c)
                            | GuardValClass::GuardErr(c)
                            | GuardValClass::GuardErrRef(c) => {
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
                        disq_any_guard(val_guard(arg), disq_cell);
                    }
                    let iname_str = interns.str(*iname).unwrap_or("");
                    let safe_value_intrinsic = matches!(
                        iname_str,
                        "read_via_copy"
                            | "write_via_move"
                            | "typed_swap_nonoverlapping"
                            | "copy"
                            | "copy_nonoverlapping"
                            | "offset"
                            | "arith_offset"
                            | "ptr_offset_from"
                            | "ptr_offset_from_unsigned"
                            | "assert_inhabited"
                            | "assert_mem_uninitialized_valid"
                            | "size_of"
                            | "size_of_val"
                            | "min_align_of"
                            | "min_align_of_val"
                            | "align_of"
                            | "align_of_val"
                            | "pref_align_of"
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
                                discovery,
                                active_rc,
                                active_cell,
                                disq_rc,
                                disq_cell,
                            );
                        }
                        for &a in args {
                            if let Some(at) = func.ty(a) {
                                type_memo.collect_mentioned_targets(
                                    types,
                                    at,
                                    discovery,
                                    active_rc,
                                    active_cell,
                                    disq_rc,
                                    disq_cell,
                                );
                            }
                        }
                        if let Some(rt) = op.result.and_then(|r| func.ty(r)) {
                            type_memo.collect_mentioned_targets(
                                types,
                                rt,
                                discovery,
                                active_rc,
                                active_cell,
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
                                discovery,
                                active_rc,
                                active_cell,
                                disq_rc,
                                disq_cell,
                            );
                        }
                    }
                    if let Some(rt) = op.result.and_then(|r| func.ty(r)) {
                        type_memo.collect_mentioned_targets(
                            types,
                            rt,
                            discovery,
                            active_rc,
                            active_cell,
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
                            discovery,
                            active_rc,
                            active_cell,
                            disq_rc,
                            disq_cell,
                        );
                        let is_cell_drop = |cell_ty: TypeId, expected: CellOpKind| {
                            matches!(glue, DropGlue::Direct(d) if interns
                                .str(d.link_name)
                                .and_then(|s| discovery.supported_cell_items.get(s))
                                .is_some_and(|info| info.cell_ty == cell_ty && info.op == expected))
                        };
                        match classify_guard_ty(types, rty, active_cell, discovery) {
                            GuardValClass::Guard(c) => {
                                let ok =
                                    path.is_empty() && is_cell_drop(c, CellOpKind::GuardDropGlue);
                                if !ok {
                                    disq_cell.insert(c);
                                }
                            }
                            GuardValClass::GuardResult(c) => {
                                let ok = (path.is_empty()
                                    && is_cell_drop(c, CellOpKind::GuardResultDropGlue))
                                    || (matches!(
                                        path.as_slice(),
                                        [
                                            Proj::Downcast { variant: 0 },
                                            Proj::Field { field: 0, .. }
                                        ]
                                    ) && is_cell_drop(c, CellOpKind::GuardDropGlue))
                                    || (matches!(
                                        path.as_slice(),
                                        [
                                            Proj::Downcast { variant: 1 },
                                            Proj::Field { field: 0, .. }
                                        ]
                                    ) && is_cell_drop(c, CellOpKind::GuardResultDropGlue));
                                if !ok {
                                    disq_cell.insert(c);
                                }
                            }
                            GuardValClass::GuardErr(c) => {
                                let ok = (path.is_empty()
                                    && is_cell_drop(c, CellOpKind::GuardResultDropGlue))
                                    || (matches!(
                                        path.as_slice(),
                                        [
                                            Proj::Downcast { variant: 0 },
                                            Proj::Field { field: 0, .. }
                                        ]
                                    ) && is_cell_drop(c, CellOpKind::GuardResultDropGlue))
                                    || (matches!(path.as_slice(), [Proj::Field { field: 0, .. }])
                                        && is_cell_drop(c, CellOpKind::GuardDropGlue));
                                if !ok {
                                    disq_cell.insert(c);
                                }
                            }
                            GuardValClass::GuardRef(c) | GuardValClass::GuardErrRef(c) => {
                                disq_cell.insert(c);
                            }
                            GuardValClass::None => {}
                        }
                    }
                }
                OpKind::Assert { cond, .. } => {
                    disq_any_guard(val_guard(*cond), disq_cell);
                }
            }
            if explain && disq_cell.len() > b_op {
                let tag = match &op.kind {
                    OpKind::Const(_) => "op:Const".to_owned(),
                    OpKind::Field { .. } => "op:Field".to_owned(),
                    OpKind::Aggregate { ty, fields, .. } => {
                        let f_cls: Vec<_> = fields.iter().map(|&f| val_guard(f)).collect();
                        format!("op:Aggregate(ty={ty:?} f_cls={f_cls:?})")
                    }
                    OpKind::BorrowView { path, .. } => format!("op:BorrowView(len={})", path.len()),
                    OpKind::RawView { path, .. } => format!("op:RawView(len={})", path.len()),
                    OpKind::Cast { kind, .. } => format!("op:Cast({kind:?})"),
                    OpKind::Call { callee, .. } => match callee {
                        RCallee::Direct { link_name, .. } => {
                            format!("op:Call(Direct:{})", interns.str(*link_name).unwrap_or("?"))
                        }
                        RCallee::Virtual { slot, .. } => format!("op:Call(Virtual:{slot})"),
                        other => format!("op:Call({other:?})"),
                    },
                    OpKind::Intrinsic { name, .. } => {
                        format!("op:Intrinsic({})", interns.str(*name).unwrap_or("?"))
                    }
                    OpKind::Drop { path, .. } => format!("op:Drop(len={})", path.len()),
                    other => format!("op:{:?}", std::mem::discriminant(other)),
                };
                trace_new(b_op, disq_cell, &mut prev_disq, &tag);
            }
        }
        let b_term = disq_cell.len();
        match &block.term {
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) | RTerm::Switch { scrut: v, .. } => {
                disq_any_guard(val_guard(*v), disq_cell);
            }
            _ => {}
        }
        trace_new(b_term, disq_cell, &mut prev_disq, "term:guard");
    }

    // 3. Forward CFG worklist for guard-overlap / re-entrancy / unwind-poisoning checking (only
    //    when this function actually borrows an active cell).
    if has_active_cell_borrow {
        let b_ov = disq_cell.len();
        check_func_guard_overlap(
            func_name,
            default_allocator,
            func,
            interns,
            table,
            reachable,
            heap,
            discovery,
            active_rc,
            active_cell,
            effects,
            vtable_idx,
            disq_cell,
            explain,
        );
        trace_new(b_ov, disq_cell, &mut prev_disq, "guard_overlap");
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "CFG dataflow checks borrow overlap and unwind poisoning against interprocedural effect summaries"
)]
fn check_func_guard_overlap(
    func_name: &str,
    default_allocator: bool,
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    discovery: &Discovery,
    active_rc: &BTreeSet<TypeId>,
    active_cell: &BTreeSet<TypeId>,
    effects: &CallEffects,
    vtable_idx: &CellVtableIndex,
    disq_cell: &mut BTreeSet<TypeId>,
    explain: bool,
) {
    let n_blocks = func.blocks.len();
    if n_blocks == 0 {
        return;
    }
    let types = &interns.types;
    // Map `Discriminant(res)` values (and copies/moves thereof) back to `(res, cell_ty)` when
    // `res` is a `GuardResult` (`LockResult<G>` / `TryLockResult<G>`), so `Switch` only propagates
    // into the live `Ok` (variant 0) arm and ignores the unreachable `Err` arm.
    let mut discr_of_guard_result: HashMap<ValueId, (ValueId, TypeId)> = HashMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Discriminant(base) => {
                    if let (Some(res), Some(base_ty)) = (op.result, func.ty(*base)) {
                        if let GuardValClass::GuardResult(cell_ty) =
                            classify_guard_ty(types, base_ty, active_cell, discovery)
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
                _ => {}
            }
        }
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

    let check_direct_callee_conflict =
        |bi: usize,
         oi: usize,
         s: &str,
         state: &GuardFlowState,
         disq_cell: &mut BTreeSet<TypeId>| {
            if let Some(info) = discovery.supported_rc_items.get(s) {
                if active_rc.contains(&info.rc_ty) {
                    return;
                }
            }
            if let Some(info) = discovery.supported_cell_items.get(s) {
                if active_cell.contains(&info.cell_ty) {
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
                                disq_cell.insert(info.cell_ty);
                            }
                        }
                        CellOpKind::BorrowMut | CellOpKind::TryBorrowMut | CellOpKind::Replace => {
                            if state.active.iter().any(|t| t.cell_ty == info.cell_ty) {
                                disq_cell.insert(info.cell_ty);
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
                            let c_shared = effects.shared.get(s);
                            let c_excl = effects.exclusive.get(s);
                            let c_opaque = effects.opaque.contains(s);
                            check_call_conflict(state, c_shared, c_excl, c_opaque, disq_cell);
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
        };

    let check_poison_on_possible_panic =
        |state: &GuardFlowState, disq_cell: &mut BTreeSet<TypeId>| {
            for tok in &state.active {
                if tok.is_mut
                    && discovery
                        .cell_candidates
                        .get(&tok.cell_ty)
                        .is_some_and(|c| c.can_poison)
                {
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
                    check_direct_callee_conflict(bi, oi, s, state, disq_cell);
                }
                RCallee::Virtual { slot, receiver } => {
                    if let Some(targets) =
                        vtable_idx.resolve_targets(table, types, *slot, *receiver)
                    {
                        for s in targets {
                            check_direct_callee_conflict(bi, oi, s, state, disq_cell);
                        }
                    } else {
                        check_call_conflict(state, None, None, true, disq_cell);
                    }
                }
                RCallee::Runtime { .. } | RCallee::Nop => {}
                RCallee::Foreign { symbol, .. }
                    if is_default_alloc_foreign_symbol(default_allocator, interns.str(*symbol)) => {
                }
                RCallee::Indirect { .. } | RCallee::Foreign { .. } => {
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
                            && matches!(
                                info.op,
                                CellOpKind::GuardDropGlue | CellOpKind::GuardResultDropGlue
                            )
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
            OpKind::Assert { .. } => {
                check_poison_on_possible_panic(state, disq_cell);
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
            OpKind::Field {
                base,
                variant: Some(0),
                field: 0,
            } => {
                if let (Some(res), Some(base_ty)) = (op.result, func.ty(*base)) {
                    if matches!(
                        classify_guard_ty(types, base_ty, active_cell, discovery),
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
            } => {
                let info = interns
                    .str(d.link_name)
                    .and_then(|s| discovery.supported_cell_items.get(s))
                    .filter(|info| active_cell.contains(&info.cell_ty));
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
            let b = disq_cell.len();
            check_op_conflicts(bi, oi, op, &state, disq_cell);
            if explain && disq_cell.len() > b {
                eprintln!(
                    "[rc_cell.overlap] in {func_name} bb{bi}#{oi} conflict on {:?} (vtable_opaque={})",
                    match &op.kind {
                        OpKind::Call { callee: RCallee::Direct { link_name, .. }, .. } => {
                            let s = interns.str(*link_name).unwrap_or("?");
                            format!(
                                "Direct({s}, opaque={}, sh={}, ex={})",
                                effects.opaque.contains(s),
                                effects.shared.get(s).map_or(0, BTreeSet::len),
                                effects.exclusive.get(s).map_or(0, BTreeSet::len)
                            )
                        }
                        OpKind::Call { callee: RCallee::Virtual { slot, .. }, .. } => {
                            format!("Virtual(slot={slot})")
                        }
                        OpKind::Drop { glue: DropGlue::Direct(d), .. } => {
                            let s = interns.str(d.link_name).unwrap_or("?");
                            format!("Drop({s}, opaque={})", effects.opaque.contains(s))
                        }
                        OpKind::Drop { glue: DropGlue::Dynamic, .. } => "Drop(Dynamic)".to_owned(),
                        other => format!("{:?}", std::mem::discriminant(other)),
                    },
                    vtable_idx.world_opaque
                );
            }
            let b2 = disq_cell.len();
            apply_op_state(bi, oi, op, &mut state, disq_cell);
            if explain && disq_cell.len() > b2 {
                eprintln!("[rc_cell.overlap] in {func_name} bb{bi}#{oi} apply_op_state disq");
            }
        }
        let invoke_oi = block.plain_ops.len();
        match &block.term {
            RTerm::Goto(target) => {
                propagate(target, &state, &mut entry_states, &mut queue, &mut in_queue);
            }
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                let live_ok_only = discr_of_guard_result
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
                    propagate(
                        ok_target,
                        &state,
                        &mut entry_states,
                        &mut queue,
                        &mut in_queue,
                    );
                } else {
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
            }
            RTerm::Invoke { op, normal, unwind } => {
                let raw_op = op.as_op();
                check_op_conflicts(bi, invoke_oi, raw_op, &state, disq_cell);
                // Any active exclusive lock on a poison-tracking `Mutex`/`RwLock` that crosses
                // an unwind edge would poison the lock if the invoke throws -> fail closed.
                check_poison_on_possible_panic(&state, disq_cell);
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

pub(crate) fn wrap_rc_target(rc_direct: bool, target: jsast::Expr) -> jsast::Expr {
    if rc_direct {
        target
    } else {
        jsast::object_of(vec![("ptr", target)])
    }
}

pub(crate) fn build_rc_slice_copy_stmts(
    src: jsast::Expr,
    elem_ta: Option<TypedArrayKind>,
    l_name: &str,
    dst_name: &str,
    sb_name: &str,
    so_name: &str,
    i_name: &str,
) -> (Vec<jsast::Stmt>, jsast::Expr) {
    let l_id = jsast::id(l_name);
    let dst_id = jsast::id(dst_name);
    let sb_id = jsast::id(sb_name);
    let so_id = jsast::id(so_name);
    let i_id = jsast::id(i_name);
    let (empty_expr, fast_cond, fast_copy, fallback_alloc) = match elem_ta {
        Some(ta) => {
            let ctor = jsast::id(ta.ctor_name());
            (
                jsast::new(ctor.clone(), vec![jsast::num(0)]),
                jsast::binary(
                    jsast::BinOp::Instanceof,
                    ptr::slot_buf(src.clone()),
                    ctor.clone(),
                ),
                jsast::method_call(
                    ptr::slot_buf(src.clone()),
                    "slice",
                    vec![
                        ptr::slot_off(src.clone()),
                        jsast::binary(jsast::BinOp::Add, ptr::slot_off(src.clone()), l_id.clone()),
                    ],
                ),
                jsast::new(ctor, vec![l_id.clone()]),
            )
        }
        None => (
            jsast::array(vec![]),
            jsast::method_call(
                jsast::id("Array"),
                "isArray",
                vec![ptr::slot_buf(src.clone())],
            ),
            jsast::method_call(
                ptr::slot_buf(src.clone()),
                "slice",
                vec![
                    ptr::slot_off(src.clone()),
                    jsast::binary(jsast::BinOp::Add, ptr::slot_off(src.clone()), l_id.clone()),
                ],
            ),
            jsast::new(jsast::id("Array"), vec![l_id.clone()]),
        ),
    };
    let copy_loop = jsast::while_(
        jsast::binary(jsast::BinOp::Lt, i_id.clone(), l_id.clone()),
        vec![
            jsast::assign_stmt(
                jsast::AssignTarget::Index(Box::new(dst_id.clone()), Box::new(i_id.clone())),
                jsast::index(sb_id, jsast::binary(jsast::BinOp::Add, so_id, i_id)),
            ),
            jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                jsast::AssignTarget::ident(i_name.to_owned()),
                jsast::num(1),
            )),
        ],
    );
    let stmts = vec![
        jsast::const_(l_name, ptr::slot_len(src.clone())),
        jsast::let_uninit(dst_name),
        jsast::if_else(
            jsast::binary(jsast::BinOp::StrictEq, l_id.clone(), jsast::num(0)),
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(dst_name.to_owned()),
                empty_expr,
            )],
            vec![jsast::if_else(
                fast_cond,
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident(dst_name.to_owned()),
                    fast_copy,
                )],
                vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(dst_name.to_owned()),
                        fallback_alloc,
                    ),
                    jsast::const_(sb_name, ptr::slot_buf(src.clone())),
                    jsast::const_(so_name, ptr::slot_off(src)),
                    jsast::let_(i_name, jsast::num(0)),
                    copy_loop,
                ],
            )],
        ),
    ];
    let slice_target = ptr::fat_slice(dst_id, jsast::num(0), l_id);
    (stmts, slice_target)
}

pub(crate) fn build_rc_same_alloc_expr(
    payload_kind: RcPayloadKind,
    ta: jsast::Expr,
    tb: jsast::Expr,
) -> jsast::Expr {
    let direct_eq = jsast::binary(jsast::BinOp::StrictEq, ta.clone(), tb.clone());
    match payload_kind {
        RcPayloadKind::Str
        | RcPayloadKind::Sized { indirect: true, .. }
        | RcPayloadKind::Slice {
            elem_utf16_str: true,
            ..
        } => direct_eq,
        RcPayloadKind::Sized {
            indirect: false, ..
        } => jsast::binary(
            jsast::BinOp::Or,
            direct_eq,
            jsast::binary(
                jsast::BinOp::And,
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    ptr::slot_buf(ta.clone()),
                    ptr::slot_buf(tb.clone()),
                ),
                jsast::binary(jsast::BinOp::StrictEq, ptr::slot_off(ta), ptr::slot_off(tb)),
            ),
        ),
        RcPayloadKind::Slice { .. } => jsast::binary(
            jsast::BinOp::Or,
            direct_eq,
            jsast::binary(
                jsast::BinOp::And,
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        ptr::slot_buf(ta.clone()),
                        ptr::slot_buf(tb.clone()),
                    ),
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        ptr::slot_off(ta.clone()),
                        ptr::slot_off(tb.clone()),
                    ),
                ),
                jsast::binary(jsast::BinOp::StrictEq, ptr::slot_len(ta), ptr::slot_len(tb)),
            ),
        ),
    }
}

fn build_rc_native_body(cand: &RcCandidate, op: RcOpKind) -> NativeBody {
    let p0 = "$native0".to_owned();
    let arg0 = jsast::id("$native0");
    match op {
        RcOpKind::New => {
            let RcPayloadKind::Sized { indirect, zst } = cand.payload_kind else {
                unreachable!("invariant: RcNew requires sized payload");
            };
            let target = if indirect {
                arg0
            } else if zst {
                ptr::slot(jsast::array(vec![jsast::undefined()]), jsast::num(0))
            } else {
                ptr::slot(jsast::array(vec![arg0]), jsast::num(0))
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, target))],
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
        RcOpKind::FromVec => {
            let RcPayloadKind::Slice {
                elem_zst,
                elem_align,
                elem_utf16_str,
                ..
            } = cand.payload_kind
            else {
                unreachable!("invariant: RcFromVec requires slice payload");
            };
            let target = if elem_utf16_str {
                jsast::member(arg0, "buf")
            } else {
                let buf = if elem_zst {
                    jsast::num(elem_align as f64)
                } else {
                    jsast::member(arg0.clone(), "buf")
                };
                ptr::fat_slice(buf, jsast::num(0), jsast::member(arg0, "len"))
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, target))],
            }
        }
        RcOpKind::FromSliceCopy => {
            let RcPayloadKind::Slice {
                elem_zst,
                elem_align,
                elem_ta,
                elem_utf16_str,
                ..
            } = cand.payload_kind
            else {
                unreachable!("invariant: RcFromSliceCopy requires slice payload");
            };
            if elem_utf16_str {
                return NativeBody {
                    parameters: vec![p0],
                    statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, arg0))],
                };
            }
            if elem_zst {
                let target = ptr::fat_slice(
                    jsast::num(elem_align as f64),
                    jsast::num(0),
                    ptr::slot_len(arg0),
                );
                return NativeBody {
                    parameters: vec![p0],
                    statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, target))],
                };
            }
            let (mut stmts, target) =
                build_rc_slice_copy_stmts(arg0, elem_ta, "$rl", "$rdst", "$rsb", "$rso", "$ri");
            stmts.push(jsast::ret(wrap_rc_target(cand.rc_direct, target)));
            NativeBody {
                parameters: vec![p0],
                statements: stmts,
            }
        }
        RcOpKind::FromBox => {
            let target = match cand.payload_kind {
                RcPayloadKind::Slice { .. } => arg0,
                RcPayloadKind::Str => call_rt(
                    ShimHelper::BstrOf,
                    vec![
                        ptr::slot_buf(arg0.clone()),
                        ptr::slot_off(arg0.clone()),
                        ptr::slot_len(arg0),
                    ],
                ),
                RcPayloadKind::Sized { zst: true, .. } => {
                    ptr::slot(jsast::array(vec![jsast::undefined()]), jsast::num(0))
                }
                RcPayloadKind::Sized { indirect: true, .. } => ptr::slot_element(arg0),
                RcPayloadKind::Sized {
                    indirect: false,
                    zst: false,
                } => arg0,
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, target))],
            }
        }
        RcOpKind::FromStr => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, arg0))],
        },
        RcOpKind::FromString => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(wrap_rc_target(
                cand.rc_direct,
                jsast::member(arg0, "s"),
            ))],
        },
        RcOpKind::SameAlloc => {
            let p1 = "$native1".to_owned();
            let arg1 = jsast::id("$native1");
            let unwrap = |arg: jsast::Expr| {
                if cand.rc_direct {
                    jsast::index(ptr::slot_buf(arg.clone()), ptr::slot_off(arg))
                } else {
                    jsast::member(arg, "ptr")
                }
            };
            let ta_expr = unwrap(arg0);
            let tb_expr = unwrap(arg1);
            let stmts = match cand.payload_kind {
                RcPayloadKind::Str
                | RcPayloadKind::Sized { indirect: true, .. }
                | RcPayloadKind::Slice {
                    elem_utf16_str: true,
                    ..
                } => {
                    vec![jsast::ret(build_rc_same_alloc_expr(
                        cand.payload_kind,
                        ta_expr,
                        tb_expr,
                    ))]
                }
                _ => vec![
                    jsast::const_("$ra", ta_expr),
                    jsast::const_("$rb", tb_expr),
                    jsast::ret(build_rc_same_alloc_expr(
                        cand.payload_kind,
                        jsast::id("$ra"),
                        jsast::id("$rb"),
                    )),
                ],
            };
            NativeBody {
                parameters: vec![p0, p1],
                statements: stmts,
            }
        }
    }
}

fn build_cell_native_body(
    cand: &CellCandidate,
    info: SupportedCellItem,
    drop_is_noop: bool,
) -> NativeBody {
    let p0 = "$native0".to_owned();
    let arg0 = jsast::id("$native0");
    let deref_expr = |recv: jsast::Expr| {
        if cand.payload_indirect {
            jsast::member(recv, "value")
        } else {
            ptr::slot(recv, jsast::string("value"))
        }
    };
    let wrap_ok = |expr: jsast::Expr| match info.lock_ok_repr {
        Some(repr) => repr.wrap_ok(expr),
        None => expr,
    };
    match info.op {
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
        CellOpKind::Borrow
        | CellOpKind::BorrowMut
        | CellOpKind::TryBorrow
        | CellOpKind::TryBorrowMut => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(wrap_ok(arg0))],
        },
        CellOpKind::IntoInner => {
            let val = if cand.payload_zst {
                jsast::undefined()
            } else {
                jsast::member(arg0, "value")
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(wrap_ok(val))],
            }
        }
        CellOpKind::GetMut => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(wrap_ok(deref_expr(arg0)))],
        },
        CellOpKind::RefDeref | CellOpKind::RefMutDeref | CellOpKind::RefMutDerefMut => {
            let cell_obj = if info.guard_direct {
                jsast::index(ptr::slot_buf(arg0.clone()), ptr::slot_off(arg0))
            } else {
                arg0
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(deref_expr(cell_obj))],
            }
        }
        CellOpKind::IsPoisoned => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(jsast::Expr::Bool(false))],
        },
        CellOpKind::ClearPoison | CellOpKind::GuardDropGlue | CellOpKind::GuardResultDropGlue => {
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret_void()],
            }
        }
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
                    .expect("invariant: non-noop cell drop glue must have elem_drop_glue");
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
/// `RefCell`/`Mutex`/`RwLock` replacements directly into `outcome`.
#[expect(
    clippy::too_many_lines,
    reason = "joint monotone fixpoint and NativeBody/inline-op commitment for Rc/Arc and RefCell/Mutex/RwLock"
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

    let mut discovery = discover_candidates(
        table,
        live,
        cx,
        default_allocator,
        &outcome.bodies,
        &outcome.ssa_bodies,
    );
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

        // 1. Coinductive payload drop-free check for active `Rc`/`Arc` and cell drop elision.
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
                &outcome.committed_native_types,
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
                    &outcome.committed_native_types,
                    default_allocator,
                    cx.heap,
                ) {
                    cell_drop_is_noop.insert(cell_ty);
                    continue;
                }
            }
            if cand.elem_drop_glue.is_none()
                && discovery
                    .supported_cell_items
                    .values()
                    .any(|info| info.cell_ty == cell_ty && info.op == CellOpKind::DropGlue)
            {
                cand.state =
                    PlanState::Declined("legality.drop-glue missing cell payload drop glue");
                demoted = true;
            }
        }
        if demoted {
            continue;
        }

        // 2. Reachability excluding active `Rc`/cell bodies and committed `outcome.bodies` / `ssa_bodies`.
        let reachable = reachable_excluding_active(
            table,
            funcs,
            live,
            cx,
            &outcome.bodies,
            &outcome.ssa_bodies,
            &discovery,
            &active_rc,
            &active_cell,
            &cell_drop_is_noop,
        );

        // 3. Closed-world vtable index + interprocedural call-effect summary (only needed when at
        //    least one cell is active).
        let (vtable_idx, effects) = if active_cell.is_empty() {
            (CellVtableIndex::default(), CallEffects::default())
        } else {
            let vtable_idx = CellVtableIndex::build(
                table,
                funcs,
                &reachable,
                cx.heap,
                &outcome.bodies,
                &outcome.ssa_bodies,
                &discovery,
                &active_rc,
                &active_cell,
            );
            let effects = compute_call_effects(
                table,
                funcs,
                &reachable,
                cx,
                default_allocator,
                &outcome.bodies,
                &outcome.ssa_bodies,
                &discovery,
                &active_rc,
                &active_cell,
                &cell_drop_is_noop,
                &vtable_idx,
            );
            (vtable_idx, effects)
        };

        // 4. Audit every reachable item.
        let explain = crate::env::knob_enabled(crate::env::EnvKnob::ExplainRepr);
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
            let b_item = disq_cell.len();

            if item.linkage.is_exported() || item.linkage.is_root() {
                if let Some(body) = item.jir.body_ref() {
                    if let Some(sig) = body.fn_signature() {
                        for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                            type_memo.collect_mentioned_targets(
                                types,
                                ty,
                                &discovery,
                                &active_rc,
                                &active_cell,
                                &mut disq_rc,
                                &mut disq_cell,
                            );
                        }
                    } else if let Some(st) = body.as_static() {
                        type_memo.collect_mentioned_targets(
                            types,
                            st.ty,
                            &discovery,
                            &active_rc,
                            &active_cell,
                            &mut disq_rc,
                            &mut disq_cell,
                        );
                    } else if let Some(vt) = body.as_vtable() {
                        type_memo.collect_mentioned_targets(
                            types,
                            vt.concrete,
                            &discovery,
                            &active_rc,
                            &active_cell,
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

            let func: &Func = match outcome
                .ssa_bodies
                .get(name)
                .map(VerifiedFunc::as_func)
                .or_else(|| {
                    funcs
                        .get(name)
                        .and_then(|r| r.as_ref().ok().map(Borrow::borrow))
                }) {
                Some(func) => func,
                None => {
                    if let Some(body) = item.jir.body() {
                        match body {
                            Body::Static(st) => {
                                audit_const_tree(
                                    &st.init,
                                    st.ty,
                                    types,
                                    interns,
                                    &reachable,
                                    &discovery,
                                    &active_rc,
                                    &active_cell,
                                    &mut type_memo,
                                    &mut disq_rc,
                                    &mut disq_cell,
                                );
                            }
                            Body::Vtable(vt) => {
                                if active_rc.contains(&vt.concrete) {
                                    disq_rc.insert(vt.concrete);
                                }
                                let p = types.peeled(vt.concrete);
                                if active_rc.contains(&p) {
                                    disq_rc.insert(p);
                                }
                                if let Some(&owner) = discovery.guard_to_cell.get(&vt.concrete) {
                                    if active_cell.contains(&owner) {
                                        disq_cell.insert(owner);
                                    }
                                }
                                if let Some(&owner) =
                                    discovery.guard_result_to_cell.get(&vt.concrete)
                                {
                                    if active_cell.contains(&owner) {
                                        disq_cell.insert(owner);
                                    }
                                }
                                let method_ok = |s: &str| {
                                    let Some(t) = reachable.get(s) else {
                                        return false;
                                    };
                                    outcome.bodies.contains_key(t)
                                        || outcome.ssa_bodies.contains_key(t)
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
                                        &discovery,
                                        &active_rc,
                                        &active_cell,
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
                                        &discovery,
                                        &active_rc,
                                        &active_cell,
                                        &mut disq_rc,
                                        &mut disq_cell,
                                    );
                                }
                            }
                        }
                    }
                    if explain && disq_cell.len() > b_item {
                        eprintln!("[rc_cell.disq] non-func item {name} kind={:?}", item.kind);
                    }
                    continue;
                }
            };
            if explain && disq_cell.len() > b_item {
                eprintln!("[rc_cell.disq] exported/root item {name}");
            }

            let (item_crate_name, item_path) =
                crate::lower::semantic_ops::item_origin_info(item, interns);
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

            audit_function(
                name.as_str(),
                alloc_non_zeroed,
                default_allocator,
                func,
                interns,
                table,
                &reachable,
                heap,
                &discovery,
                &active_rc,
                &active_cell,
                &effects,
                &vtable_idx,
                &mut type_memo,
                &mut disq_rc,
                &mut disq_cell,
                explain,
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
                        "legality.cell-overlap cell observed by unsupported op, escaping guard, overlapping lock, or unwind poison",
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
                        let (payload_indirect, payload_zst) = match cand.payload_kind {
                            RcPayloadKind::Sized { indirect, zst } => (indirect, zst),
                            RcPayloadKind::Slice { .. } | RcPayloadKind::Str => (false, false),
                        };
                        outcome.rc_cell_ops.insert(
                            name.clone(),
                            RcCellInlineOp {
                                op: std_op,
                                payload_indirect,
                                payload_zst,
                                rc_payload: Some(cand.payload_kind),
                                rc_direct: cand.rc_direct,
                                guard_direct: false,
                                lock_ok_repr: None,
                            },
                        );
                    }
                    if matches!(op, RcOpKind::Drop | RcOpKind::DropGlue) {
                        outcome.noop_drop_glues.insert(name.clone());
                    }
                }
                outcome.committed_native_types.insert(rc_ty);
                outcome.committed_rc_cell_types.insert(rc_ty);
                outcome.committed_rcfree_types.insert(rc_ty);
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
    let mut cell_items_by_ty: BTreeMap<TypeId, Vec<(JsName, SupportedCellItem)>> = BTreeMap::new();
    for name in &final_reachable {
        if let Some(&info) = discovery.supported_cell_items.get(name) {
            cell_items_by_ty
                .entry(info.cell_ty)
                .or_default()
                .push((name.clone(), info));
        }
    }
    for (&cell_ty, cand) in &discovery.cell_candidates {
        let items_for_ty = cell_items_by_ty.get(&cell_ty);
        let subject = format!("{}#{:016x}", cand.kind.label(), cell_ty.0 as u64);
        let alternatives = vec!["baseline".to_owned(), "cell_form".to_owned()];
        match cand.state {
            PlanState::Active => {
                let Some(items_list) = items_for_ty.filter(|v| !v.is_empty()) else {
                    continue;
                };
                let drop_is_noop = final_cell_drop_noop.contains(&cell_ty);
                let mut touched_set = BTreeSet::new();
                for (name, info) in items_list {
                    let body = build_cell_native_body(cand, *info, drop_is_noop);
                    outcome.bodies.insert(name.clone(), body);
                    outcome.touched.insert(name.clone());
                    touched_set.insert(name.clone());
                    if let Some(std_op) = info.std_op {
                        outcome.rc_cell_ops.insert(
                            name.clone(),
                            RcCellInlineOp {
                                op: std_op,
                                payload_indirect: cand.payload_indirect,
                                payload_zst: cand.payload_zst,
                                rc_payload: None,
                                rc_direct: false,
                                guard_direct: info.guard_direct,
                                lock_ok_repr: info.lock_ok_repr,
                            },
                        );
                    }
                    if matches!(
                        info.op,
                        CellOpKind::GuardDropGlue | CellOpKind::GuardResultDropGlue
                    ) || (info.op == CellOpKind::DropGlue && drop_is_noop)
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

    #[derive(Clone, Copy)]
    enum RwLockCase {
        AbortClean,
        AbortWithAllocAndCasts,
        CustomAllocConflict,
        BadZstRoundtrip,
        UnsizedCellCoercion,
        VirtualConflict,
        OverlappingWrite,
        PoisonAssert,
        PoisonInvoke,
    }

    #[expect(
        clippy::too_many_lines,
        reason = "synthetic JIR fixture covering RwLock ErrBox, direct guard, virtual dispatch, and unwind poisoning"
    )]
    fn run_rwlock_scenario(case: RwLockCase) -> ReprOutcome {
        let can_poison = matches!(case, RwLockCase::PoisonAssert | RwLockCase::PoisonInvoke);
        let virtual_conflicts = matches!(case, RwLockCase::VirtualConflict);
        let with_invoke = matches!(case, RwLockCase::PoisonInvoke);
        let with_overlap = matches!(case, RwLockCase::OverlappingWrite);
        let default_allocator = !matches!(case, RwLockCase::CustomAllocConflict);
        let with_alloc_and_casts = matches!(
            case,
            RwLockCase::AbortWithAllocAndCasts
                | RwLockCase::CustomAllocConflict
                | RwLockCase::BadZstRoundtrip
        );
        let bad_zst_roundtrip = matches!(case, RwLockCase::BadZstRoundtrip);
        let with_unsized_coercion = matches!(case, RwLockCase::UnsizedCellCoercion);
        use mires_jir_ssa::repr::{RAssertMessage, SwitchCase, ThrowingOpKind};
        use mires_object::jir::semantic::VtableBody;
        use mires_object::jir::types::{
            EnumTagLayout, SpecializedEnumRepr, TransparentField, VariantDescriptor, WireEnumRepr,
        };

        let mut interns = Interns::new();
        let unit = TypeId(1);
        let i32_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let discr_ty = TypeId(4);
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
        interns
            .types
            .insert(mk_desc(3, TypeKind::Bool, 1, false, DropKind::None));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
            DropKind::None,
        ));

        let cell_ty = TypeId(10);
        let f_state = interns.intern_str("state");
        let f_poisoned = interns.intern_str("poisoned");
        let f_data = interns.intern_str("data");
        let mut cell_fields = vec![FieldDescriptor {
            key: FieldKey::Name(f_state),
            ty: i32_ty,
            offset: 0,
        }];
        if can_poison {
            cell_fields.push(FieldDescriptor {
                key: FieldKey::Name(f_poisoned),
                ty: bool_ty,
                offset: 4,
            });
        }
        cell_fields.push(FieldDescriptor {
            key: FieldKey::Name(f_data),
            ty: i32_ty,
            offset: 8,
        });
        let mut cell_desc = mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                args: vec![i32_ty],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: cell_fields,
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
            DropKind::None,
        );
        cell_desc.adt_meta_mut().unwrap().candidate = RepresentationCandidate::RwLock;
        interns.types.insert(cell_desc);

        let cell_ref = mk_ref(&mut interns, 11, cell_ty, false);
        let i32_mut_ref = mk_ref(&mut interns, 12, i32_ty, true);

        // Write guard: under `panic=abort` (`!can_poison`), single non-ZST field `lock: &RwLock<i32>`
        // peels to `cell_ref` (`is_indirect = false`, `guard_direct = true`)!
        let guard_ty = TypeId(13);
        let mut guard_desc = mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 13,
                },
                args: vec![i32_ty],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            if can_poison { 8 } else { 4 },
            can_poison,
            DropKind::Own,
        );
        guard_desc.adt_meta_mut().unwrap().candidate = RepresentationCandidate::RwLockWriteGuard;
        if !can_poison {
            guard_desc.js.peeled = cell_ref;
            guard_desc.js.transparent = Some(TransparentField {
                field: 0,
                ty: cell_ref,
            });
        }
        interns.types.insert(guard_desc);
        let guard_mut_ref = mk_ref(&mut interns, 14, guard_ty, true);

        // `PoisonError<RwLockWriteGuard<i32>>`
        let poison_ty = TypeId(15);
        let mut poison_desc = mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 15,
                },
                args: vec![guard_ty],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: guard_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            4,
            can_poison,
            DropKind::Structural,
        );
        poison_desc.js.peeled = if can_poison { guard_ty } else { cell_ref };
        poison_desc.js.transparent = Some(TransparentField {
            field: 0,
            ty: guard_ty,
        });
        interns.types.insert(poison_desc);

        // `LockResult<RwLockWriteGuard<i32>>` with `ErrBox` specialized repr.
        let lock_res_ty = TypeId(16);
        let ok_name = interns.intern_str("Ok");
        let err_name = interns.intern_str("Err");
        let f0_name = interns.intern_str("_0");
        let mut res_desc = mk_desc(
            16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 16,
                },
                args: vec![guard_ty, poison_ty],
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: ok_name,
                            logical_discr: 0,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: guard_ty,
                                offset: 0,
                            }],
                        },
                        VariantDescriptor {
                            name: err_name,
                            logical_discr: 1,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: poison_ty,
                                offset: 0,
                            }],
                        },
                    ],
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: Some(0),
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            8,
            false,
            DropKind::Structural,
        );
        res_desc.js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(res_desc);
        interns.types.set_specialized_enum_repr(
            lock_res_ty,
            SpecializedEnumRepr::ErrBox {
                ok_variant: 0,
                ok_field: 0,
                err_variant: 1,
                err_field: 0,
            },
        );

        let trait_def = DefinitionId {
            crate_id: 9,
            local_hash: 777,
        };
        let dyn_ty = TypeId(20);
        interns.types.insert(mk_desc(
            20,
            TypeKind::Dynamic {
                principal: Some(trait_def),
                auto: vec![],
            },
            0,
            true,
            DropKind::None,
        ));
        let ref_dyn_ty = mk_ref(&mut interns, 21, dyn_ty, false);
        let u32_ty = TypeId(22);
        interns.types.insert(mk_desc(
            22,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        let container_ty = TypeId(23);
        let f_lock = interns.intern_str("lock");
        interns.types.insert(mk_desc(
            23,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 23,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_lock),
                        ty: cell_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
            DropKind::None,
        ));
        let ptr_container_ty = TypeId(24);
        interns.types.insert(mk_desc(
            24,
            TypeKind::RawPointer {
                pointee: container_ty,
                mutable: true,
            },
            4,
            false,
            DropKind::None,
        ));
        let ptr_unit_ty = TypeId(25);
        interns.types.insert(mk_desc(
            25,
            TypeKind::RawPointer {
                pointee: unit,
                mutable: false,
            },
            4,
            false,
            DropKind::None,
        ));
        let s_rust_alloc = interns.intern_str("__rust_alloc");

        let d_new = mk_direct_ref(&mut interns, "rw_new", 101);
        let d_write = mk_direct_ref(&mut interns, "rw_write", 102);
        let d_deref_mut = mk_direct_ref(&mut interns, "rw_wguard_deref_mut", 103);
        let d_gdg = mk_direct_ref(&mut interns, "rw_wguard_dg", 104);
        let d_res_dg = mk_direct_ref(&mut interns, "rw_res_dg", 105);
        let d_vmethod = mk_direct_ref(&mut interns, "trait_method", 106);
        let d_may_throw = mk_direct_ref(&mut interns, "may_throw", 107);
        let d_unwrap_fail = mk_direct_ref(&mut interns, "unwrap_failed", 108);

        let entry_sig = mk_sig(vec![ref_dyn_ty], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let b0 = FuncBuilder::ENTRY;
        let b_ok = eb.block();
        let b_err = eb.block();
        let b_after_inv = eb.block();
        let b_unwind = eb.block();
        let dyn_arg = eb.param(ref_dyn_ty, O);
        let c1 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
            i32_ty,
            O,
        );
        let lock = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_new.item,
                    link_name: d_new.link_name,
                },
                args: vec![c1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RwLockNew),
            },
            cell_ty,
            O,
        );
        let lref = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(lock),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let res = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_write.item,
                    link_name: d_write.link_name,
                },
                args: vec![lref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RwLockWrite),
            },
            lock_res_ty,
            O,
        );
        let discr = eb.op(b0, OpKind::Discriminant(res), discr_ty, O);
        eb.terminate(
            b0,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: discr_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: b_ok,
                        args: vec![],
                    },
                }],
                default: BlockTarget {
                    block: b_err,
                    args: vec![],
                },
            },
        );

        // Dead `Err` arm passes `PoisonError<Guard>` by value to `unwrap_failed` and terminates unreachable.
        let err_val = eb.op(
            b_err,
            OpKind::Field {
                base: res,
                variant: Some(1),
                field: 0,
            },
            poison_ty,
            O,
        );
        eb.effect(
            b_err,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_unwrap_fail.item,
                    link_name: d_unwrap_fail.link_name,
                },
                args: vec![err_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        eb.terminate(b_err, RTerm::Unreachable);

        // Live `Ok` arm unwraps guard, derefs it, makes a virtual call while guard is live,
        // optionally invokes or overlaps, then drops guard.
        let g = eb.op(
            b_ok,
            OpKind::Field {
                base: res,
                variant: Some(0),
                field: 0,
            },
            guard_ty,
            O,
        );
        let gref = eb.op(
            b_ok,
            OpKind::BorrowView {
                root: Root::Value(g),
                path: vec![],
                mutable: true,
            },
            guard_mut_ref,
            O,
        );
        let _ = eb.op(
            b_ok,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_deref_mut.item,
                    link_name: d_deref_mut.link_name,
                },
                args: vec![gref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RwLockWriteGuardDerefMut),
            },
            i32_mut_ref,
            O,
        );
        let _ = eb.op(
            b_ok,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: dyn_ty,
                },
                args: vec![dyn_arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            i32_ty,
            O,
        );
        if with_alloc_and_casts {
            // Foreign `__rust_alloc` while write guard is live (safe only when default_allocator=true).
            eb.effect(
                b_ok,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 999,
                        },
                        symbol: s_rust_alloc,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            // `NonNull::dangling::<Container>()` (`u32 -> *mut Container`), null check
            // (`*mut Container -> u32`), and `Weak::is_dangling` (`*mut Container -> *const ()`).
            let align_c = eb.op(
                b_ok,
                OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
                u32_ty,
                O,
            );
            let dang = eb.op(
                b_ok,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: align_c,
                    from: u32_ty,
                    to: ptr_container_ty,
                },
                ptr_container_ty,
                O,
            );
            let _addr = eb.op(
                b_ok,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: dang,
                    from: ptr_container_ty,
                    to: u32_ty,
                },
                u32_ty,
                O,
            );
            let zst_p = eb.op(
                b_ok,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: dang,
                    from: ptr_container_ty,
                    to: ptr_unit_ty,
                },
                ptr_unit_ty,
                O,
            );
            if bad_zst_roundtrip {
                let _bad = eb.op(
                    b_ok,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: zst_p,
                        from: ptr_unit_ty,
                        to: ptr_container_ty,
                    },
                    ptr_container_ty,
                    O,
                );
            }
        }
        if with_unsized_coercion {
            // Structural `CoerceUnsized` on a wrapper holding the cell must disqualify the
            // nested cell so sized `cell_form` cannot mismatch an unsized cell.
            let _coerced = eb.op(
                b_ok,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: lock,
                    from: container_ty,
                    to: dyn_ty,
                },
                dyn_ty,
                O,
            );
        }
        if with_overlap {
            let res2 = eb.op(
                b_ok,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_write.item,
                        link_name: d_write.link_name,
                    },
                    args: vec![lref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RwLockWrite),
                },
                lock_res_ty,
                O,
            );
            eb.effect(
                b_ok,
                OpKind::Drop {
                    root: Root::Value(res2),
                    path: vec![],
                    glue: DropGlue::Direct(d_res_dg),
                },
                O,
            );
        }
        if with_invoke {
            eb.invoke_effect(
                b_ok,
                ThrowingOpKind::Call {
                    callee: RCallee::Direct {
                        item: d_may_throw.item,
                        link_name: d_may_throw.link_name,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
                BlockTarget {
                    block: b_after_inv,
                    args: vec![],
                },
                BlockTarget {
                    block: b_unwind,
                    args: vec![],
                },
            );
            eb.effect(
                b_unwind,
                OpKind::Drop {
                    root: Root::Value(g),
                    path: vec![],
                    glue: DropGlue::Direct(d_gdg),
                },
                O,
            );
            eb.terminate(b_unwind, RTerm::Throw(None));
            eb.effect(
                b_after_inv,
                OpKind::Drop {
                    root: Root::Value(g),
                    path: vec![],
                    glue: DropGlue::Direct(d_gdg),
                },
                O,
            );
            eb.terminate(b_after_inv, RTerm::Return(None));
        } else {
            // Assert false condition is irrelevant to abort-mode, only poisons when `can_poison`.
            let ctrue = eb.op(
                b_ok,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
                bool_ty,
                O,
            );
            eb.effect(
                b_ok,
                OpKind::Assert {
                    cond: ctrue,
                    expected: true,
                    msg: RAssertMessage::DivisionByZero(c1),
                    track_caller: CallerLocation::None,
                },
                O,
            );
            eb.effect(
                b_ok,
                OpKind::Drop {
                    root: Root::Value(g),
                    path: vec![],
                    glue: DropGlue::Direct(d_gdg),
                },
                O,
            );
            eb.terminate(b_ok, RTerm::Return(None));
        }

        // Virtual method body: pure by default, or re-enters `rw_write` when `virtual_conflicts`.
        let vm_sig = mk_sig(vec![cell_ref], i32_ty, false);
        let mut vmb = FuncBuilder::new(d_vmethod.item, vm_sig.clone());
        let vb0 = FuncBuilder::ENTRY;
        let vm_arg = vmb.param(cell_ref, O);
        if virtual_conflicts {
            let r2 = vmb.op(
                vb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_write.item,
                        link_name: d_write.link_name,
                    },
                    args: vec![vm_arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RwLockWrite),
                },
                lock_res_ty,
                O,
            );
            vmb.effect(
                vb0,
                OpKind::Drop {
                    root: Root::Value(r2),
                    path: vec![],
                    glue: DropGlue::Direct(d_res_dg),
                },
                O,
            );
        }
        let c0 = vmb.op(
            vb0,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            i32_ty,
            O,
        );
        vmb.terminate(vb0, RTerm::Return(Some(c0)));

        let mt_sig = mk_sig(vec![], unit, false);
        let mut mtb = FuncBuilder::new(d_may_throw.item, mt_sig.clone());
        mtb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let uf_sig = mk_sig(vec![poison_ty], unit, false);
        let mut ufb = FuncBuilder::new(d_unwrap_fail.item, uf_sig.clone());
        let _uf_arg = ufb.param(poison_ty, O);
        ufb.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

        let vtable_item = LinkItem {
            name: JsName::new("vt_dyn".to_owned()),
            kind: ItemKind::Vtable,
            js: String::new(),
            refs: BTreeSet::from([JsName::new("trait_method".to_owned())]),
            zombies: Vec::new(),
            linkage: ItemLinkage::internal(),
            debug_path: "vt_dyn".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("vt_dyn"),
                    Some(mk_item_id(109)),
                ),
                Body::Vtable(VtableBody {
                    item: mk_item_id(109),
                    concrete: i32_ty,
                    trait_ref: Some(trait_def),
                    drop_in_place: None,
                    size: 4,
                    align: std::num::NonZeroU64::new(4).unwrap(),
                    methods: vec![VtableMethod::Method(d_vmethod)],
                }),
                crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                std::sync::Arc::new(interns.clone()),
            ),
        };

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec![
                    "rw_new",
                    "rw_write",
                    "rw_wguard_deref_mut",
                    "rw_wguard_dg",
                    "rw_res_dg",
                    "vt_dyn",
                    "may_throw",
                    "unwrap_failed",
                ],
                true,
            ),
            mk_item(
                "rw_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RwLockNew),
                mk_sig(vec![i32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rw_write",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RwLockWrite),
                mk_sig(vec![cell_ref], lock_res_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rw_wguard_deref_mut",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RwLockWriteGuardDerefMut),
                mk_sig(vec![guard_mut_ref], i32_mut_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "rw_wguard_dg",
                104,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_mut_ref], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "rw_res_dg",
                105,
                &interns,
                BodySemantic::DropGlue {
                    ty: lock_res_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![lock_res_ty], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "trait_method",
                106,
                &interns,
                BodySemantic::Ordinary,
                vm_sig,
                if virtual_conflicts {
                    vec!["rw_write", "rw_res_dg"]
                } else {
                    vec![]
                },
                false,
            ),
            mk_item(
                "may_throw",
                107,
                &interns,
                BodySemantic::Ordinary,
                mt_sig,
                vec![],
                false,
            ),
            mk_item(
                "unwrap_failed",
                108,
                &interns,
                BodySemantic::Ordinary,
                uf_sig,
                vec![],
                false,
            ),
            vtable_item,
        ];

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(JsName::new("trait_method".to_owned()), Ok(vmb.finish()));
        funcs.insert(JsName::new("may_throw".to_owned()), Ok(mtb.finish()));
        funcs.insert(JsName::new("unwrap_failed".to_owned()), Ok(ufb.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, default_allocator, &mut outcome);
        outcome
    }

    #[test]
    fn rwlock_cell_form_handles_errbox_direct_guard_virtual_dispatch_and_poisoning() {
        // 1. panic=abort (`can_poison = false`), pure virtual call, dead `Err` arm -> COMMITS!
        let ok = run_rwlock_scenario(RwLockCase::AbortClean);
        assert!(
            ok.committed_rc_cell_types.contains(&TypeId(10)),
            "non-overlapping panic=abort RwLock with pure virtual call must commit to cell_form"
        );
        assert_eq!(
            ok.rc_cell_ops
                .get("rw_write")
                .and_then(|op| op.lock_ok_repr),
            Some(LockOkRepr::Bare),
            "ErrBox LockResult must lower with LockOkRepr::Bare"
        );
        assert_eq!(
            ok.rc_cell_ops
                .get("rw_wguard_deref_mut")
                .map(|op| op.guard_direct),
            Some(true),
            "peeled panic=abort RwLockWriteGuard must record guard_direct = true"
        );
        assert!(
            ok.noop_drop_glues.contains("rw_wguard_dg") && ok.noop_drop_glues.contains("rw_res_dg"),
            "both guard and LockResult drop glues must be marked no-op"
        );

        // 1b. Default-allocator `__rust_alloc` while write guard is live + dangling/null/ZST casts
        //     + dead-arm by-value `PoisonError` to `unwrap_failed` -> COMMITS!
        let alloc_ok = run_rwlock_scenario(RwLockCase::AbortWithAllocAndCasts);
        assert!(
            alloc_ok.committed_rc_cell_types.contains(&TypeId(10)),
            "default_allocator __rust_alloc and harmless container pointer casts must commit"
        );

        // 1c. Custom global allocator (`default_allocator = false`) calling `__rust_alloc` while
        //     write guard is live -> FAILS CLOSED!
        let custom_alloc = run_rwlock_scenario(RwLockCase::CustomAllocConflict);
        assert!(
            !custom_alloc.committed_rc_cell_types.contains(&TypeId(10)),
            "custom global allocator call while guard is live must fail closed"
        );

        // 1d. Casting `*const ()` back to `*mut Container` -> FAILS CLOSED!
        let bad_zst = run_rwlock_scenario(RwLockCase::BadZstRoundtrip);
        assert!(
            !bad_zst.committed_rc_cell_types.contains(&TypeId(10)),
            "casting *const () back to concrete pointer must fail closed"
        );

        // 1e. Structural `CoerceUnsized` on a container holding the cell -> FAILS CLOSED!
        let unsized_res = run_rwlock_scenario(RwLockCase::UnsizedCellCoercion);
        assert!(
            !unsized_res.committed_rc_cell_types.contains(&TypeId(10)),
            "structural PointerCoercion mentioning a cell must fail closed"
        );

        // 2. Virtual call whose live vtable re-enters `rw_write` -> FAILS CLOSED!
        let vconf = run_rwlock_scenario(RwLockCase::VirtualConflict);
        assert!(
            !vconf.committed_rc_cell_types.contains(&TypeId(10)),
            "virtual dispatch reaching rw_write while guard is live must fail closed"
        );

        // 3. Overlapping write lock -> FAILS CLOSED!
        let ovl = run_rwlock_scenario(RwLockCase::OverlappingWrite);
        assert!(
            !ovl.committed_rc_cell_types.contains(&TypeId(10)),
            "overlapping RwLock::write must fail closed"
        );

        // 4. panic=unwind (`can_poison = true`) with Assert while write guard is live -> FAILS CLOSED!
        let poison_assert = run_rwlock_scenario(RwLockCase::PoisonAssert);
        assert!(
            !poison_assert.committed_rc_cell_types.contains(&TypeId(10)),
            "poison-tracking RwLock with Assert while write guard is live must fail closed"
        );

        // 5. panic=unwind (`can_poison = true`) with Invoke while write guard is live -> FAILS CLOSED!
        let poison_invoke = run_rwlock_scenario(RwLockCase::PoisonInvoke);
        assert!(
            !poison_invoke.committed_rc_cell_types.contains(&TypeId(10)),
            "poison-tracking RwLock with Invoke while write guard is live must fail closed"
        );
    }

    fn mk_unsized_desc(id: u128, kind: TypeKind, drop: DropKind) -> TypeDescriptor {
        let tid = TypeId(id);
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::unknown(false).with_drop(drop),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: false,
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

    fn mk_vec_ty(interns: &mut Interns, id: u128, elem: TypeId) -> TypeId {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id as u64,
                },
                args: vec![elem],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
            DropKind::Own,
        );
        d.adt_meta_mut().unwrap().candidate = RepresentationCandidate::Vec;
        d.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        interns.types.insert(d);
        TypeId(id)
    }

    fn mk_box_ty(interns: &mut Interns, id: u128, payload: TypeId) -> TypeId {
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
            8,
            false,
            DropKind::Own,
        );
        d.adt_meta_mut().unwrap().candidate = RepresentationCandidate::Box;
        d.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        interns.types.insert(d);
        TypeId(id)
    }

    fn mk_string_ty(interns: &mut Interns, id: u128) -> TypeId {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id as u64,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
            DropKind::Own,
        );
        d.adt_meta_mut().unwrap().candidate = RepresentationCandidate::String;
        d.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        interns.types.insert(d);
        TypeId(id)
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers unsized Rc<[u16]> and Rc<str> ops, fat_str/native_vec gating, and indirect slice rejection"
    )]
    fn rcfree_unsized_slice_and_str_ops_and_indirect_slice_rejection() {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let u16_ty = TypeId(3);
        let slice_u16 = TypeId(4);
        let slice_u16_ref = TypeId(5);
        let str_ty = TypeId(6);
        let str_ref = TypeId(7);
        let indirect_ty = TypeId(8);
        let slice_ind = TypeId(9);
        let slice_ind_ref = TypeId(10);

        interns.types.insert(mk_desc(
            1,
            TypeKind::Tuple(vec![]),
            0,
            false,
            DropKind::None,
        ));
        interns
            .types
            .insert(mk_desc(2, TypeKind::Bool, 1, false, DropKind::None));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            2,
            false,
            DropKind::None,
        ));
        interns
            .types
            .insert(mk_unsized_desc(4, TypeKind::Slice(u16_ty), DropKind::None));
        let mut s_ref = mk_desc(
            5,
            TypeKind::Reference {
                pointee: slice_u16,
                mutable: false,
            },
            8,
            false,
            DropKind::None,
        );
        s_ref.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(s_ref);

        interns
            .types
            .insert(mk_unsized_desc(6, TypeKind::Str, DropKind::None));
        interns.types.insert(mk_desc(
            7,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
            false,
            DropKind::None,
        ));

        interns.types.insert(mk_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 8,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            8,
            true,
            DropKind::None,
        ));
        interns.types.insert(mk_unsized_desc(
            9,
            TypeKind::Slice(indirect_ty),
            DropKind::None,
        ));
        let mut ind_ref = mk_desc(
            10,
            TypeKind::Reference {
                pointee: slice_ind,
                mutable: false,
            },
            8,
            false,
            DropKind::None,
        );
        ind_ref.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(ind_ref);

        let vec_u16 = mk_vec_ty(&mut interns, 11, u16_ty);
        let string_ty = mk_string_ty(&mut interns, 12);
        let box_str = mk_box_ty(&mut interns, 13, str_ty);

        let rc_u16 = mk_rc_ty(&mut interns, 20, slice_u16);
        let rc_u16_ref = mk_ref(&mut interns, 21, rc_u16, false);
        let rc_u16_mut = mk_ref(&mut interns, 22, rc_u16, true);

        let rc_str = mk_rc_ty(&mut interns, 30, str_ty);
        let rc_str_ref = mk_ref(&mut interns, 31, rc_str, false);
        let rc_str_mut = mk_ref(&mut interns, 32, rc_str, true);

        let rc_ind = mk_rc_ty(&mut interns, 40, slice_ind);
        let rc_ind_ref = mk_ref(&mut interns, 41, rc_ind, false);
        let rc_ind_mut = mk_ref(&mut interns, 42, rc_ind, true);

        // Build `entry` calling all ops on `Rc<[u16]>`, `Rc<str>`, and `Rc<[Indirect]>`.
        let r_from_vec = mk_direct_ref(&mut interns, "rc_u16_from_vec", 101);
        let r_from_slice = mk_direct_ref(&mut interns, "rc_u16_from_slice", 102);
        let r_u16_clone = mk_direct_ref(&mut interns, "rc_u16_clone", 103);
        let r_u16_deref = mk_direct_ref(&mut interns, "rc_u16_deref", 104);
        let r_u16_same = mk_direct_ref(&mut interns, "rc_u16_same_alloc", 105);
        let r_u16_drop = mk_direct_ref(&mut interns, "rc_u16_drop", 106);
        let r_u16_dg = mk_direct_ref(&mut interns, "rc_u16_dg", 107);

        let r_from_str = mk_direct_ref(&mut interns, "rc_str_from_str", 201);
        let r_from_string = mk_direct_ref(&mut interns, "rc_str_from_string", 202);
        let r_from_box = mk_direct_ref(&mut interns, "rc_str_from_box", 203);
        let r_str_same = mk_direct_ref(&mut interns, "rc_str_same_alloc", 204);
        let r_str_dg = mk_direct_ref(&mut interns, "rc_str_dg", 205);

        let r_ind_clone = mk_direct_ref(&mut interns, "rc_ind_clone", 301);
        let r_ind_copy = mk_direct_ref(&mut interns, "rc_ind_from_slice", 302);
        let r_ind_dg = mk_direct_ref(&mut interns, "rc_ind_dg", 303);

        let entry_sig = mk_sig(
            vec![
                vec_u16,
                slice_u16_ref,
                str_ref,
                string_ty,
                box_str,
                slice_ind_ref,
            ],
            bool_ty,
            false,
        );
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let p_vec = eb.param(vec_u16, O);
        let p_sl = eb.param(slice_u16_ref, O);
        let p_str = eb.param(str_ref, O);
        let p_string = eb.param(string_ty, O);
        let p_box = eb.param(box_str, O);
        let p_ind_sl = eb.param(slice_ind_ref, O);

        let a = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_from_vec.item,
                    link_name: r_from_vec.link_name,
                },
                args: vec![p_vec],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcFromVec),
            },
            rc_u16,
            O,
        );
        let b = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_from_slice.item,
                    link_name: r_from_slice.link_name,
                },
                args: vec![p_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcFromSliceCopy),
            },
            rc_u16,
            O,
        );
        let ra = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(a),
                path: vec![],
                mutable: false,
            },
            rc_u16_ref,
            O,
        );
        let rb = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(b),
                path: vec![],
                mutable: false,
            },
            rc_u16_ref,
            O,
        );
        let _c = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_u16_clone.item,
                    link_name: r_u16_clone.link_name,
                },
                args: vec![ra],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcClone),
            },
            rc_u16,
            O,
        );
        let _d = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_u16_deref.item,
                    link_name: r_u16_deref.link_name,
                },
                args: vec![ra],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            slice_u16_ref,
            O,
        );
        let same_u16 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_u16_same.item,
                    link_name: r_u16_same.link_name,
                },
                args: vec![ra, rb],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcSameAlloc),
            },
            bool_ty,
            O,
        );
        let ma = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(a),
                path: vec![],
                mutable: true,
            },
            rc_u16_mut,
            O,
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_u16_drop.item,
                    link_name: r_u16_drop.link_name,
                },
                args: vec![ma],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDrop),
            },
            O,
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Value(b),
                path: vec![],
                glue: DropGlue::Direct(r_u16_dg),
            },
            O,
        );

        let s1 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_from_str.item,
                    link_name: r_from_str.link_name,
                },
                args: vec![p_str],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcFromStr),
            },
            rc_str,
            O,
        );
        let s2 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_from_string.item,
                    link_name: r_from_string.link_name,
                },
                args: vec![p_string],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcFromString),
            },
            rc_str,
            O,
        );
        let _s3 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_from_box.item,
                    link_name: r_from_box.link_name,
                },
                args: vec![p_box],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcFromBox),
            },
            rc_str,
            O,
        );
        let rs1 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(s1),
                path: vec![],
                mutable: false,
            },
            rc_str_ref,
            O,
        );
        let rs2 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(s2),
                path: vec![],
                mutable: false,
            },
            rc_str_ref,
            O,
        );
        let _same_str = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_str_same.item,
                    link_name: r_str_same.link_name,
                },
                args: vec![rs1, rs2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcSameAlloc),
            },
            bool_ty,
            O,
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Value(s1),
                path: vec![],
                glue: DropGlue::Direct(r_str_dg),
            },
            O,
        );

        let ind_v = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_ind_copy.item,
                    link_name: r_ind_copy.link_name,
                },
                args: vec![p_ind_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcFromSliceCopy),
            },
            rc_ind,
            O,
        );
        let ind_r = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(ind_v),
                path: vec![],
                mutable: false,
            },
            rc_ind_ref,
            O,
        );
        let _ind_c = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_ind_clone.item,
                    link_name: r_ind_clone.link_name,
                },
                args: vec![ind_r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcClone),
            },
            rc_ind,
            O,
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Value(ind_v),
                path: vec![],
                glue: DropGlue::Direct(r_ind_dg),
            },
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(same_u16)));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec![
                    "rc_u16_from_vec",
                    "rc_u16_from_slice",
                    "rc_u16_clone",
                    "rc_u16_deref",
                    "rc_u16_same_alloc",
                    "rc_u16_drop",
                    "rc_u16_dg",
                    "rc_str_from_str",
                    "rc_str_from_string",
                    "rc_str_from_box",
                    "rc_str_same_alloc",
                    "rc_str_dg",
                    "rc_ind_clone",
                    "rc_ind_from_slice",
                    "rc_ind_dg",
                ],
                true,
            ),
            mk_item(
                "rc_u16_from_vec",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcFromVec),
                mk_sig(vec![vec_u16], rc_u16, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_u16_from_slice",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RcFromSliceCopy),
                mk_sig(vec![slice_u16_ref], rc_u16, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_u16_clone",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RcClone),
                mk_sig(vec![rc_u16_ref], rc_u16, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_u16_deref",
                104,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![rc_u16_ref], slice_u16_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_u16_same_alloc",
                105,
                &interns,
                BodySemantic::Standard(StandardOperation::RcSameAlloc),
                mk_sig(vec![rc_u16_ref, rc_u16_ref], bool_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_u16_drop",
                106,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDrop),
                mk_sig(vec![rc_u16_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_u16_dg",
                107,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_u16,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![rc_u16_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_str_from_str",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::RcFromStr),
                mk_sig(vec![str_ref], rc_str, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_str_from_string",
                202,
                &interns,
                BodySemantic::Standard(StandardOperation::RcFromString),
                mk_sig(vec![string_ty], rc_str, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_str_from_box",
                203,
                &interns,
                BodySemantic::Standard(StandardOperation::RcFromBox),
                mk_sig(vec![box_str], rc_str, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_str_same_alloc",
                204,
                &interns,
                BodySemantic::Standard(StandardOperation::RcSameAlloc),
                mk_sig(vec![rc_str_ref, rc_str_ref], bool_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_str_dg",
                205,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_str,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![rc_str_mut], unit, false),
                vec![],
                false,
            ),
            // Notice `rc_ind_clone` appears BEFORE `rc_ind_from_slice` in discovery order:
            // `RcFromSliceCopy` must still decline `rc_ind` cleanly without overwriting.
            mk_item(
                "rc_ind_clone",
                301,
                &interns,
                BodySemantic::Standard(StandardOperation::RcClone),
                mk_sig(vec![rc_ind_ref], rc_ind, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_ind_from_slice",
                302,
                &interns,
                BodySemantic::Standard(StandardOperation::RcFromSliceCopy),
                mk_sig(vec![slice_ind_ref], rc_ind, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_ind_dg",
                303,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_ind,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![rc_ind_mut], unit, false),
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

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();

        // 1. With native_vec + native_string + !fat_str: Rc<[u16]> and Rc<str> commit; Rc<[Indirect]> declines!
        let heap_ok = HeapPlan {
            native_vec_enabled: true,
            native_string_enabled: true,
            fat_str: false,
            ..HeapPlan::default()
        };
        let cx_ok = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap_ok,
        };
        let mut out_ok = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx_ok, true, &mut out_ok);
        assert!(
            out_ok.committed_rcfree_types.contains(&rc_u16),
            "Rc<[u16]> with FromVec/FromSliceCopy/SameAlloc must commit to rcfree"
        );
        assert!(
            out_ok.committed_rcfree_types.contains(&rc_str),
            "Rc<str> with FromStr/FromString/FromBox/SameAlloc must commit to rcfree"
        );
        assert!(
            !out_ok.committed_rcfree_types.contains(&rc_ind),
            "Rc<[Indirect]> with RcFromSliceCopy must decline rcfree"
        );
        assert!(out_ok.noop_drop_glues.contains("rc_u16_drop"));
        assert!(out_ok.noop_drop_glues.contains("rc_u16_dg"));
        assert!(out_ok.noop_drop_glues.contains("rc_str_dg"));
        assert_eq!(
            out_ok
                .rc_cell_ops
                .get("rc_u16_from_slice")
                .and_then(|op| op.rc_payload),
            Some(RcPayloadKind::Slice {
                elem_ty: u16_ty,
                elem_zst: false,
                elem_align: 2,
                elem_indirect: false,
                elem_ta: Some(TypedArrayKind::U16),
                elem_utf16_str: false,
            })
        );
        let copy_js: String = out_ok.bodies["rc_u16_from_slice"]
            .statements
            .iter()
            .map(jsast::stmt_to_string)
            .collect();
        assert!(
            copy_js.contains("Uint16Array") && copy_js.contains("=== 0"),
            "RcFromSliceCopy for u16 must check empty slice and copy into Uint16Array: {copy_js}"
        );
        let box_str_js: String = out_ok.bodies["rc_str_from_box"]
            .statements
            .iter()
            .map(jsast::stmt_to_string)
            .collect();
        assert!(
            box_str_js.contains("bstr_of"),
            "RcFromBox(Box<str>) must use __rt.bstr_of: {box_str_js}"
        );

        // 2. Under fat_str = true: Rc<str> declines cleanly while Rc<[u16]> still commits.
        let heap_fat = HeapPlan {
            native_vec_enabled: true,
            native_string_enabled: true,
            fat_str: true,
            ..HeapPlan::default()
        };
        let cx_fat = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap_fat,
        };
        let mut out_fat = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx_fat, true, &mut out_fat);
        assert!(out_fat.committed_rcfree_types.contains(&rc_u16));
        assert!(!out_fat.committed_rcfree_types.contains(&rc_str));

        // 3. Under native_vec_enabled = false: Rc<[u16]> (using RcFromVec) declines cleanly.
        let heap_no_vec = HeapPlan {
            native_vec_enabled: false,
            native_string_enabled: true,
            fat_str: false,
            ..HeapPlan::default()
        };
        let cx_no_vec = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap_no_vec,
        };
        let mut out_no_vec = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx_no_vec, true, &mut out_no_vec);
        assert!(!out_no_vec.committed_rcfree_types.contains(&rc_u16));
        assert!(out_no_vec.committed_rcfree_types.contains(&rc_str));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers HashMap/HashSet/BTreeMap/BTreeSet drop-free positive, fail-closed, and end-to-end rcfree commit cases"
    )]
    fn payload_is_drop_free_and_rcfree_map_collections() {
        let mut interns = Interns::default();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let str_ty = TypeId(3);
        let rs_ty = TypeId(4);
        let custom_drop = TypeId(5);
        let drop_hasher = TypeId(6);
        let hm_ok = TypeId(7); // StdHashMap<u32, String, RandomState> (has_own_drop=true)
        let hm_mires_std = TypeId(8); // StdHashMap<u32, String, RandomState> (has_own_drop=false, Vec-backed)
        let hm_custom_val = TypeId(9); // StdHashMap<u32, CustomDrop, RandomState>
        let hm_custom_hash = TypeId(10); // StdHashMap<u32, u32, DropHasher>
        let hs_ok = TypeId(11); // StdHashSet<String, RandomState>
        let hs_custom = TypeId(12); // StdHashSet<CustomDrop, RandomState>
        let bt_ok = TypeId(13); // BTreeMap<u32, String, Global>
        let bt_custom_val = TypeId(14); // BTreeMap<u32, CustomDrop, Global>
        let bt_custom_alloc = TypeId(15); // BTreeMap<u32, u32, CustomAlloc>
        let bts_ok = TypeId(16); // BTreeSet<String, Global> wrapping BTreeMap<String, (), Global>
        let bt_set_inner = TypeId(17); // BTreeMap<String, (), Global>
        let bts_custom = TypeId(18); // BTreeSet<CustomDrop, Global> (own drop)
        let host_hm_ok = TypeId(19); // HostHashMap<u32, String>
        let host_hs_ok = TypeId(20); // HostHashSet<String>
        let drop_wrap_hm = TypeId(21); // #[repr(transparent)] struct DropWrap(HashMap<u32, String>) with Drop
        let vec_u8 = TypeId(22);
        let rc_hm_ok = TypeId(23);
        let rc_hm_ok_mut = TypeId(24);
        let rc_hm_ok_ref = TypeId(25);
        let rc_hm_bad = TypeId(26);
        let rc_hm_bad_mut = TypeId(27);
        let rc_hm_bad_ref = TypeId(28);
        let hm_ok_ref = TypeId(29);
        let hm_bad_ref = TypeId(30);

        let n_str = interns.intern_str("String");
        let n_rs = interns.intern_str("RandomState");
        let n_cd = interns.intern_str("CustomDrop");
        let n_dh = interns.intern_str("DropHasher");
        let n_hm = interns.intern_str("HashMap");
        let n_hs = interns.intern_str("HashSet");
        let n_bt = interns.intern_str("BTreeMap");
        let n_bts = interns.intern_str("BTreeSet");
        let n_wrap = interns.intern_str("DropWrap");
        let n_vec = interns.intern_str("Vec");
        let n_rc = interns.intern_str("Rc");
        let f_map = interns.intern_str("map");
        let f_ctrl = interns.intern_str("ctrl");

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
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        let mut d_str = mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: n_str,
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
            DropKind::Own,
        );
        d_str.adt_meta_mut().unwrap().candidate = RepresentationCandidate::String;
        d_str.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        interns.types.insert(d_str);
        interns.types.insert(mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 4,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: n_rs,
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            16,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 5,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: n_cd,
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            4,
            true,
            DropKind::Own,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 6,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: n_dh,
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            4,
            true,
            DropKind::Own,
        ));
        let mut d_vec = mk_desc(
            22,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 22,
                },
                args: vec![u32_ty],
                kind: AdtKind::Struct {
                    name: n_vec,
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
            DropKind::Own,
        );
        d_vec.adt_meta_mut().unwrap().candidate = RepresentationCandidate::Vec;
        d_vec.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        interns.types.insert(d_vec);

        let insert_map = |interns: &mut Interns,
                          id: u128,
                          name: mires_object::jir::StrId,
                          args: Vec<TypeId>,
                          fields: Vec<FieldDescriptor>,
                          drop: DropKind,
                          bk: BoundaryKind,
                          cand: RepresentationCandidate,
                          alloc: AllocatorIdentity| {
            let mut d = mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 3,
                        local_hash: id as u64,
                    },
                    args,
                    kind: AdtKind::Struct { name, fields },
                    meta: AdtMeta::default(),
                },
                24,
                true,
                drop,
            );
            let m = d.adt_meta_mut().unwrap();
            m.boundary_kind = bk;
            m.candidate = cand;
            m.allocator = alloc;
            interns.types.insert(d);
        };

        insert_map(
            &mut interns,
            7,
            n_hm,
            vec![u32_ty, str_ty, rs_ty],
            vec![],
            DropKind::Own,
            BoundaryKind::StdHashMap,
            RepresentationCandidate::None,
            AllocatorIdentity::NotApplicable,
        );
        insert_map(
            &mut interns,
            8,
            n_hm,
            vec![u32_ty, str_ty, rs_ty],
            vec![FieldDescriptor {
                key: FieldKey::Name(f_ctrl),
                ty: vec_u8,
                offset: 0,
            }],
            DropKind::Structural,
            BoundaryKind::StdHashMap,
            RepresentationCandidate::None,
            AllocatorIdentity::NotApplicable,
        );
        insert_map(
            &mut interns,
            9,
            n_hm,
            vec![u32_ty, custom_drop, rs_ty],
            vec![],
            DropKind::Own,
            BoundaryKind::StdHashMap,
            RepresentationCandidate::None,
            AllocatorIdentity::NotApplicable,
        );
        insert_map(
            &mut interns,
            10,
            n_hm,
            vec![u32_ty, u32_ty, drop_hasher],
            vec![],
            DropKind::Own,
            BoundaryKind::StdHashMap,
            RepresentationCandidate::None,
            AllocatorIdentity::NotApplicable,
        );
        insert_map(
            &mut interns,
            11,
            n_hs,
            vec![str_ty, rs_ty],
            vec![],
            DropKind::Own,
            BoundaryKind::StdHashSet,
            RepresentationCandidate::None,
            AllocatorIdentity::NotApplicable,
        );
        insert_map(
            &mut interns,
            12,
            n_hs,
            vec![custom_drop, rs_ty],
            vec![],
            DropKind::Own,
            BoundaryKind::StdHashSet,
            RepresentationCandidate::None,
            AllocatorIdentity::NotApplicable,
        );
        insert_map(
            &mut interns,
            13,
            n_bt,
            vec![u32_ty, str_ty],
            vec![],
            DropKind::Own,
            BoundaryKind::BTreeMap,
            RepresentationCandidate::BTreeMap,
            AllocatorIdentity::Global,
        );
        insert_map(
            &mut interns,
            14,
            n_bt,
            vec![u32_ty, custom_drop],
            vec![],
            DropKind::Own,
            BoundaryKind::BTreeMap,
            RepresentationCandidate::BTreeMap,
            AllocatorIdentity::Global,
        );
        insert_map(
            &mut interns,
            15,
            n_bt,
            vec![u32_ty, u32_ty],
            vec![],
            DropKind::Own,
            BoundaryKind::BTreeMap,
            RepresentationCandidate::BTreeMap,
            AllocatorIdentity::Custom,
        );
        insert_map(
            &mut interns,
            17,
            n_bt,
            vec![str_ty, unit],
            vec![],
            DropKind::Own,
            BoundaryKind::BTreeMap,
            RepresentationCandidate::BTreeMap,
            AllocatorIdentity::Global,
        );
        insert_map(
            &mut interns,
            16,
            n_bts,
            vec![str_ty],
            vec![FieldDescriptor {
                key: FieldKey::Name(f_map),
                ty: bt_set_inner,
                offset: 0,
            }],
            DropKind::Structural,
            BoundaryKind::BTreeSet,
            RepresentationCandidate::None,
            AllocatorIdentity::NotApplicable,
        );
        insert_map(
            &mut interns,
            18,
            n_bts,
            vec![custom_drop],
            vec![],
            DropKind::Own,
            BoundaryKind::BTreeSet,
            RepresentationCandidate::None,
            AllocatorIdentity::Global,
        );
        insert_map(
            &mut interns,
            19,
            n_hm,
            vec![u32_ty, str_ty],
            vec![],
            DropKind::Own,
            BoundaryKind::HostHashMap,
            RepresentationCandidate::None,
            AllocatorIdentity::NotApplicable,
        );
        insert_map(
            &mut interns,
            20,
            n_hs,
            vec![str_ty],
            vec![],
            DropKind::Own,
            BoundaryKind::HostHashSet,
            RepresentationCandidate::None,
            AllocatorIdentity::NotApplicable,
        );
        // Transparent user wrapper with its own `impl Drop` around `HashMap<u32, String>`.
        let mut d_wrap = mk_desc(
            21,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 21,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: n_wrap,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: hm_ok,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            24,
            true,
            DropKind::Own,
        );
        d_wrap.js.peeled = hm_ok;
        d_wrap.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: 0,
            ty: hm_ok,
        });
        interns.types.insert(d_wrap);

        let empty_rc = BTreeSet::new();
        let empty_native = BTreeSet::new();
        let heap_clean = HeapPlan {
            non_rc_raw_alloc_reachable: false,
            ..HeapPlan::default()
        };

        // Direct drop-free unit checks under default allocator + clean heap.
        for (ty, label) in [
            (hm_ok, "StdHashMap<u32, String> (own drop)"),
            (
                hm_mires_std,
                "StdHashMap<u32, String> (mires-std Vec-backed)",
            ),
            (hs_ok, "StdHashSet<String>"),
            (bt_ok, "BTreeMap<u32, String, Global>"),
            (bts_ok, "BTreeSet<String, Global>"),
            (host_hm_ok, "HostHashMap<u32, String>"),
            (host_hs_ok, "HostHashSet<String>"),
        ] {
            assert!(
                payload_is_drop_free(
                    &interns.types,
                    ty,
                    &empty_rc,
                    &empty_native,
                    true,
                    &heap_clean
                ),
                "{label} must be drop-free"
            );
        }
        for (ty, label) in [
            (hm_custom_val, "StdHashMap<u32, CustomDrop>"),
            (hm_custom_hash, "StdHashMap<u32, u32, DropHasher>"),
            (hs_custom, "StdHashSet<CustomDrop>"),
            (bt_custom_val, "BTreeMap<u32, CustomDrop, Global>"),
            (bt_custom_alloc, "BTreeMap<u32, u32, CustomAlloc>"),
            (bts_custom, "BTreeSet<CustomDrop, Global>"),
            (drop_wrap_hm, "transparent DropWrap(HashMap)"),
        ] {
            assert!(
                !payload_is_drop_free(
                    &interns.types,
                    ty,
                    &empty_rc,
                    &empty_native,
                    true,
                    &heap_clean
                ),
                "{label} must fail closed (not drop-free)"
            );
        }

        // Under `non_rc_raw_alloc_reachable == true`, uncommitted maps fail closed while committed
        // native maps + native String pass.
        let heap_raw = HeapPlan {
            non_rc_raw_alloc_reachable: true,
            native_string_enabled: true,
            ..HeapPlan::default()
        };
        assert!(!payload_is_drop_free(
            &interns.types,
            hm_ok,
            &empty_rc,
            &empty_native,
            true,
            &heap_raw
        ));
        assert!(!payload_is_drop_free(
            &interns.types,
            hm_mires_std,
            &empty_rc,
            &empty_native,
            true,
            &heap_raw
        ));
        let committed = BTreeSet::from([hm_ok, hm_mires_std, bt_ok]);
        assert!(payload_is_drop_free(
            &interns.types,
            hm_ok,
            &empty_rc,
            &committed,
            true,
            &heap_raw
        ));
        assert!(payload_is_drop_free(
            &interns.types,
            hm_mires_std,
            &empty_rc,
            &committed,
            true,
            &heap_raw
        ));
        assert!(payload_is_drop_free(
            &interns.types,
            bt_ok,
            &empty_rc,
            &committed,
            true,
            &heap_raw
        ));

        // End-to-end `plan_and_commit`: `Rc<HashMap<u32, String>>` commits to `rcfree` while
        // `Rc<HashMap<u32, CustomDrop>>` declines fail-closed.
        let insert_rc = |interns: &mut Interns, id: u128, payload: TypeId| {
            let mut d = mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: id as u64,
                    },
                    args: vec![payload],
                    kind: AdtKind::Struct {
                        name: n_rc,
                        fields: vec![],
                    },
                    meta: AdtMeta::default(),
                },
                4,
                true,
                DropKind::Own,
            );
            let m = d.adt_meta_mut().unwrap();
            m.candidate = RepresentationCandidate::Rc;
            m.allocator = AllocatorIdentity::Global;
            interns.types.insert(d);
        };
        insert_rc(&mut interns, 23, hm_ok);
        let _ = mk_ref(&mut interns, 24, rc_hm_ok, true);
        let _ = mk_ref(&mut interns, 25, rc_hm_ok, false);
        insert_rc(&mut interns, 26, hm_custom_val);
        let _ = mk_ref(&mut interns, 27, rc_hm_bad, true);
        let _ = mk_ref(&mut interns, 28, rc_hm_bad, false);
        let _ = mk_ref(&mut interns, 29, hm_ok, false);
        let _ = mk_ref(&mut interns, 30, hm_custom_val, false);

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
                vec![
                    "rc_ok_new",
                    "rc_ok_deref",
                    "rc_ok_dg",
                    "rc_bad_new",
                    "rc_bad_deref",
                    "rc_bad_dg",
                ],
                true,
            ),
            mk_item(
                "rc_ok_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![hm_ok], rc_hm_ok, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_ok_deref",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![rc_hm_ok_ref], hm_ok_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_ok_dg",
                103,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_hm_ok,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![rc_hm_ok_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_bad_new",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![hm_custom_val], rc_hm_bad, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_bad_deref",
                202,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![rc_hm_bad_ref], hm_bad_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_bad_dg",
                203,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_hm_bad,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![rc_hm_bad_mut], unit, false),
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

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap_clean,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        assert!(
            outcome.committed_rcfree_types.contains(&rc_hm_ok),
            "Rc<HashMap<u32, String>> must commit to rcfree"
        );
        assert!(
            outcome.noop_drop_glues.contains("rc_ok_dg"),
            "Rc<HashMap<u32, String>> drop glue must become a no-op"
        );
        assert!(
            !outcome.committed_rcfree_types.contains(&rc_hm_bad),
            "Rc<HashMap<u32, CustomDrop>> must fail closed and decline rcfree"
        );
    }
}
