//! Candidate discovery and coinductive payload drop-freeness checks for `rcfree`
//! (`Rc<T>` / `Arc<T>`) and `cell_form` (`RefCell<T>` / `Mutex<T>` / `RwLock<T>`).

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{PreAbi, VerifiedFunc};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BodySemantic, Signature, StandardOperation};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, IntRepr, NominalAbi,
    PinnedBoundary, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::item::{JsName, LinkItem};
use crate::lower::js::ast_util::{TypedArrayKind, TypedArrayKindExt};
use crate::plan::native_types::{NativeBody, ReprCx};

use super::{
    CellCandidate, CellKind, CellOpKind, LockOkRepr, PlanState, RcCandidate, RcOpKind,
    RcPayloadKind, SupportedCellItem, SupportedRcItem,
};

pub(super) fn deref_peeled(table: &TypeTable, ty: TypeId) -> TypeId {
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
pub(super) fn deref_unpeeled(table: &TypeTable, ty: TypeId) -> TypeId {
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
        TypeKind::Str
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. } => None,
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
        RepresentationCandidate::None
        | RepresentationCandidate::Box
        | RepresentationCandidate::Vec
        | RepresentationCandidate::String
        | RepresentationCandidate::BTreeMap
        | RepresentationCandidate::StructuralEqEnum
        | RepresentationCandidate::RefCell
        | RepresentationCandidate::RefCellRef
        | RepresentationCandidate::RefCellRefMut
        | RepresentationCandidate::Mutex
        | RepresentationCandidate::MutexGuard
        | RepresentationCandidate::RwLock
        | RepresentationCandidate::RwLockReadGuard
        | RepresentationCandidate::RwLockWriteGuard => return None,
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
        RepresentationCandidate::None
        | RepresentationCandidate::Box
        | RepresentationCandidate::Vec
        | RepresentationCandidate::String
        | RepresentationCandidate::BTreeMap
        | RepresentationCandidate::StructuralEqEnum
        | RepresentationCandidate::Rc
        | RepresentationCandidate::Arc
        | RepresentationCandidate::RefCellRef
        | RepresentationCandidate::RefCellRefMut
        | RepresentationCandidate::MutexGuard
        | RepresentationCandidate::RwLockReadGuard
        | RepresentationCandidate::RwLockWriteGuard => return None,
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
        CellKind::Mutex | CellKind::RwLock => {
            if let TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } = &desc.kind
            {
                if fields.is_empty() {
                    true
                } else {
                    fields.iter().any(|f| {
                        matches!(f.key, FieldKey::Name(id) if interns.str(id) == Some("poisoned"))
                    })
                }
            } else {
                true
            }
        }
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
        RepresentationCandidate::None
        | RepresentationCandidate::Box
        | RepresentationCandidate::Vec
        | RepresentationCandidate::String
        | RepresentationCandidate::BTreeMap
        | RepresentationCandidate::StructuralEqEnum
        | RepresentationCandidate::Rc
        | RepresentationCandidate::Arc
        | RepresentationCandidate::RefCell
        | RepresentationCandidate::Mutex
        | RepresentationCandidate::RwLock => None,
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
    use mires_object::jir::types::{FieldIdx, SpecializedEnumRepr, VariantIdx, WireEnumRepr};
    if *result_ok_variant != Some(VariantIdx(0)) || variants.len() != 2 {
        return None;
    }
    let [ok_field] = variants[VariantIdx(0)].fields.as_slice() else {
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
        FieldKey::Index(_) | FieldKey::Transparent => None,
    };
    match repr {
        EnumRepr::Specialized(
            SpecializedEnumRepr::ErrBox {
                ok_variant: VariantIdx(0),
                ok_field: FieldIdx(0),
                ..
            }
            | SpecializedEnumRepr::NullNiche {
                some_variant: VariantIdx(0),
                none_variant: VariantIdx(1),
            }
            | SpecializedEnumRepr::SentinelNiche {
                some_variant: VariantIdx(0),
                none_variant: VariantIdx(1),
                some_field: FieldIdx(0),
            },
        ) => Some(LockOkRepr::Bare),
        EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        }) => Some(LockOkRepr::NullNone),
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }) => {
            Some(LockOkRepr::IntTagZero)
        }
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }) => {
            if types.is_zst(ok_field.ty) || matches!(ok_field.key, FieldKey::Transparent) {
                Some(LockOkRepr::IntTagEmptyObj)
            } else {
                Some(LockOkRepr::IntTagField0 {
                    key_is_underscore: key_is_underscore(ok_field.key)?,
                })
            }
        }
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: true }) => {
            (interns.str(variants[VariantIdx(0)].name) == Some("Ok"))
                .then_some(LockOkRepr::TagOkStr)
        }
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }) => {
            if interns.str(variants[VariantIdx(0)].name) != Some("Ok") {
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
        EnumRepr::Wire(WireEnumRepr::Number { width, .. })
            if width.int_repr() == IntRepr::Number
                && types.logical_discriminant(peeled, VariantIdx(0)) == Some(0) =>
        {
            Some(LockOkRepr::IntTagZero)
        }
        EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::State)
        | EnumRepr::Specialized(
            SpecializedEnumRepr::NullNiche { .. }
            | SpecializedEnumRepr::SentinelNiche { .. }
            | SpecializedEnumRepr::ErrBox { .. },
        ) => None,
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
    use mires_object::jir::types::VariantIdx;
    if *result_ok_variant != Some(VariantIdx(0)) || variants.len() != 2 {
        return None;
    }
    let [ok_field] = variants[VariantIdx(0)].fields.as_slice() else {
        return None;
    };
    let [err_field] = variants[VariantIdx(1)].fields.as_slice() else {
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

pub(super) struct Discovery {
    pub(super) rc_candidates: BTreeMap<TypeId, RcCandidate>,
    pub(super) cell_candidates: BTreeMap<TypeId, CellCandidate>,
    pub(super) supported_rc_items: BTreeMap<JsName, SupportedRcItem>,
    pub(super) supported_cell_items: BTreeMap<JsName, SupportedCellItem>,
    /// Maps UNPEELED guard `TypeId` (`Ref`/`RefMut`/`MutexGuard`/`RwLockReadGuard`/
    /// `RwLockWriteGuard`) to its owning cell `TypeId`.
    pub(super) guard_to_cell: BTreeMap<TypeId, TypeId>,
    /// Maps UNPEELED `LockResult<Guard>` / `TryLockResult<Guard>` `TypeId` to its owning cell.
    pub(super) guard_result_to_cell: BTreeMap<TypeId, TypeId>,
    /// Maps UNPEELED `PoisonError<Guard>` / `TryLockError<Guard>` `TypeId` to its owning cell.
    pub(super) guard_err_to_cell: BTreeMap<TypeId, TypeId>,
}

#[derive(Clone, Copy)]
struct RcStdOpSpec {
    op: RcOpKind,
    expected_args: usize,
    from_result: bool,
}

#[derive(Clone, Copy)]
enum CellTypeSource {
    ArgValue,
    ArgDeref,
    Result,
}

#[derive(Clone, Copy)]
enum CellReturnKind {
    Plain,
    LockResult,
    GuardLockResult,
}

#[derive(Clone, Copy)]
struct CellStdOpSpec {
    op: CellOpKind,
    expected_args: usize,
    cell_source: CellTypeSource,
    return_kind: CellReturnKind,
}

enum RcCellStdOp {
    Rc(RcStdOpSpec),
    Cell(CellStdOpSpec),
    GuardDeref(CellOpKind),
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive StandardOperation match required by wildcard_enum_match_arm"
)]
fn classify_rc_cell_std_op(op: StandardOperation) -> Option<RcCellStdOp> {
    use StandardOperation as S;
    match op {
        S::RcNew => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::New,
            expected_args: 1,
            from_result: true,
        })),
        S::RcClone => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::Clone,
            expected_args: 1,
            from_result: false,
        })),
        S::RcDeref => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::Deref,
            expected_args: 1,
            from_result: false,
        })),
        S::RcDrop => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::Drop,
            expected_args: 1,
            from_result: false,
        })),
        S::RcFromVec => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::FromVec,
            expected_args: 1,
            from_result: true,
        })),
        S::RcFromSliceCopy => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::FromSliceCopy,
            expected_args: 1,
            from_result: true,
        })),
        S::RcFromBox => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::FromBox,
            expected_args: 1,
            from_result: true,
        })),
        S::RcFromStr => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::FromStr,
            expected_args: 1,
            from_result: true,
        })),
        S::RcFromString => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::FromString,
            expected_args: 1,
            from_result: true,
        })),
        S::RcSameAlloc => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::SameAlloc,
            expected_args: 2,
            from_result: false,
        })),
        S::RefCellNew | S::MutexNew | S::RwLockNew => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::New,
            expected_args: 1,
            cell_source: CellTypeSource::Result,
            return_kind: CellReturnKind::Plain,
        })),
        S::RefCellBorrow => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::Borrow,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::Plain,
        })),
        S::RefCellBorrowMut => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::BorrowMut,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::Plain,
        })),
        S::RefCellIntoInner => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::IntoInner,
            expected_args: 1,
            cell_source: CellTypeSource::ArgValue,
            return_kind: CellReturnKind::Plain,
        })),
        S::RefCellGetMut => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::GetMut,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::Plain,
        })),
        S::RefCellReplace => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::Replace,
            expected_args: 2,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::Plain,
        })),
        S::MutexLock | S::RwLockWrite => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::BorrowMut,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::GuardLockResult,
        })),
        S::MutexTryLock | S::RwLockTryWrite => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::TryBorrowMut,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::GuardLockResult,
        })),
        S::RwLockRead => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::Borrow,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::GuardLockResult,
        })),
        S::RwLockTryRead => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::TryBorrow,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::GuardLockResult,
        })),
        S::MutexIntoInner | S::RwLockIntoInner => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::IntoInner,
            expected_args: 1,
            cell_source: CellTypeSource::ArgValue,
            return_kind: CellReturnKind::LockResult,
        })),
        S::MutexGetMut | S::RwLockGetMut => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::GetMut,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::LockResult,
        })),
        S::MutexIsPoisoned | S::RwLockIsPoisoned => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::IsPoisoned,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::Plain,
        })),
        S::MutexClearPoison | S::RwLockClearPoison => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::ClearPoison,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::Plain,
        })),
        S::RefCellRefDeref | S::RwLockReadGuardDeref => {
            Some(RcCellStdOp::GuardDeref(CellOpKind::RefDeref))
        }
        S::RefCellRefMutDeref | S::MutexGuardDeref | S::RwLockWriteGuardDeref => {
            Some(RcCellStdOp::GuardDeref(CellOpKind::RefMutDeref))
        }
        S::RefCellRefMutDerefMut | S::MutexGuardDerefMut | S::RwLockWriteGuardDerefMut => {
            Some(RcCellStdOp::GuardDeref(CellOpKind::RefMutDerefMut))
        }
        S::VecNew
        | S::VecWithCapacity
        | S::VecLen
        | S::VecCapacity
        | S::VecPush
        | S::VecClear
        | S::VecReserve
        | S::VecAsSlice
        | S::VecAsMutSlice
        | S::VecPop
        | S::VecIsEmpty
        | S::VecRemove
        | S::VecIndex
        | S::VecIndexMut
        | S::VecDrop
        | S::StringNew
        | S::StringWithCapacity
        | S::StringLen
        | S::StringCapacity
        | S::StringPush
        | S::StringPushStr
        | S::StringClear
        | S::StringAsStr
        | S::StringDrop
        | S::SliceSwap
        | S::StringFmtWriteStr
        | S::StringFmtWriteChar
        | S::StringFmtWriteFmt
        | S::F64SpecToString
        | S::IntToString
        | S::BoolToString
        | S::CharToString
        | S::FormatArgumentNewDisplay
        | S::FormatArgsNew
        | S::FormatArgsToString
        | S::BoxDrop
        | S::StrLen
        | S::StrIsCharBoundary
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrFind
        | S::StrRFind
        | S::StrContains
        | S::StrIndex
        | S::StrEq
        | S::StrCmp
        | S::StrStripPrefix
        | S::StrStripSuffix
        | S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrGet
        | S::StrPartialCmp
        | S::StrIsAscii
        | S::SliceIsAscii
        | S::FormatArgumentNewLowerHex
        | S::FormatArgumentNewUpperHex
        | S::F64FromStr
        | S::F32FromStr
        | S::SliceSort
        | S::SliceSortCmp
        | S::StrToLowercase
        | S::StrToUppercase
        | S::StrByteAt
        | S::StrSliceUnchecked
        | S::VecPushMut
        | S::VecReserveExact
        | S::VecShrinkToFit
        | S::VecTruncate
        | S::VecResize
        | S::VecSwapRemove
        | S::VecFromElem
        | S::VecExtendFromSlice
        | S::VecClone
        | S::SliceToVec
        | S::VecRangeIndex
        | S::VecRangeIndexMut
        | S::VecFromBoxArray
        | S::VecIter
        | S::VecIterMut
        | S::VecReplace
        | S::VecMemSwap
        | S::BTreeMapNew
        | S::BTreeMapLen
        | S::BTreeMapIsEmpty
        | S::BTreeMapClear
        | S::BTreeMapContainsKey
        | S::BTreeMapGet
        | S::BTreeMapGetMut
        | S::BTreeMapInsert
        | S::BTreeMapRemove
        | S::BTreeMapDrop
        | S::TypedAlloc
        | S::TypedRealloc
        | S::TypedDealloc
        | S::BoxNew
        | S::TypedDeallocRaw
        | S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromStr
        | S::NativeStrAsStr
        | S::NativeStrLen
        | S::NativeStrCapacity
        | S::NativeStrPushStr
        | S::NativeStrPush
        | S::NativeStrClear
        | S::NativeStrTruncate
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::NativeStrReplaceSlice
        | S::NativeStrExtendWithin
        | S::NativeStrCloneFrom
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::NativeStrRepeat
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::BstrFindChar
        | S::BstrRfindChar
        | S::BstrFindStr
        | S::BstrRfindStr
        | S::RcAllocSlice
        | S::ArcAllocSlice
        | S::NativeVecNew
        | S::NativeVecWithCapacity
        | S::NativeVecFromElemZeroed
        | S::NativeVecFromArray
        | S::NativeVecFromRawParts
        | S::NativeVecCapacity
        | S::NativeVecAsPtr
        | S::NativeVecAsMutPtr
        | S::NativeVecAsSlice
        | S::NativeVecAsMutSlice
        | S::NativeVecReserve
        | S::NativeVecReserveExact
        | S::NativeVecTryReserve
        | S::NativeVecTryReserveExact
        | S::NativeVecShrinkTo
        | S::NativeVecTryShrinkTo
        | S::NativeVecGrowOne
        | S::NativeVecPush
        | S::NativeVecPushMut
        | S::NativeVecPop
        | S::NativeVecIntoBoxedSlice
        | S::BTreeMapIter
        | S::BTreeMapIterNext
        | S::BTreeMapIterNextBack
        | S::BTreeMapIterSizeHint
        | S::BTreeMapIterLen
        | S::BTreeMapIterClone
        | S::BTreeMapIterDefault
        | S::BTreeMapKeys
        | S::BTreeMapKeysNext
        | S::BTreeMapKeysNextBack
        | S::BTreeMapKeysSizeHint
        | S::BTreeMapKeysLen
        | S::BTreeMapKeysClone
        | S::BTreeMapKeysDefault
        | S::BTreeMapValues
        | S::BTreeMapValuesNext
        | S::BTreeMapValuesNextBack
        | S::BTreeMapValuesSizeHint
        | S::BTreeMapValuesLen
        | S::BTreeMapValuesClone
        | S::BTreeMapValuesDefault
        | S::BTreeMapIntoIter
        | S::BTreeMapIntoIterNext
        | S::BTreeMapIntoIterNextBack
        | S::BTreeMapIntoIterSizeHint
        | S::BTreeMapIntoIterLen
        | S::BTreeMapIntoIterDrop
        | S::BTreeMapIntoIterDefault
        | S::BTreeMapClone
        | S::TypeIdEq
        | S::TypeIdPartialEq
        | S::TypeIdPartialNe
        | S::StrFromUtf16
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16
        | S::StrFromUtf16Lossy
        | S::StrEqIgnoreAsciiCase
        | S::StrTrimAscii
        | S::StrTrimAsciiStart
        | S::StrTrimAsciiEnd
        | S::StrReplace
        | S::StrReplacen
        | S::StrSplitOnce
        | S::StrRsplitOnce
        | S::StrChars
        | S::CharsNext
        | S::CharsNextBack
        | S::CharsCount
        | S::CharsAsStr
        | S::CharsSizeHint
        | S::SliceContainsU8
        | S::SliceStartsWithU8
        | S::SliceEndsWithU8
        | S::NativeStrPop
        | S::SliceReverse
        | S::SliceStartsWithU16
        | S::SliceEndsWithU16
        | S::SliceEqU16
        | S::SliceCmpU16
        | S::VecExtendFromVec
        | S::PanicHasCustomHook
        | S::PanicHookInstall
        | S::SliceRevSwap
        | S::SliceAlignTo
        | S::SliceCmp
        | S::PtrSwapNonOverlapping
        | S::PartialOrdLt
        | S::ZipNew => None,
    }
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

/// Stateful two-pass candidate discovery builder for `Rc`/`Arc` and `RefCell`/`Mutex`/`RwLock`.
struct DiscoveryBuilder<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    live: &'a BTreeSet<JsName>,
    cx: &'a ReprCx<'a>,
    default_allocator: bool,
    existing_bodies: &'a BTreeMap<JsName, NativeBody>,
    existing_ssa_bodies: &'a BTreeMap<JsName, VerifiedFunc<PreAbi>>,
    rc_candidates: BTreeMap<TypeId, RcCandidate>,
    cell_candidates: BTreeMap<TypeId, CellCandidate>,
    supported_rc_items: BTreeMap<JsName, SupportedRcItem>,
    supported_cell_items: BTreeMap<JsName, SupportedCellItem>,
    payload_to_cell: BTreeMap<(CellKind, TypeId), Option<TypeId>>,
    guard_to_cell: BTreeMap<TypeId, TypeId>,
    guard_result_to_cell: BTreeMap<TypeId, TypeId>,
    guard_err_to_cell: BTreeMap<TypeId, TypeId>,
    pending_guards: Vec<PendingGuardItem>,
    pending_other_drop_glues: Vec<(JsName, TypeId)>,
}

impl<'a> DiscoveryBuilder<'a> {
    fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        live: &'a BTreeSet<JsName>,
        cx: &'a ReprCx<'a>,
        default_allocator: bool,
        existing_bodies: &'a BTreeMap<JsName, NativeBody>,
        existing_ssa_bodies: &'a BTreeMap<JsName, VerifiedFunc<PreAbi>>,
    ) -> Self {
        Self {
            table,
            live,
            cx,
            default_allocator,
            existing_bodies,
            existing_ssa_bodies,
            rc_candidates: BTreeMap::new(),
            cell_candidates: BTreeMap::new(),
            supported_rc_items: BTreeMap::new(),
            supported_cell_items: BTreeMap::new(),
            payload_to_cell: BTreeMap::new(),
            guard_to_cell: BTreeMap::new(),
            guard_result_to_cell: BTreeMap::new(),
            guard_err_to_cell: BTreeMap::new(),
            pending_guards: Vec::new(),
            pending_other_drop_glues: Vec::new(),
        }
    }

    fn resolve_elem_drop_glue(
        &self,
        payload_ty: TypeId,
        peeled_payload: TypeId,
        payload_needs_drop: bool,
    ) -> Option<JsName> {
        if !payload_needs_drop {
            return None;
        }
        self.cx
            .drop_glue
            .get(&payload_ty)
            .or_else(|| self.cx.drop_glue.get(&peeled_payload))
            .and_then(|g| self.live.get(g.as_str()).cloned())
    }

    fn record_payload_to_cell(
        &mut self,
        cell_kind: CellKind,
        peeled_payload: TypeId,
        cell_ty: TypeId,
    ) {
        self.payload_to_cell
            .entry((cell_kind, peeled_payload))
            .and_modify(|slot| {
                if *slot != Some(cell_ty) {
                    *slot = None;
                }
            })
            .or_insert(Some(cell_ty));
    }

    fn validate_rc_std_op(
        &self,
        types: &TypeTable,
        sig: &Signature,
        kind: RcOpKind,
        payload_ty: TypeId,
        payload_kind: RcPayloadKind,
    ) -> Option<&'static str> {
        match kind {
            RcOpKind::New => (!matches!(payload_kind, RcPayloadKind::Sized { .. }))
                .then_some("legality.rc-new requires sized payload"),
            RcOpKind::FromVec => match payload_kind {
                RcPayloadKind::Slice { elem_ty, .. }
                    if self.cx.heap.is_native_vec_ty(types, sig.arguments[0])
                        && crate::analysis::heap::global_vec_elem_ty(types, sig.arguments[0])
                            .is_some_and(|e| types.peeled(e) == types.peeled(elem_ty)) =>
                {
                    None
                }
                RcPayloadKind::Sized { .. } | RcPayloadKind::Slice { .. } | RcPayloadKind::Str => {
                    Some("legality.rc-from-vec requires native_vec_enabled and matching Vec<T>")
                }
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
                RcPayloadKind::Sized { .. } | RcPayloadKind::Str => {
                    Some("legality.rc-from-slice-copy requires slice payload")
                }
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
                            if self.cx.heap.typed_heap_enabled()
                                && !self.cx.heap.non_rc_raw_alloc_reachable()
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
                    && self.cx.heap.native_string_enabled()
                    && is_global_string
                {
                    None
                } else {
                    Some("legality.rc-from-string requires native_string_enabled and global String")
                }
            }
            RcOpKind::Clone
            | RcOpKind::Deref
            | RcOpKind::Drop
            | RcOpKind::DropGlue
            | RcOpKind::SameAlloc => None,
        }
    }

    fn register_rc_std_op(
        &mut self,
        name: &JsName,
        sig: &Signature,
        interns: &Interns,
        spec: RcStdOpSpec,
    ) {
        let types = &interns.types;
        if !self.default_allocator
            || sig.abi.caller_location
            || sig.arguments.len() != spec.expected_args
            || usize::from(sig.abi.parameters) != spec.expected_args
        {
            return;
        }
        let rc_ty = if spec.from_result {
            sig.result
        } else if spec.op == RcOpKind::SameAlloc {
            let rc0 = deref_unpeeled(types, sig.arguments[0]);
            let rc1 = deref_unpeeled(types, sig.arguments[1]);
            if rc0 != rc1
                || !types
                    .get(types.peeled(sig.result))
                    .is_some_and(|d| d.kind == TypeKind::Bool)
            {
                return;
            }
            rc0
        } else {
            deref_unpeeled(types, sig.arguments[0])
        };
        let Some((is_arc, rc_direct, payload_ty, payload_kind)) = valid_rc_ty(
            types,
            interns,
            rc_ty,
            self.cx.heap.fat_str(),
            self.cx.heap.utf16_str_enabled(),
        ) else {
            return;
        };
        if let Some(reason) = self.validate_rc_std_op(types, sig, spec.op, payload_ty, payload_kind)
        {
            self.rc_candidates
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
            return;
        }
        self.rc_candidates.entry(rc_ty).or_insert(RcCandidate {
            is_arc,
            rc_direct,
            payload_ty,
            payload_kind,
            state: PlanState::Active,
        });
        self.supported_rc_items
            .insert(name.clone(), SupportedRcItem { rc_ty, op: spec.op });
    }

    fn register_cell_std_op(
        &mut self,
        name: &JsName,
        op: StandardOperation,
        sig: &Signature,
        interns: &Interns,
        spec: CellStdOpSpec,
    ) {
        let types = &interns.types;
        let expected_abi_params = spec.expected_args + usize::from(sig.abi.caller_location);
        if sig.arguments.len() != spec.expected_args
            || usize::from(sig.abi.parameters) != expected_abi_params
        {
            return;
        }
        let cell_ty = match spec.cell_source {
            CellTypeSource::Result => types.peeled(sig.result),
            CellTypeSource::ArgDeref => deref_peeled(types, sig.arguments[0]),
            CellTypeSource::ArgValue => types.peeled(sig.arguments[0]),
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
            return;
        };
        let lock_ok_repr = match spec.return_kind {
            CellReturnKind::LockResult | CellReturnKind::GuardLockResult => {
                let Some(repr) = classify_lock_ok_repr(types, interns, sig.result) else {
                    return;
                };
                Some(repr)
            }
            CellReturnKind::Plain => None,
        };
        let guard_res_info = match spec.return_kind {
            CellReturnKind::GuardLockResult => {
                let Some(info) = lock_result_guard_and_err_tys(types, sig.result, cell_kind) else {
                    return;
                };
                Some(info)
            }
            CellReturnKind::Plain | CellReturnKind::LockResult => None,
        };
        let peeled_payload = types.peeled(payload_ty);
        let elem_drop_glue =
            self.resolve_elem_drop_glue(payload_ty, peeled_payload, payload_needs_drop);
        let entry = self
            .cell_candidates
            .entry(cell_ty)
            .or_insert_with(|| CellCandidate {
                kind: cell_kind,
                can_poison,
                payload_ty,
                payload_layout: super::CellPayloadLayout {
                    indirect: payload_indirect,
                    zst: payload_zst,
                    needs_drop: payload_needs_drop,
                },
                elem_drop_glue,
                guard_tys: BTreeSet::new(),
                state: PlanState::Active,
            });
        if cell_kind == CellKind::RefCell
            && matches!(spec.op, CellOpKind::Borrow | CellOpKind::BorrowMut)
        {
            let guard_ty = sig.result;
            if matches!(
                types.get(guard_ty).map(|d| d.candidate()),
                Some(RepresentationCandidate::RefCellRef | RepresentationCandidate::RefCellRefMut)
            ) {
                entry.guard_tys.insert(guard_ty);
                self.guard_to_cell.insert(guard_ty, cell_ty);
            }
        } else if let Some((guard_ty, err_ty, inner_poison_err)) = guard_res_info {
            entry.guard_tys.insert(guard_ty);
            self.guard_to_cell.insert(guard_ty, cell_ty);
            self.guard_result_to_cell.insert(sig.result, cell_ty);
            self.guard_err_to_cell.insert(err_ty, cell_ty);
            if let Some(poison_ty) = inner_poison_err {
                self.guard_err_to_cell.insert(poison_ty, cell_ty);
            }
        }
        self.record_payload_to_cell(cell_kind, peeled_payload, cell_ty);
        self.supported_cell_items.insert(
            name.clone(),
            SupportedCellItem {
                cell_ty,
                op: spec.op,
                std_op: Some(op),
                guard_direct: false,
                lock_ok_repr,
            },
        );
    }

    fn register_guard_deref_op(
        &mut self,
        name: &JsName,
        op: StandardOperation,
        sig: &Signature,
        types: &TypeTable,
        kind: CellOpKind,
    ) {
        if sig.abi.caller_location || sig.arguments.len() != 1 || sig.abi.parameters != 1 {
            return;
        }
        // Keep guard_ty UNPEELED: `RwLockReadGuard` (and `MutexGuard`/`RwLockWriteGuard` under
        // `panic=abort`) peel to `&Lock<T>`.
        let guard_ty = deref_unpeeled(types, sig.arguments[0]);
        let Some(cell_kind) = types
            .get(guard_ty)
            .and_then(|d| guard_cell_kind(d.candidate()))
        else {
            return;
        };
        let Some(payload_ty) = adt_first_arg(types, guard_ty) else {
            return;
        };
        self.pending_guards.push(PendingGuardItem {
            name: name.clone(),
            guard_ty,
            op: kind,
            std_op: Some(op),
            cell_kind,
            peeled_payload: types.peeled(payload_ty),
            guard_direct: !types.is_indirect(guard_ty),
        });
    }

    fn register_drop_glue(
        &mut self,
        name: &JsName,
        ty: TypeId,
        sig: &Signature,
        interns: &Interns,
    ) {
        let types = &interns.types;
        if sig.abi.caller_location || sig.arguments.len() != 1 || sig.abi.parameters != 1 {
            return;
        }
        // Check UNPEELED `ty`: a single-field newtype with its own `impl Drop` (`struct R(Rc<T>)`)
        // peels to `Rc<T>`, so peeling here would mistake `DropGlue(R)` for `DropGlue(Rc<T>)` and
        // delete user destructors.
        let Some(desc) = types.get(ty) else {
            return;
        };
        match desc.candidate() {
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
                if self.default_allocator =>
            {
                if let Some((is_arc, rc_direct, payload_ty, payload_kind)) = valid_rc_ty(
                    types,
                    interns,
                    ty,
                    self.cx.heap.fat_str(),
                    self.cx.heap.utf16_str_enabled(),
                ) {
                    self.rc_candidates.entry(ty).or_insert(RcCandidate {
                        is_arc,
                        rc_direct,
                        payload_ty,
                        payload_kind,
                        state: PlanState::Active,
                    });
                    self.supported_rc_items.insert(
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
                    let elem_drop_glue =
                        self.resolve_elem_drop_glue(payload_ty, peeled_payload, payload_needs_drop);
                    self.cell_candidates
                        .entry(ty)
                        .or_insert_with(|| CellCandidate {
                            kind: cell_kind,
                            can_poison,
                            payload_ty,
                            payload_layout: super::CellPayloadLayout {
                                indirect: payload_indirect,
                                zst: payload_zst,
                                needs_drop: payload_needs_drop,
                            },
                            elem_drop_glue,
                            guard_tys: BTreeSet::new(),
                            state: PlanState::Active,
                        });
                    self.record_payload_to_cell(cell_kind, peeled_payload, ty);
                    self.supported_cell_items.insert(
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
            cand @ (RepresentationCandidate::RefCellRef
            | RepresentationCandidate::RefCellRefMut
            | RepresentationCandidate::MutexGuard
            | RepresentationCandidate::RwLockReadGuard
            | RepresentationCandidate::RwLockWriteGuard) => {
                let cell_kind = guard_cell_kind(cand).expect("checked");
                if let Some(payload_ty) = adt_first_arg(types, ty) {
                    self.pending_guards.push(PendingGuardItem {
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
            RepresentationCandidate::None
            | RepresentationCandidate::Box
            | RepresentationCandidate::Vec
            | RepresentationCandidate::String
            | RepresentationCandidate::BTreeMap
            | RepresentationCandidate::StructuralEqEnum
            | RepresentationCandidate::Rc
            | RepresentationCandidate::Arc => {
                if matches!(desc.kind, TypeKind::Adt { .. }) {
                    self.pending_other_drop_glues.push((name.clone(), ty));
                }
            }
        }
    }

    /// Pass 1: discover `Rc`/`Arc` items and direct `RefCell`/`Mutex`/`RwLock` items, deferring
    /// guard deref and drop-glue items until every `(CellKind, payload)` mapping is collected.
    fn scan_live_items(&mut self) {
        for name in self.live {
            if self.existing_bodies.contains_key(name)
                || self.existing_ssa_bodies.contains_key(name)
            {
                continue;
            }
            let Some(item) = self.table.get(name) else {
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
            match body_ref.semantic() {
                Some(BodySemantic::Standard(op)) => match classify_rc_cell_std_op(op) {
                    Some(RcCellStdOp::Rc(spec)) => {
                        self.register_rc_std_op(name, sig, interns, spec)
                    }
                    Some(RcCellStdOp::Cell(spec)) => {
                        self.register_cell_std_op(name, op, sig, interns, spec);
                    }
                    Some(RcCellStdOp::GuardDeref(kind)) => {
                        self.register_guard_deref_op(name, op, sig, &interns.types, kind);
                    }
                    None => {}
                },
                Some(BodySemantic::DropGlue { ty, .. }) => {
                    self.register_drop_glue(name, ty, sig, interns);
                }
                Some(
                    BodySemantic::Ordinary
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
                | None => {}
            }
        }
    }

    /// Pass 2: attach guard deref/drop-glue items, any remaining unpeeled guard types observed in
    /// live `TypeTable`s, and `LockResult`/`TryLockResult`/`PoisonError`/`TryLockError` drop glues.
    fn finish(mut self) -> Discovery {
        for pg in self.pending_guards {
            let cell_ty = self.guard_to_cell.get(&pg.guard_ty).copied().or_else(|| {
                self.payload_to_cell
                    .get(&(pg.cell_kind, pg.peeled_payload))
                    .and_then(|opt| *opt)
            });
            let Some(cell_ty) = cell_ty else {
                continue;
            };
            if let Some(cand) = self.cell_candidates.get_mut(&cell_ty) {
                cand.guard_tys.insert(pg.guard_ty);
                self.guard_to_cell.insert(pg.guard_ty, cell_ty);
                self.supported_cell_items.insert(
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

        // Also associate any unpeeled guard `TypeId` appearing in any live item's `TypeTable`
        // whose `(CellKind, payload)` matches a candidate cell (catches guards produced by
        // unsupported methods like `RefCell::try_borrow`, `Ref::map`, etc.).
        for name in self.live {
            let Some(interns) = self.table.get(name).and_then(|i| i.jir.interns()) else {
                continue;
            };
            let types = &interns.types;
            for desc in types.iter() {
                let Some(cell_kind) = guard_cell_kind(desc.candidate()) else {
                    continue;
                };
                let guard_ty = desc.id;
                if self.guard_to_cell.contains_key(&guard_ty) {
                    continue;
                }
                let Some(payload_ty) = adt_first_arg(types, guard_ty) else {
                    continue;
                };
                if let Some(Some(cell_ty)) = self
                    .payload_to_cell
                    .get(&(cell_kind, types.peeled(payload_ty)))
                {
                    if let Some(cand) = self.cell_candidates.get_mut(cell_ty) {
                        cand.guard_tys.insert(guard_ty);
                        self.guard_to_cell.insert(guard_ty, *cell_ty);
                    }
                }
            }
        }

        // Attach `DropGlue(LockResult<Guard> | TryLockResult<Guard> | PoisonError<Guard> | TryLockError<Guard>)`.
        for (name, ty) in self.pending_other_drop_glues {
            let cell_ty = self
                .guard_result_to_cell
                .get(&ty)
                .copied()
                .or_else(|| self.guard_err_to_cell.get(&ty).copied());
            if let Some(cell_ty) = cell_ty {
                self.supported_cell_items.insert(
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
            rc_candidates: self.rc_candidates,
            cell_candidates: self.cell_candidates,
            supported_rc_items: self.supported_rc_items,
            supported_cell_items: self.supported_cell_items,
            guard_to_cell: self.guard_to_cell,
            guard_result_to_cell: self.guard_result_to_cell,
            guard_err_to_cell: self.guard_err_to_cell,
        }
    }
}

pub(super) fn discover_candidates(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    default_allocator: bool,
    existing_bodies: &BTreeMap<JsName, NativeBody>,
    existing_ssa_bodies: &BTreeMap<JsName, VerifiedFunc<PreAbi>>,
) -> Discovery {
    let mut builder = DiscoveryBuilder::new(
        table,
        live,
        cx,
        default_allocator,
        existing_bodies,
        existing_ssa_bodies,
    );
    builder.scan_live_items();
    builder.finish()
}

/// Coinductive drop-free check for `ty` under `default_allocator` and the current `active_rc` set.
/// Returns `true` only when dropping a value of type `ty` has NO observable user `Drop` side
/// effects (never runs custom `Drop::drop` impls and never observes deallocation via raw pointers).
pub(super) fn payload_is_drop_free(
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
                        && (!heap.non_rc_raw_alloc_reachable() || is_committed_native) =>
                {
                    stack.push(args[0]);
                    stack.push(args[1]);
                    stack.push(args[2]);
                    continue;
                }
                BoundaryKind::StdHashSet
                    if args.len() == 2
                        && desc.allocator() != AllocatorIdentity::Custom
                        && (!heap.non_rc_raw_alloc_reachable() || is_committed_native) =>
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
                BoundaryKind::StdHashMap
                | BoundaryKind::StdHashSet
                | BoundaryKind::HostHashMap
                | BoundaryKind::HostHashSet
                | BoundaryKind::None
                | BoundaryKind::String
                | BoundaryKind::Vec
                | BoundaryKind::Option
                | BoundaryKind::Result
                | BoundaryKind::Box
                | BoundaryKind::BTreeMap
                | BoundaryKind::BTreeSet
                | BoundaryKind::JsMapEntries
                | BoundaryKind::JsBTreeMapEntries
                | BoundaryKind::JsSetEntries
                | BoundaryKind::JsBTreeSetEntries
                | BoundaryKind::HostAny
                | BoundaryKind::JsString
                | BoundaryKind::JsArray
                | BoundaryKind::JsUint8Array
                | BoundaryKind::JsFn
                | BoundaryKind::Promise
                | BoundaryKind::TypedPromise
                | BoundaryKind::Opaque
                | BoundaryKind::JsObject
                | BoundaryKind::HostBox
                | BoundaryKind::DisposableCallback
                | BoundaryKind::JsCallback => {}
            }
        }
        if desc.layout.has_own_drop() {
            if active_rc.contains(&ty) || active_rc.contains(&peeled) {
                continue;
            }
            let TypeKind::Adt { args, .. } = &desc.kind else {
                return false;
            };
            if desc.allocator() != AllocatorIdentity::Global {
                return false;
            }
            match desc.candidate() {
                RepresentationCandidate::String
                    if !heap.non_rc_raw_alloc_reachable() || heap.native_string_enabled() =>
                {
                    continue;
                }
                RepresentationCandidate::Vec
                    if !heap.non_rc_raw_alloc_reachable()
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
                    if heap.typed_heap_enabled() && !heap.non_rc_raw_alloc_reachable() =>
                {
                    if let Some(&elem) = args.first() {
                        stack.push(elem);
                        continue;
                    }
                    return false;
                }
                RepresentationCandidate::BTreeMap
                    if !heap.non_rc_raw_alloc_reachable() || is_committed_native =>
                {
                    if args.len() >= 2 {
                        stack.push(args[0]);
                        stack.push(args[1]);
                        continue;
                    }
                    return false;
                }
                RepresentationCandidate::None
                | RepresentationCandidate::Box
                | RepresentationCandidate::Vec
                | RepresentationCandidate::String
                | RepresentationCandidate::BTreeMap
                | RepresentationCandidate::StructuralEqEnum
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
                | RepresentationCandidate::RefCell
                | RepresentationCandidate::RefCellRef
                | RepresentationCandidate::RefCellRefMut
                | RepresentationCandidate::Mutex
                | RepresentationCandidate::MutexGuard
                | RepresentationCandidate::RwLock
                | RepresentationCandidate::RwLockReadGuard
                | RepresentationCandidate::RwLockWriteGuard => match desc.boundary_kind() {
                    BoundaryKind::BTreeMap
                        if !heap.non_rc_raw_alloc_reachable() || is_committed_native =>
                    {
                        if args.len() >= 2 {
                            stack.push(args[0]);
                            stack.push(args[1]);
                            continue;
                        }
                        return false;
                    }
                    BoundaryKind::BTreeSet
                        if !heap.non_rc_raw_alloc_reachable() || is_committed_native =>
                    {
                        if let Some(&elem) = args.first() {
                            stack.push(elem);
                            continue;
                        }
                        return false;
                    }
                    BoundaryKind::BTreeMap
                    | BoundaryKind::BTreeSet
                    | BoundaryKind::None
                    | BoundaryKind::String
                    | BoundaryKind::Vec
                    | BoundaryKind::Option
                    | BoundaryKind::Result
                    | BoundaryKind::Box
                    | BoundaryKind::StdHashMap
                    | BoundaryKind::HostHashMap
                    | BoundaryKind::StdHashSet
                    | BoundaryKind::HostHashSet
                    | BoundaryKind::JsMapEntries
                    | BoundaryKind::JsBTreeMapEntries
                    | BoundaryKind::JsSetEntries
                    | BoundaryKind::JsBTreeSetEntries
                    | BoundaryKind::HostAny
                    | BoundaryKind::JsString
                    | BoundaryKind::JsArray
                    | BoundaryKind::JsUint8Array
                    | BoundaryKind::JsFn
                    | BoundaryKind::Promise
                    | BoundaryKind::TypedPromise
                    | BoundaryKind::Opaque
                    | BoundaryKind::JsObject
                    | BoundaryKind::HostBox
                    | BoundaryKind::DisposableCallback
                    | BoundaryKind::JsCallback => return false,
                },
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
            // Fail closed on unions, opaque ADTs, closures/coroutines, trait objects, and any
            // other non-structurally-decomposable type that reported `needs_drop()`.
            TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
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
            | TypeKind::Foreign(_) => return false,
        }
    }
    true
}
