//! Drop legality and native `Box<T, Global>` drop-glue emitter.

use std::collections::BTreeSet;

use mires_jsast::ptr;
use mires_runtime::rt_helper::ShimHelper;

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::repr::Carrier;
use crate::jir::semantic::BodySemantic;
use crate::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, NominalAbi, PinnedBoundary, RepresentationCandidate,
    TypeDescriptor, TypeId, TypeKind, TypeTable,
};
use crate::jsast::{self, Stmt};

use super::{slot_type, type_get, LowerCx, SemanticDecline, SignatureSlot};

/// True when dropping `raw_ty` has no user-defined `Drop` side effects under the global
/// allocator: only drop-free scalars/aggregates, canonical global
/// `Vec`/`String`/`Box`/`BTreeMap` containers, standard `HashMap`/`HashSet` (with default
/// `RandomState`), and `mires_js::HashMap`/`HashSet` over recursively trivially-nonthrowing
/// elements. Checks unpeeled transparent wrappers so a `#[repr(transparent)]` newtype with
/// `impl Drop` is never misclassified.
pub(super) fn element_drop_is_trivially_nonthrowing(
    table: &TypeTable,
    interns: &Interns,
    raw_ty: TypeId,
) -> bool {
    element_drop_is_trivially_nonthrowing_with_rcfree(table, interns, raw_ty, &BTreeSet::new())
}

/// Like [`element_drop_is_trivially_nonthrowing`], additionally treating `Rc`/`Arc` types in
/// `committed_rcfree` (never `RefCell`/`Mutex`/`RwLock` or arbitrary `#[repr(transparent)]`
/// user newtypes with their own `impl Drop`) as trivially nonthrowing no-op drops.
pub(super) fn element_drop_is_trivially_nonthrowing_with_rcfree(
    table: &TypeTable,
    interns: &Interns,
    raw_ty: TypeId,
    committed_rcfree: &BTreeSet<TypeId>,
) -> bool {
    let mut visited = BTreeSet::new();
    element_drop_is_trivially_nonthrowing_inner(
        table,
        interns,
        raw_ty,
        committed_rcfree,
        &mut visited,
    )
}

fn element_drop_is_trivially_nonthrowing_inner(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    committed_rcfree: &BTreeSet<TypeId>,
    visited: &mut BTreeSet<TypeId>,
) -> bool {
    if !visited.insert(ty) {
        return true;
    }
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if !desc.layout.needs_drop() {
        return true;
    }
    if desc.layout.has_own_drop() {
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        ) && (committed_rcfree.contains(&ty) || committed_rcfree.contains(&table.peeled(ty)))
        {
            return true;
        }
        match &desc.kind {
            TypeKind::Adt { def, args, .. } => {
                if desc.allocator() == AllocatorIdentity::Global {
                    match desc.candidate() {
                        RepresentationCandidate::String => return true,
                        RepresentationCandidate::Vec | RepresentationCandidate::Box => {
                            return args.first().is_some_and(|inner| {
                                element_drop_is_trivially_nonthrowing_inner(
                                    table,
                                    interns,
                                    *inner,
                                    committed_rcfree,
                                    visited,
                                )
                            });
                        }
                        RepresentationCandidate::BTreeMap => {
                            return args.first().is_some_and(|k| {
                                element_drop_is_trivially_nonthrowing_inner(
                                    table,
                                    interns,
                                    *k,
                                    committed_rcfree,
                                    visited,
                                )
                            }) && args.get(1).is_some_and(|v| {
                                element_drop_is_trivially_nonthrowing_inner(
                                    table,
                                    interns,
                                    *v,
                                    committed_rcfree,
                                    visited,
                                )
                            });
                        }
                        RepresentationCandidate::None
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
                        | RepresentationCandidate::RwLockWriteGuard => {}
                    }
                }
                match desc.boundary_kind() {
                    BoundaryKind::StdHashMap if args.len() == 3 => {
                        return super::map::is_default_random_state(
                            table,
                            interns,
                            def.crate_id,
                            args[2],
                        ) && element_drop_is_trivially_nonthrowing_inner(
                            table,
                            interns,
                            args[0],
                            committed_rcfree,
                            visited,
                        ) && element_drop_is_trivially_nonthrowing_inner(
                            table,
                            interns,
                            args[1],
                            committed_rcfree,
                            visited,
                        );
                    }
                    BoundaryKind::StdHashSet if args.len() == 2 => {
                        return super::map::is_default_random_state(
                            table,
                            interns,
                            def.crate_id,
                            args[1],
                        ) && element_drop_is_trivially_nonthrowing_inner(
                            table,
                            interns,
                            args[0],
                            committed_rcfree,
                            visited,
                        );
                    }
                    BoundaryKind::HostHashMap if args.len() == 2 => {
                        return element_drop_is_trivially_nonthrowing_inner(
                            table,
                            interns,
                            args[0],
                            committed_rcfree,
                            visited,
                        ) && element_drop_is_trivially_nonthrowing_inner(
                            table,
                            interns,
                            args[1],
                            committed_rcfree,
                            visited,
                        );
                    }
                    BoundaryKind::HostHashSet if args.len() == 1 => {
                        return element_drop_is_trivially_nonthrowing_inner(
                            table,
                            interns,
                            args[0],
                            committed_rcfree,
                            visited,
                        );
                    }
                    _ => return false,
                }
            }
            _ => return false,
        }
    }
    if let Some(inner) = desc.js.transparent {
        return element_drop_is_trivially_nonthrowing_inner(
            table,
            interns,
            inner.ty,
            committed_rcfree,
            visited,
        );
    }
    match &desc.kind {
        TypeKind::Tuple(fields) => fields.iter().all(|field| {
            element_drop_is_trivially_nonthrowing_inner(
                table,
                interns,
                *field,
                committed_rcfree,
                visited,
            )
        }),
        TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
            element_drop_is_trivially_nonthrowing_inner(
                table,
                interns,
                *element,
                committed_rcfree,
                visited,
            )
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.iter().all(|field| {
            element_drop_is_trivially_nonthrowing_inner(
                table,
                interns,
                field.ty,
                committed_rcfree,
                visited,
            )
        }),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => variants.iter().all(|variant| {
            variant.fields.iter().all(|field| {
                element_drop_is_trivially_nonthrowing_inner(
                    table,
                    interns,
                    field.ty,
                    committed_rcfree,
                    visited,
                )
            })
        }),
        _ => false,
    }
}

/// The pointee whose glue a native `Box` drop must call, or `None` when dropping the pointee is a
/// no-op. Custom pointee destructors stay baseline: this Box lowering only admits structural
/// compiler glue, whose exact monomorphization the linker can resolve.
pub fn required_box_pointee_drop(cx: &LowerCx<'_>) -> Result<Option<TypeId>, SemanticDecline> {
    let pointee = box_pointee(cx)?;
    if pointee.layout.has_own_drop() {
        return Err(SemanticDecline::ElementHasOwnDrop);
    }
    if pointee.layout.needs_drop() {
        // Boxed arrays (`Box<[T; N]>`) store their elements flat in the allocation buffer rather
        // than as a single wrapped array at `$b[$o]`, so structural pointee drops stay baseline.
        let peeled = cx.table.peeled(pointee.id);
        if matches!(
            cx.table.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Array { .. })
        ) {
            return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
        }
    }
    Ok(pointee.layout.needs_drop().then_some(pointee.id))
}

/// Proof gate for replacing compiler-generated `Box<T>` drop glue.
pub(super) fn legality_box_drop(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    super::legality_unit_return(cx)?;
    required_box_pointee_drop(cx).map(|_| ())
}

/// Compiler-generated `Box<T>` drop glue under [`Carrier::NativeBox`]. The carrier retains the
/// baseline pointer shape, calls exact structural pointee glue when needed, and leaves the now
/// unreachable allocation to JavaScript GC.
pub(super) fn box_drop(
    cx: &LowerCx<'_>,
    carrier: Option<Carrier>,
    _helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    if carrier != Some(Carrier::NativeBox) {
        return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
    }
    let Some(pointee_ty) = required_box_pointee_drop(cx)? else {
        return Ok(vec![jsast::ret_void()]);
    };
    let glue = cx
        .element_glue
        .ok_or(SemanticDecline::ElementDropRequired)?;
    refs.insert(glue.clone());

    let argument = slot_type(cx.sig, SignatureSlot::Argument(0))?;
    let boxed = match type_get(cx.table, argument)?.kind {
        TypeKind::Reference { .. } | TypeKind::RawPointer { .. } => {
            ptr::slot_element(jsast::id("$native0"))
        }
        _ => jsast::id("$native0"),
    };
    // Indirect pointees receive their JS object (`$nativeBox.$b[$nativeBox.$o]`), whereas direct
    // pointees (including erased single-field newtypes wrapping a `Box`/`Rc` and niche-unboxed
    // `Option<T>`) receive the slot pointer `$nativeBox` itself as `&mut T`.
    let pointee_arg = if cx.table.is_indirect(pointee_ty) {
        ptr::slot_element(jsast::id("$nativeBox"))
    } else {
        jsast::id("$nativeBox")
    };
    Ok(vec![
        jsast::const_("$nativeBox", boxed),
        jsast::expr_stmt(jsast::call(jsast::id(glue.as_str()), vec![pointee_arg])),
        jsast::ret_void(),
    ])
}

fn box_pointee<'a>(cx: &LowerCx<'a>) -> Result<&'a TypeDescriptor, SemanticDecline> {
    let dropped = match cx.semantic {
        BodySemantic::DropGlue { ty: dropped, .. } => dropped,
        BodySemantic::Standard(operation) => {
            return Err(SemanticDecline::UnsupportedOperation(operation));
        }
        BodySemantic::Ordinary
        | BodySemantic::StdContainerDrop
        | BodySemantic::PanicImpl
        | BodySemantic::JsExport
        | BodySemantic::JsExportUnchecked
        | BodySemantic::JsExportOut
        | BodySemantic::JsMarshalToJs
        | BodySemantic::JsMarshalFromJs
        | BodySemantic::JsCodecToJs
        | BodySemantic::JsCodecFromJs => {
            return Err(SemanticDecline::NotAStandardOperation);
        }
    };
    let descriptor = type_get(cx.table, dropped)?;
    if descriptor.candidate() != RepresentationCandidate::Box
        || descriptor.abi() != NominalAbi::Rust
        || descriptor.allocator() != AllocatorIdentity::Global
        || descriptor.boundary() != PinnedBoundary::None
        || !descriptor.layout.is_sized()
        || descriptor.layout.is_zst()
    {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    }
    let pointee = match &descriptor.kind {
        TypeKind::Adt { args, .. } => args.first().copied(),
        _ => None,
    }
    .ok_or(SemanticDecline::UnknownElementLayout)?;
    let pointee = type_get(cx.table, pointee)?;
    if !pointee.layout.is_sized()
        || pointee.layout.is_zst()
        || pointee.layout.size().is_none()
        || pointee.layout.align().is_none()
    {
        return Err(SemanticDecline::UnknownElementLayout);
    }
    Ok(pointee)
}
