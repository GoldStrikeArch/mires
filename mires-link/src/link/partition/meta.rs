//! Per-item and per-function metadata facts cached in `.meta` sidecars and used for Stage 1
//! probes and `BoxSymMode` pre-scanning.

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{Func, OpKind, RCallee, RTerm};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, BorrowKind, CallSemantic, CastKind, ConstTree, DropGlue,
    GlobalReference, Signature, Terminator,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, ExportFieldPolicy, FieldDescriptor,
    FieldIdx, FieldKey, FloatWidth, PinnedBoundary, PointerForm, RepresentationCandidate,
    SpecializedEnumRepr, TypeDescriptor, TypeId, TypeKind, TypeTable, VariantDescriptor,
    VariantIdx, WireEnumRepr,
};

use crate::item::LinkItem;
use crate::rt_helper::ShimHelper;

use super::ItemMetaFacts;

// -------------------------------------------------------------------------------------------
// Per-function metadata scanners (shared by Stage 1 & Stage 2)
// -------------------------------------------------------------------------------------------

/// Exact per-function predicate matching `opt::prune_invoke::program_uses_js_panic_error`.
pub(crate) fn func_uses_js_panic_error(func: &Func, interns: &Interns) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            let OpKind::Call { callee, .. } = &op.kind else {
                return false;
            };
            match callee {
                RCallee::Runtime { member, .. } => {
                    interns.str(*member) == Some(ShimHelper::JsPanicError.js_name())
                }
                RCallee::Foreign { symbol, .. } => {
                    interns.str(*symbol) == Some(ShimHelper::JsPanicError.js_name())
                }
                _ => false,
            }
        })
    })
}

/// Whether `func` directly contains a pointer-provenance observing operation.
pub(crate) fn func_has_local_str_prov_op(func: &Func, interns: &Interns) -> bool {
    let types = &interns.types;
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| match &op.kind {
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance | CastKind::Transmute,
                ..
            } => true,
            OpKind::Binary { op: bop, ty, .. }
                if matches!(
                    bop,
                    BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::Cmp
                ) && matches!(
                    types.get(types.peeled(*ty)).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { .. })
                ) =>
            {
                true
            }
            OpKind::Intrinsic { name, .. } => matches!(
                interns.str(*name),
                Some("ptr_offset_from" | "ptr_offset_from_unsigned" | "sub_ptr" | "transmute")
            ),
            _ => false,
        })
    })
}

fn type_reaches_str_or_raw_ptr(types: &TypeTable, root: TypeId) -> bool {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root];
    while let Some(ty) = stack.pop() {
        let peeled = types.peeled(ty);
        if !visited.insert(peeled) {
            continue;
        }
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        if desc.candidate() == RepresentationCandidate::String {
            return true;
        }
        match &desc.kind {
            TypeKind::Str | TypeKind::RawPointer { .. } | TypeKind::Dynamic { .. } => return true,
            TypeKind::Slice(elem) => {
                if types.byte_element(*elem) {
                    return true;
                }
                stack.push(*elem);
            }
            TypeKind::Reference { pointee, .. } => stack.push(*pointee),
            TypeKind::Array { element, .. } => stack.push(*element),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Closure { upvars, .. } => stack.extend(upvars.iter().copied()),
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|saved| saved.ty));
            }
            TypeKind::CoroutineClosure { upvars, .. } => stack.extend(upvars.iter().copied()),
            TypeKind::Adt { kind, args, .. } => match kind {
                AdtKind::Opaque => return true,
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    if variants.is_empty() {
                        stack.extend(args.iter().copied());
                    } else {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                }
            },
            _ => {}
        }
    }
    false
}

/// Conservative sound check: returns `false` only when `item`/`func` cannot trigger `&str`
/// pointer/offset provenance under any external callee summary.
pub(crate) fn func_has_non_std_str_prov_sink(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> bool {
    if item.crate_name == "core" || item.crate_name == "alloc" {
        return false;
    }
    if func_has_local_str_prov_op(func, interns) {
        return true;
    }
    let types = &interns.types;
    let mut checked: BTreeSet<TypeId> = BTreeSet::new();
    for val in func.values.iter() {
        let peeled = types.peeled(val.ty);
        if checked.insert(peeled) && type_reaches_str_or_raw_ptr(types, peeled) {
            return true;
        }
    }
    for cell in func.cells.iter() {
        let peeled = types.peeled(cell.ty);
        if checked.insert(peeled) && type_reaches_str_or_raw_ptr(types, peeled) {
            return true;
        }
    }
    false
}

fn const_tree_has_type_id(root: &ConstTree) -> bool {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Global {
                target: GlobalReference::Type(_),
                ..
            } => return true,
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Aggregate(fields) | ConstTree::Variant { fields, .. } => {
                stack.extend(fields.iter());
            }
            _ => {}
        }
    }
    false
}

/// Whether `func` directly mentions a `TypeId` constant, intrinsic, or comparison helper.
pub(crate) fn func_uses_type_id(func: &Func, interns: &Interns) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| match &op.kind {
            OpKind::Const(tree) => const_tree_has_type_id(tree),
            OpKind::Intrinsic { name, .. } => {
                matches!(interns.str(*name), Some("type_id" | "type_id_eq"))
            }
            OpKind::Call {
                semantic: CallSemantic::Standard(std_op),
                ..
            } => std_op.is_type_id_cmp(),
            _ => false,
        })
    })
}

/// Whether `func` is a 0-arg candidate that `opt::type_id_fold` can summarize to a constant
/// `TypeId`, `bool` (dependent on `TypeId`), or pure scalar integer.
pub(crate) fn func_is_zero_arg_bool_or_tid(func: &Func, interns: &Interns) -> bool {
    if !func.params().is_empty() || func.blocks.is_empty() {
        return false;
    }
    let peeled = interns.types.peeled(func.sig.result);
    let is_int = interns.types.int_info(peeled).is_some();
    let is_bool_or_adt = matches!(
        interns.types.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Bool | TypeKind::Adt { .. })
    );
    if !is_int && !is_bool_or_adt {
        return false;
    }
    let mut mentions_tid_or_zero_arg_call = false;
    let mut all_pure_ops = true;
    let mut has_non_linear_term = false;
    for block in &func.blocks {
        if !matches!(block.term, RTerm::Goto(_) | RTerm::Return(Some(_))) {
            has_non_linear_term = true;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(tree) if const_tree_has_type_id(tree) => {
                    mentions_tid_or_zero_arg_call = true;
                }
                OpKind::Intrinsic { name, .. }
                    if matches!(interns.str(*name), Some("type_id" | "type_id_eq")) =>
                {
                    mentions_tid_or_zero_arg_call = true;
                }
                OpKind::Call {
                    callee: RCallee::Direct { .. },
                    args,
                    ..
                } if args.is_empty() => {
                    mentions_tid_or_zero_arg_call = true;
                }
                OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } if std_op.is_type_id_cmp() => {
                    mentions_tid_or_zero_arg_call = true;
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { mutable: false, .. }
                | OpKind::Deref(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                _ => {
                    all_pure_ops = false;
                }
            }
        }
    }
    if is_bool_or_adt {
        mentions_tid_or_zero_arg_call
    } else {
        (all_pure_ops && !has_non_linear_term) || mentions_tid_or_zero_arg_call
    }
}

/// Computes [`ItemMetaFacts`] for one built function.
pub(crate) fn compute_item_meta_facts(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> ItemMetaFacts {
    let mut facts = ItemMetaFacts::EMPTY;
    facts.set(
        ItemMetaFacts::USES_JS_PANIC_ERROR,
        func_uses_js_panic_error(func, interns),
    );
    facts.set(
        ItemMetaFacts::HAS_NON_STD_STR_PROV_SINK,
        func_has_non_std_str_prov_sink(item, func, interns),
    );
    facts.set(
        ItemMetaFacts::USES_TYPE_ID,
        func_uses_type_id(func, interns),
    );
    facts.set(
        ItemMetaFacts::HAS_ZERO_ARG_BOOL_OR_TID,
        func_is_zero_arg_bool_or_tid(func, interns),
    );
    facts
}

/// Computes [`ItemMetaFacts`] directly from JIR-S [`mires_object::jir::semantic::FnBody`] for
/// functions eligible for `fast_dev` lowering, avoiding SSA construction.
pub(crate) fn compute_fn_body_meta_facts(
    item: &LinkItem,
    body: &mires_object::jir::semantic::FnBody,
    interns: &Interns,
) -> ItemMetaFacts {
    use mires_object::jir::semantic::{
        Callee, Constant, Operand, OperandKind, Rvalue, StatementKind,
    };

    let operand_uses_type_id = |op: &Operand| match &op.kind {
        OperandKind::Constant(Constant::Pointer {
            target: GlobalReference::Type(_),
            ..
        }) => true,
        OperandKind::Constant(Constant::Memory(tree)) => const_tree_has_type_id(tree),
        _ => false,
    };

    let mut uses_js_panic_error = false;
    let mut uses_type_id = false;
    let mut has_zero_arg_direct_call = false;
    let mut all_pure_linear = true;
    for block in &body.blocks {
        for stmt in &block.statements {
            match &stmt.kind {
                StatementKind::Assign { value, .. } => match value {
                    Rvalue::Use(op)
                    | Rvalue::Unary { value: op, .. }
                    | Rvalue::Cast { value: op, .. }
                    | Rvalue::Repeat { value: op, .. }
                    | Rvalue::WrapUnsafeBinder(op) => {
                        uses_type_id |= operand_uses_type_id(op);
                    }
                    Rvalue::Binary { left, right, .. } => {
                        uses_type_id |= operand_uses_type_id(left);
                        uses_type_id |= operand_uses_type_id(right);
                    }
                    Rvalue::Aggregate { operands, .. } => {
                        for op in operands {
                            uses_type_id |= operand_uses_type_id(op);
                        }
                    }
                    Rvalue::Reference { kind, .. } => {
                        if matches!(kind, BorrowKind::Mutable | BorrowKind::TwoPhase) {
                            all_pure_linear = false;
                        }
                    }
                    Rvalue::Reborrow { mutable: true, .. } | Rvalue::RawPointer { .. } => {
                        all_pure_linear = false;
                    }
                    Rvalue::Discriminant(_)
                    | Rvalue::CopyForDeref(_)
                    | Rvalue::Reborrow { mutable: false, .. } => {}
                },
                StatementKind::CopyNonOverlapping { .. } => {
                    all_pure_linear = false;
                }
                StatementKind::SetDiscriminant { .. }
                | StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::Assume(_)
                | StatementKind::Nop => {}
            }
        }
        match &block.terminator {
            Terminator::Goto(_)
            | Terminator::Return
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. }
            | Terminator::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            Terminator::Call(call) => {
                all_pure_linear = false;
                match &call.callee {
                    Callee::Direct(_) => {
                        if call.arguments.is_empty() {
                            has_zero_arg_direct_call = true;
                        }
                    }
                    Callee::Runtime { member, .. } => {
                        if interns.str(*member) == Some(ShimHelper::JsPanicError.js_name()) {
                            uses_js_panic_error = true;
                        }
                    }
                    Callee::Foreign { symbol, .. } => {
                        if interns.str(*symbol) == Some(ShimHelper::JsPanicError.js_name()) {
                            uses_js_panic_error = true;
                        }
                    }
                    Callee::Intrinsic { name, .. } => {
                        if matches!(interns.str(*name), Some("type_id" | "type_id_eq")) {
                            uses_type_id = true;
                        }
                    }
                    _ => {}
                }
                if let CallSemantic::Standard(std_op) = call.semantic {
                    uses_type_id |= std_op.is_type_id_cmp();
                }
                for arg in &call.arguments {
                    uses_type_id |= operand_uses_type_id(arg);
                }
            }
            _ => {
                all_pure_linear = false;
            }
        }
    }

    let has_non_std_str_prov_sink = if item.crate_name == "core" || item.crate_name == "alloc" {
        false
    } else {
        let types = &interns.types;
        let mut checked: BTreeSet<TypeId> = BTreeSet::new();
        body.locals.iter().any(|local| {
            let peeled = types.peeled(local.ty);
            checked.insert(peeled) && type_reaches_str_or_raw_ptr(types, peeled)
        })
    };

    let has_zero_arg_bool_or_tid = if body.signature.arguments.is_empty() && !body.blocks.is_empty()
    {
        let peeled = interns.types.peeled(body.signature.result);
        let is_int = interns.types.int_info(peeled).is_some();
        let is_bool_or_adt = matches!(
            interns.types.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Bool | TypeKind::Adt { .. })
        );
        if is_bool_or_adt {
            uses_type_id || has_zero_arg_direct_call
        } else if is_int {
            all_pure_linear || uses_type_id || has_zero_arg_direct_call
        } else {
            false
        }
    } else {
        false
    };

    let mut facts = ItemMetaFacts::EMPTY;
    facts.set(ItemMetaFacts::USES_JS_PANIC_ERROR, uses_js_panic_error);
    facts.set(
        ItemMetaFacts::HAS_NON_STD_STR_PROV_SINK,
        has_non_std_str_prov_sink,
    );
    facts.set(ItemMetaFacts::USES_TYPE_ID, uses_type_id);
    facts.set(
        ItemMetaFacts::HAS_ZERO_ARG_BOOL_OR_TID,
        has_zero_arg_bool_or_tid,
    );
    facts
}

const DEFAULT_ENUM_TAG: &str = "TAG";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ExportDir {
    In,
    Out,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MarshalSafetyMode {
    /// Unchecked `#[js_export]` parameter or `mires::marshal_from_js` (`InputStyle::Export`).
    ExportIn,
    /// `#[js_export]` / `mires::marshal_to_js` value output (`OutputStyle::Export`, `Result`
    /// not unwrapped to throw).
    ExportOut,
    /// `#[derive(FromJs)]` / `marshal_from_json` (`InputStyle::JsonCodec`).
    CodecIn,
    /// `#[derive(ToJs)]` / `marshal_to_json` (`OutputStyle::JsonCodec`).
    CodecOut,
}

impl MarshalSafetyMode {
    const fn is_codec(self) -> bool {
        matches!(self, Self::CodecIn | Self::CodecOut)
    }

    const fn dir(self) -> ExportDir {
        match self {
            Self::ExportIn | Self::CodecIn => ExportDir::In,
            Self::ExportOut | Self::CodecOut => ExportDir::Out,
        }
    }
}

fn has_export_schema_meta(interns: &Interns, ty: TypeId) -> bool {
    interns.export_schema(ty).is_some_and(|s| !s.is_empty())
}

fn field_schema_meta(interns: &Interns, ty: TypeId, v_idx: u32, f_idx: u32) -> ExportFieldPolicy {
    interns
        .export_schema(ty)
        .and_then(|s| s.field(VariantIdx(v_idx), FieldIdx(f_idx)))
        .copied()
        .unwrap_or_default()
}

fn field_key_str_meta(interns: &Interns, key: FieldKey) -> Option<String> {
    match key {
        FieldKey::Name(id) => interns.str(id).map(str::to_owned),
        FieldKey::Index(i) => Some(format!("_{i}")),
        FieldKey::Transparent => None,
    }
}

fn is_tuple_fields_meta(
    interns: &Interns,
    ty: TypeId,
    v_idx: u32,
    fields: &[FieldDescriptor],
) -> bool {
    if fields.is_empty() {
        return false;
    }
    if fields.len() == 1 && fields[0].key == FieldKey::Transparent {
        return field_schema_meta(interns, ty, v_idx, 0).rename().is_none();
    }
    fields.iter().enumerate().all(|(i, f)| {
        field_schema_meta(interns, ty, v_idx, i as u32)
            .rename()
            .is_none()
            && field_key_str_meta(interns, f.key).as_deref() == Some(format!("_{i}").as_str())
    })
}

fn should_peel_transparent_meta(
    interns: &Interns,
    ty: TypeId,
    desc: &TypeDescriptor,
    is_json_codec: bool,
) -> bool {
    !(has_export_schema_meta(interns, ty)
        || (is_json_codec
            && matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                }
            )))
}

fn canonical_key_for_meta(interns: &Interns, mut ty: TypeId, is_json_codec: bool) -> TypeId {
    let table = &interns.types;
    let mut seen = BTreeSet::new();
    while seen.insert(ty) {
        let Some(desc) = table.get(ty) else {
            break;
        };
        if desc.boundary_kind() != BoundaryKind::None
            || desc.boundary() == PinnedBoundary::Host
            || desc.js.crosses_transparent_union
        {
            break;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            ty = inner;
            continue;
        }
        if let Some(transparent) = desc.js.transparent {
            if should_peel_transparent_meta(interns, ty, desc, is_json_codec) {
                ty = transparent.ty;
                continue;
            }
        }
        if let TypeKind::Reference {
            pointee,
            mutable: false,
        } = desc.kind
        {
            if table.pointer_form(ty) == Some(PointerForm::Thin) {
                ty = pointee;
                continue;
            }
        }
        break;
    }
    ty
}

fn is_opaque_host_handle_desc(desc: &TypeDescriptor) -> bool {
    !desc.js.is_indirect
        && matches!(
            desc.boundary_kind(),
            BoundaryKind::HostAny
                | BoundaryKind::JsString
                | BoundaryKind::JsObject
                | BoundaryKind::JsArray
                | BoundaryKind::JsUint8Array
                | BoundaryKind::JsFn
                | BoundaryKind::Promise
                | BoundaryKind::TypedPromise
                | BoundaryKind::Opaque
                | BoundaryKind::DisposableCallback
                | BoundaryKind::JsCallback
        )
}

/// Walks transparent wrappers step-by-step and returns `true` iff `ty` resolves to an opaque
/// host handle without crossing `is_indirect`, a transparent union, or a non-opaque boundary kind
/// such as `HostBox`, `HostHashMap`, or `HostHashSet` (whose `js.peeled` points to `HostHandle`).
fn is_opaque_host_handle_meta(table: &TypeTable, mut ty: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    while seen.insert(ty) {
        let Some(desc) = table.get(ty) else {
            return false;
        };
        if desc.js.is_indirect || desc.js.crosses_transparent_union {
            return false;
        }
        if is_opaque_host_handle_desc(desc) {
            return true;
        }
        if desc.boundary_kind() != BoundaryKind::None {
            return false;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            ty = inner;
            continue;
        }
        if let Some(transparent) = desc.js.transparent {
            ty = transparent.ty;
            continue;
        }
        if desc.js.peeled != ty {
            ty = desc.js.peeled;
            continue;
        }
        return false;
    }
    false
}

fn box_sym_debug_enabled() -> bool {
    #[expect(
        clippy::disallowed_methods,
        reason = "opt-in MIRES_BOX_SYM_DEBUG diagnostic trace"
    )]
    std::env::var_os("MIRES_BOX_SYM_DEBUG").is_some()
}

fn describe_ty_for_box_sym_debug(interns: Option<&Interns>, ty: TypeId) -> String {
    let Some(interns) = interns else {
        return format!("{ty:?}");
    };
    let Some(desc) = interns.types.get(ty) else {
        return format!("{ty:?}(<missing>)");
    };
    let name = desc.name.and_then(|id| interns.str(id)).unwrap_or("<anon>");
    format!(
        "{ty:?}({name} bk={:?} b={:?} ind={} kind={:?})",
        desc.boundary_kind(),
        desc.boundary(),
        desc.js.is_indirect,
        desc.kind,
    )
}

fn struct_adt_args_meta(
    table: &TypeTable,
    ty: TypeId,
    expected_args: usize,
) -> Option<(&TypeDescriptor, &[TypeId])> {
    let desc = table.get(ty)?;
    let TypeKind::Adt {
        args,
        kind: AdtKind::Struct { .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    (args.len() == expected_args).then_some((desc, args.as_slice()))
}

fn non_custom_vec_elem_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let desc = table.get(ty)?;
    if desc.boundary_kind() != BoundaryKind::Vec || desc.allocator() == AllocatorIdentity::Custom {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    args.first().copied()
}

fn sized_non_custom_box_inner_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let desc = table.get(ty)?;
    if desc.boundary_kind() != BoundaryKind::Box || desc.allocator() == AllocatorIdentity::Custom {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let inner_ty = *args.first()?;
    let inner_desc = table.get(inner_ty)?;
    inner_desc.layout.is_sized().then_some(inner_ty)
}

fn map_entries_tys(table: &TypeTable, ty: TypeId) -> Option<(TypeId, TypeId)> {
    let (desc, args) = struct_adt_args_meta(table, ty, 2)?;
    if !matches!(
        desc.boundary_kind(),
        BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries
    ) {
        return None;
    }
    let transparent = desc.js.transparent?;
    non_custom_vec_elem_ty(table, transparent.ty)?;
    Some((args[0], args[1]))
}

fn set_entries_elem_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let (desc, _) = struct_adt_args_meta(table, ty, 1)?;
    if !matches!(
        desc.boundary_kind(),
        BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries
    ) {
        return None;
    }
    let transparent = desc.js.transparent?;
    non_custom_vec_elem_ty(table, transparent.ty)
}

fn host_hashmap_tys(table: &TypeTable, ty: TypeId) -> Option<(TypeId, TypeId)> {
    let (desc, args) = struct_adt_args_meta(table, ty, 2)?;
    (desc.boundary_kind() == BoundaryKind::HostHashMap).then_some((args[0], args[1]))
}

fn host_hashset_elem_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let (desc, args) = struct_adt_args_meta(table, ty, 1)?;
    (desc.boundary_kind() == BoundaryKind::HostHashSet).then_some(args[0])
}

fn find_field_by_name_meta<'a>(
    interns: &Interns,
    fields: &'a [FieldDescriptor],
    name: &str,
) -> Option<&'a FieldDescriptor> {
    fields
        .iter()
        .find(|f| field_key_str_meta(interns, f.key).as_deref() == Some(name))
}

fn std_hashmap_tys(interns: &Interns, ty: TypeId) -> Option<(TypeId, TypeId)> {
    let table = &interns.types;
    let peeled = table.peeled(ty);
    if table.get(peeled)?.boundary_kind() != BoundaryKind::StdHashMap {
        return None;
    }
    let fields = table.struct_fields(peeled)?;
    let keys = find_field_by_name_meta(interns, fields, "keys")?;
    let vals = find_field_by_name_meta(interns, fields, "vals")?;
    find_field_by_name_meta(interns, fields, "ctrl")?;
    find_field_by_name_meta(interns, fields, "tombstones")?;
    let key_ty = non_custom_vec_elem_ty(table, keys.ty)?;
    let val_ty = non_custom_vec_elem_ty(table, vals.ty)?;
    Some((key_ty, val_ty))
}

fn std_hashset_elem_ty(interns: &Interns, ty: TypeId) -> Option<TypeId> {
    let table = &interns.types;
    let peeled = table.peeled(ty);
    if table.get(peeled)?.boundary_kind() != BoundaryKind::StdHashSet {
        return None;
    }
    let fields = table.struct_fields(peeled)?;
    let map_field = find_field_by_name_meta(interns, fields, "map")
        .or_else(|| fields.iter().find(|f| !table.is_zst(f.ty)))?;
    std_hashmap_tys(interns, map_field.ty).map(|(key_ty, _)| key_ty)
}

fn option_inner_ty(interns: &Interns, ty: TypeId) -> Option<TypeId> {
    let table = &interns.types;
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.boundary_kind() != BoundaryKind::Option {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() != 2 || table.enum_repr(peeled).is_none() {
        return None;
    }
    let mut saw_none = false;
    let mut some_ty = None;
    for variant in variants {
        match interns.str(variant.name) {
            Some("None") if variant.fields.is_empty() => saw_none = true,
            Some("Some") if variant.fields.len() == 1 => {
                some_ty = Some(variant.fields[FieldIdx(0)].ty);
            }
            _ => return None,
        }
    }
    saw_none.then_some(some_ty?)
}

fn result_ok_err_tys(interns: &Interns, ty: TypeId) -> Option<(Option<TypeId>, TypeId)> {
    let table = &interns.types;
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.boundary_kind() != BoundaryKind::Result {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() != 2 || table.enum_repr(peeled).is_none() {
        return None;
    }
    let (ok_idx, err_idx) = match desc.result_ok_variant() {
        Some(VariantIdx(0)) => (0usize, 1usize),
        Some(VariantIdx(1)) => (1usize, 0usize),
        _ => match (
            interns.str(variants[VariantIdx(0)].name),
            interns.str(variants[VariantIdx(1)].name),
        ) {
            (Some("Ok"), Some("Err")) => (0usize, 1usize),
            (Some("Err"), Some("Ok")) => (1usize, 0usize),
            _ => return None,
        },
    };
    let ok_fields = &variants[VariantIdx(ok_idx as u32)].fields;
    let err_fields = &variants[VariantIdx(err_idx as u32)].fields;
    if ok_fields.len() > 1 || err_fields.len() != 1 {
        return None;
    }
    let ok_ty = ok_fields.first().map(|f| f.ty);
    let err_ty = err_fields.first()?.ty;
    Some((ok_ty, err_ty))
}

fn custom_tag_key<'a>(interns: &'a Interns, desc: &TypeDescriptor) -> Option<&'a str> {
    desc.tag_key()
        .and_then(|id| interns.str(id))
        .filter(|tag| !tag.is_empty())
}

fn niche_payload_ty(variants: &[VariantDescriptor], repr: EnumRepr) -> Option<TypeId> {
    let (_, some_variant, some_field) = repr.niche_variants()?;
    variants
        .get(some_variant.as_usize())
        .and_then(|v| v.fields.get(some_field))
        .map(|f| f.ty)
}

/// Conservative least-fixed-point mirror of `export_boundary::classify::needs_conversion` for
/// unchecked `Export` style (`InputStyle::Export` / `OutputStyle::Export`).
///
/// Returns `true` only when `export_boundary` is guaranteed to emit a non-identity conversion for
/// `ty` (constructing a fresh outer JS/Rust container for aggregates instead of passing by
/// identity).
fn ty_converts_export(
    interns: &Interns,
    ty: TypeId,
    dir: ExportDir,
    visited: &mut BTreeSet<TypeId>,
) -> bool {
    let table = &interns.types;
    if table.is_zst(ty) {
        return false;
    }
    let key_ty = canonical_key_for_meta(interns, ty, false);
    if table.is_zst(key_ty) || !visited.insert(key_ty) {
        return false;
    }
    let Some(desc) = table.get(key_ty) else {
        return false;
    };
    match desc.boundary_kind() {
        BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries => {
            return map_entries_tys(table, key_ty).is_some();
        }
        BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries => {
            return set_entries_elem_ty(table, key_ty).is_some();
        }
        BoundaryKind::HostHashMap => return host_hashmap_tys(table, key_ty).is_some(),
        BoundaryKind::HostHashSet => return host_hashset_elem_ty(table, key_ty).is_some(),
        BoundaryKind::StdHashMap => {
            return dir == ExportDir::Out && std_hashmap_tys(interns, key_ty).is_some();
        }
        BoundaryKind::StdHashSet => {
            return dir == ExportDir::Out && std_hashset_elem_ty(interns, key_ty).is_some();
        }
        BoundaryKind::String => return true,
        BoundaryKind::Vec => return non_custom_vec_elem_ty(table, key_ty).is_some(),
        BoundaryKind::Box => return sized_non_custom_box_inner_ty(table, key_ty).is_some(),
        BoundaryKind::Option => return option_inner_ty(interns, key_ty).is_some(),
        BoundaryKind::JsString
        | BoundaryKind::JsObject
        | BoundaryKind::JsArray
        | BoundaryKind::JsUint8Array
        | BoundaryKind::JsFn
        | BoundaryKind::DisposableCallback
        | BoundaryKind::JsCallback
        | BoundaryKind::BTreeMap
        | BoundaryKind::BTreeSet
        | BoundaryKind::HostAny
        | BoundaryKind::Promise
        | BoundaryKind::TypedPromise
        | BoundaryKind::Opaque
        | BoundaryKind::HostBox => return false,
        BoundaryKind::None | BoundaryKind::Result => {}
    }
    if desc.boundary() == PinnedBoundary::Host || desc.js.crosses_transparent_union {
        return false;
    }
    match &desc.kind {
        TypeKind::Char => true,
        TypeKind::Float(FloatWidth::F32) => dir == ExportDir::In,
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => match table.pointer_form(key_ty) {
            Some(PointerForm::Str) => true,
            Some(PointerForm::FatSlice) => {
                matches!(
                    table.get(table.peeled(*pointee)).map(|d| &d.kind),
                    Some(TypeKind::Slice(_))
                )
            }
            _ => false,
        },
        TypeKind::Tuple(elems) => {
            !elems.is_empty()
                && (dir == ExportDir::Out
                    || elems
                        .iter()
                        .any(|&e| ty_converts_export(interns, e, dir, visited)))
        }
        TypeKind::Array { element, .. } => {
            dir == ExportDir::Out || ty_converts_export(interns, *element, dir, visited)
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            !fields.is_empty()
                && (has_export_schema_meta(interns, key_ty)
                    || is_tuple_fields_meta(interns, key_ty, 0, fields.as_slice())
                    || fields.iter().enumerate().any(|(idx, f)| {
                        !field_schema_meta(interns, key_ty, 0, idx as u32).is_omit()
                            && ty_converts_export(interns, f.ty, dir, visited)
                    }))
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => match table.enum_repr(key_ty) {
            Some(
                EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
                | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }),
            ) => has_export_schema_meta(interns, key_ty) || custom_tag_key(interns, desc).is_some(),
            Some(
                repr @ EnumRepr::Specialized(
                    SpecializedEnumRepr::NullNiche { .. }
                    | SpecializedEnumRepr::SentinelNiche { .. }
                    | SpecializedEnumRepr::ZeroNicheU32 { .. },
                ),
            ) => {
                has_export_schema_meta(interns, key_ty)
                    || custom_tag_key(interns, desc).is_some()
                    || niche_payload_ty(variants.as_slice(), repr)
                        .is_some_and(|p| ty_converts_export(interns, p, dir, visited))
            }
            Some(
                EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }),
            ) => {
                has_export_schema_meta(interns, key_ty)
                    || custom_tag_key(interns, desc).is_some_and(|t| t != DEFAULT_ENUM_TAG)
                    || variants.iter().enumerate().any(|(v_idx, v)| {
                        v.fields.iter().enumerate().any(|(f_idx, f)| {
                            !field_schema_meta(interns, key_ty, v_idx as u32, f_idx as u32)
                                .is_omit()
                                && ty_converts_export(interns, f.ty, dir, visited)
                        })
                    })
            }
            _ => false,
        },
        _ => false,
    }
}

fn push_non_omitted_fields(
    interns: &Interns,
    ty: TypeId,
    v_idx: u32,
    fields: &[FieldDescriptor],
    worklist: &mut Vec<TypeId>,
) {
    for (f_idx, field) in fields.iter().enumerate() {
        if !field_schema_meta(interns, ty, v_idx, f_idx as u32).is_omit() {
            worklist.push(field.ty);
        }
    }
}

fn check_marshal_boundary_kind(
    interns: &Interns,
    key_ty: TypeId,
    desc: &TypeDescriptor,
    dir: ExportDir,
    worklist: &mut Vec<TypeId>,
) -> Option<bool> {
    let table = &interns.types;
    match desc.boundary_kind() {
        BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries => {
            let Some((k, v)) = map_entries_tys(table, key_ty) else {
                return Some(false);
            };
            worklist.push(k);
            worklist.push(v);
            Some(true)
        }
        BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries => {
            let Some(e) = set_entries_elem_ty(table, key_ty) else {
                return Some(false);
            };
            worklist.push(e);
            Some(true)
        }
        BoundaryKind::HostHashMap => {
            let Some((k, v)) = host_hashmap_tys(table, key_ty) else {
                return Some(false);
            };
            worklist.push(k);
            worklist.push(v);
            Some(true)
        }
        BoundaryKind::HostHashSet => {
            let Some(e) = host_hashset_elem_ty(table, key_ty) else {
                return Some(false);
            };
            worklist.push(e);
            Some(true)
        }
        BoundaryKind::StdHashMap => {
            if dir != ExportDir::Out {
                return Some(false);
            }
            let Some((k, v)) = std_hashmap_tys(interns, key_ty) else {
                return Some(false);
            };
            worklist.push(k);
            worklist.push(v);
            Some(true)
        }
        BoundaryKind::StdHashSet => {
            if dir != ExportDir::Out {
                return Some(false);
            }
            let Some(e) = std_hashset_elem_ty(interns, key_ty) else {
                return Some(false);
            };
            worklist.push(e);
            Some(true)
        }
        BoundaryKind::String => Some(true),
        BoundaryKind::Vec => {
            let Some(elem) = non_custom_vec_elem_ty(table, key_ty) else {
                return Some(false);
            };
            worklist.push(elem);
            Some(true)
        }
        BoundaryKind::Box => {
            let Some(inner) = sized_non_custom_box_inner_ty(table, key_ty) else {
                return Some(false);
            };
            worklist.push(inner);
            Some(true)
        }
        BoundaryKind::Option => {
            let Some(inner) = option_inner_ty(interns, key_ty) else {
                return Some(false);
            };
            worklist.push(inner);
            Some(true)
        }
        BoundaryKind::HostAny
        | BoundaryKind::JsString
        | BoundaryKind::JsObject
        | BoundaryKind::JsArray
        | BoundaryKind::JsUint8Array
        | BoundaryKind::JsFn
        | BoundaryKind::Promise
        | BoundaryKind::TypedPromise
        | BoundaryKind::Opaque
        | BoundaryKind::DisposableCallback
        | BoundaryKind::JsCallback => Some(is_opaque_host_handle_desc(desc)),
        BoundaryKind::HostBox | BoundaryKind::BTreeMap | BoundaryKind::BTreeSet => Some(false),
        BoundaryKind::None | BoundaryKind::Result => None,
    }
}

fn check_marshal_enum(
    interns: &Interns,
    key_ty: TypeId,
    desc: &TypeDescriptor,
    variants: &[VariantDescriptor],
    mode: MarshalSafetyMode,
    worklist: &mut Vec<TypeId>,
) -> bool {
    let table = &interns.types;
    let repr = table.enum_repr(key_ty);
    if matches!(repr, Some(EnumRepr::Wire(WireEnumRepr::State))) {
        return false;
    }
    if mode.is_codec() {
        if variants.is_empty()
            || (variants.len() > 1 && repr.is_none())
            || matches!(
                repr,
                Some(EnumRepr::Specialized(
                    SpecializedEnumRepr::ErrBox { .. } | SpecializedEnumRepr::TypeofUnion(_)
                ))
            )
        {
            return false;
        }
        for (v_idx, variant) in variants.iter().enumerate() {
            push_non_omitted_fields(
                interns,
                key_ty,
                v_idx as u32,
                variant.fields.as_slice(),
                worklist,
            );
        }
        return true;
    }
    let Some(repr) = repr else {
        return false;
    };
    match repr {
        EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }) => true,
        EnumRepr::Specialized(
            SpecializedEnumRepr::NullNiche { .. }
            | SpecializedEnumRepr::SentinelNiche { .. }
            | SpecializedEnumRepr::ZeroNicheU32 { .. },
        ) => {
            if has_export_schema_meta(interns, key_ty) || custom_tag_key(interns, desc).is_some() {
                if variants.is_empty() {
                    return false;
                }
                for (v_idx, variant) in variants.iter().enumerate() {
                    push_non_omitted_fields(
                        interns,
                        key_ty,
                        v_idx as u32,
                        variant.fields.as_slice(),
                        worklist,
                    );
                }
            } else {
                let Some(payload) = niche_payload_ty(variants, repr) else {
                    return false;
                };
                worklist.push(payload);
            }
            true
        }
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }) => {
            if variants.is_empty() {
                return false;
            }
            let dir = mode.dir();
            let converts_all_variants = has_export_schema_meta(interns, key_ty)
                || custom_tag_key(interns, desc).is_some_and(|tag| tag != DEFAULT_ENUM_TAG);
            if !converts_all_variants {
                // Default `"TAG"` without ExportSchema skips non-converting variants
                // in `enum_tagged_convert` and returns the Rust object by identity.
                let every_variant_converts = variants.iter().enumerate().all(|(v_idx, v)| {
                    v.fields.iter().enumerate().any(|(f_idx, f)| {
                        !field_schema_meta(interns, key_ty, v_idx as u32, f_idx as u32).is_omit()
                            && ty_converts_export(interns, f.ty, dir, &mut BTreeSet::new())
                    })
                });
                if !every_variant_converts {
                    return false;
                }
            }
            for (v_idx, variant) in variants.iter().enumerate() {
                push_non_omitted_fields(
                    interns,
                    key_ty,
                    v_idx as u32,
                    variant.fields.as_slice(),
                    worklist,
                );
            }
            true
        }
        EnumRepr::Wire(WireEnumRepr::State)
        | EnumRepr::Specialized(
            SpecializedEnumRepr::ErrBox { .. }
            | SpecializedEnumRepr::TypeofUnion(_)
            | SpecializedEnumRepr::TaggedInt(_),
        ) => false,
    }
}

/// Iterative worklist proof that marshaling `root_ty` under `mode` never exposes an internal Rust
/// aggregate by identity (on `Out`) and never stores an external JS object/array/TypedArray by
/// identity into Rust storage that could enter `_boxes`, `_offset0_of`, `_fvs_sym`, or `_pbv_sym`
/// (on `In`). Fails closed on every identity-passed aggregate, zero-copy slice input, `HostBox`,
/// custom-allocator container, or unrecognized shape.
fn is_box_sym_safe_marshal_ty(interns: &Interns, root_ty: TypeId, mode: MarshalSafetyMode) -> bool {
    let table = &interns.types;
    let is_codec = mode.is_codec();
    let dir = mode.dir();
    let trace_fail = |reason: &str, ty: TypeId| {
        if box_sym_debug_enabled() {
            eprintln!(
                "[box_sym] unsafe_marshal_ty ({reason}): mode={mode:?} ty={}",
                describe_ty_for_box_sym_debug(Some(interns), ty),
            );
        }
    };
    let mut visited = BTreeSet::new();
    let mut worklist = vec![root_ty];

    while let Some(ty) = worklist.pop() {
        if table.is_zst(ty) {
            continue;
        }
        let key_ty = canonical_key_for_meta(interns, ty, is_codec);
        if table.is_zst(key_ty) {
            continue;
        }
        if !visited.insert(key_ty) {
            continue;
        }
        let Some(desc) = table.get(key_ty) else {
            trace_fail("missing_desc", key_ty);
            return false;
        };

        if let Some(handled) =
            check_marshal_boundary_kind(interns, key_ty, desc, dir, &mut worklist)
        {
            if !handled {
                trace_fail("unsafe_boundary_kind", key_ty);
                return false;
            }
            continue;
        }

        if desc.js.crosses_transparent_union {
            trace_fail("crosses_transparent_union", key_ty);
            return false;
        }
        if desc.boundary() == PinnedBoundary::Host {
            if is_opaque_host_handle_meta(table, key_ty) {
                continue;
            }
            trace_fail("pinned_host", key_ty);
            return false;
        }

        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never => {}
            TypeKind::Reference {
                pointee,
                mutable: false,
            } => match table.pointer_form(key_ty) {
                Some(PointerForm::Str) => {}
                Some(PointerForm::FatSlice) => {
                    // Incoming `&[T]` is zero-copy over caller TypedArrays/Arrays (`emit_in.rs`),
                    // so fail closed on `In`; outgoing `&[T]` always allocates a fresh Array/Uint8Array.
                    if dir != ExportDir::Out {
                        trace_fail("zero_copy_slice_in", key_ty);
                        return false;
                    }
                    let Some(TypeKind::Slice(elem)) =
                        table.get(table.peeled(*pointee)).map(|d| &d.kind)
                    else {
                        trace_fail("non_slice_fat_ref", key_ty);
                        return false;
                    };
                    worklist.push(*elem);
                }
                _ => {
                    trace_fail("unsafe_ref", key_ty);
                    return false;
                }
            },
            TypeKind::Tuple(elems) => {
                if elems.is_empty() {
                    continue;
                }
                // Under `OutputStyle::Export`, `export_boundary/classify.rs` detaches every
                // non-empty tuple into a fresh JS array (mirroring `[T; N]` and tuple structs),
                // whereas unchecked `InputStyle::Export` classifies all-identity tuples as
                // `MarshalPlan::Identity` and must fail closed.
                if !is_codec && !ty_converts_export(interns, key_ty, dir, &mut BTreeSet::new()) {
                    trace_fail("identity_tuple", key_ty);
                    return false;
                }
                worklist.extend(elems.iter().copied());
            }
            TypeKind::Array { element, length } => {
                if *length == 0 || table.is_zst(*element) {
                    continue;
                }
                if mode == MarshalSafetyMode::ExportIn
                    && !ty_converts_export(interns, *element, ExportDir::In, &mut BTreeSet::new())
                {
                    trace_fail("identity_array_in", key_ty);
                    return false;
                }
                worklist.push(*element);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if fields.is_empty() {
                    // Non-ZST fieldless struct under Export style classifies as Identity.
                    if !is_codec {
                        trace_fail("identity_empty_struct", key_ty);
                        return false;
                    }
                    continue;
                }
                if !is_codec && !ty_converts_export(interns, key_ty, dir, &mut BTreeSet::new()) {
                    trace_fail("identity_struct", key_ty);
                    return false;
                }
                push_non_omitted_fields(interns, key_ty, 0, fields.as_slice(), &mut worklist);
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if !check_marshal_enum(
                    interns,
                    key_ty,
                    desc,
                    variants.as_slice(),
                    mode,
                    &mut worklist,
                ) {
                    trace_fail("unsafe_enum", key_ty);
                    return false;
                }
            }
            _ => {
                trace_fail("unsupported_kind", key_ty);
                return false;
            }
        }
    }

    true
}

fn is_box_sym_safe_export_return(interns: &Interns, ret_ty: TypeId) -> bool {
    if interns.types.is_zst(ret_ty) {
        return true;
    }
    if let Some((ok_ty, err_ty)) = result_ok_err_tys(interns, ret_ty) {
        return ok_ty.is_none_or(|ok| {
            is_box_sym_safe_marshal_ty(interns, ok, MarshalSafetyMode::ExportOut)
        }) && is_box_sym_safe_marshal_ty(interns, err_ty, MarshalSafetyMode::ExportOut);
    }
    is_box_sym_safe_marshal_ty(interns, ret_ty, MarshalSafetyMode::ExportOut)
}

fn unwrap_json_marshal_ref_ty(interns: &Interns, value_ty: TypeId) -> Option<TypeId> {
    let table = &interns.types;
    let ref_desc = table.get(value_ty)?;
    let TypeKind::Reference {
        pointee,
        mutable: false,
    } = ref_desc.kind
    else {
        return None;
    };
    if !matches!(
        table.pointer_form(value_ty),
        Some(PointerForm::Slot | PointerForm::Thin)
    ) {
        return None;
    }
    let pointee_desc = table.get(pointee)?;
    let TypeKind::Adt {
        kind: AdtKind::Struct { name, fields, .. },
        ..
    } = &pointee_desc.kind
    else {
        return None;
    };
    if interns.str(*name) != Some("__MiresJsonRef") || fields.len() != 1 {
        return None;
    }
    Some(fields[FieldIdx(0)].ty)
}

fn unwrap_json_marshal_owned_ty(interns: &Interns, ret_ty: TypeId) -> Option<TypeId> {
    let desc = interns.types.get(ret_ty)?;
    let TypeKind::Adt {
        kind: AdtKind::Struct { name, fields, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if interns.str(*name) != Some("__MiresJsonOwned") || fields.len() != 1 {
        return None;
    }
    Some(fields[FieldIdx(0)].ty)
}

fn unwrap_shared_ref_for_marshal_ty(
    interns: &Interns,
    value_ty: TypeId,
    is_json_codec: bool,
) -> Option<TypeId> {
    let table = &interns.types;
    let mut ty = value_ty;
    let mut seen = BTreeSet::new();
    while seen.insert(ty) {
        if !is_json_codec && table.is_zst(ty) {
            return None;
        }
        let Some(desc) = table.get(ty) else {
            break;
        };
        if desc.boundary_kind() != BoundaryKind::None
            || desc.boundary() == PinnedBoundary::Host
            || desc.js.crosses_transparent_union
        {
            break;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            ty = inner;
            continue;
        }
        if let Some(transparent) = desc.js.transparent {
            if should_peel_transparent_meta(interns, ty, desc, is_json_codec) {
                ty = transparent.ty;
                continue;
            }
        }
        let TypeKind::Reference {
            pointee,
            mutable: false,
        } = desc.kind
        else {
            break;
        };
        if !matches!(
            table.pointer_form(ty),
            Some(PointerForm::Slot | PointerForm::Thin)
        ) {
            break;
        }
        if table.is_zst(pointee) {
            if is_json_codec {
                ty = pointee;
                break;
            }
            return None;
        }
        ty = pointee;
    }
    if !is_json_codec && table.is_zst(ty) {
        return None;
    }
    Some(ty)
}

fn marshal_body_needs_box_sym_non_enum(
    semantic: BodySemantic,
    sig: &Signature,
    interns: Option<&Interns>,
) -> bool {
    match semantic {
        BodySemantic::JsExportOut => {
            let (Some(interns), Some(&value_ty)) = (interns, sig.arguments.first()) else {
                return true;
            };
            !is_box_sym_safe_export_return(interns, value_ty)
        }
        BodySemantic::JsMarshalToJs => {
            let (Some(interns), Some(&value_ty)) = (interns, sig.arguments.first()) else {
                return true;
            };
            if let Some(inner_ref_ty) = unwrap_json_marshal_ref_ty(interns, value_ty) {
                let Some(target_ty) = unwrap_shared_ref_for_marshal_ty(interns, inner_ref_ty, true)
                else {
                    return false;
                };
                !is_box_sym_safe_marshal_ty(interns, target_ty, MarshalSafetyMode::CodecOut)
            } else {
                let Some(target_ty) = unwrap_shared_ref_for_marshal_ty(interns, value_ty, false)
                else {
                    return false;
                };
                !is_box_sym_safe_marshal_ty(interns, target_ty, MarshalSafetyMode::ExportOut)
            }
        }
        BodySemantic::JsMarshalFromJs => {
            let Some(interns) = interns else {
                return true;
            };
            if let Some(inner_ty) = unwrap_json_marshal_owned_ty(interns, sig.result) {
                !is_box_sym_safe_marshal_ty(interns, inner_ty, MarshalSafetyMode::CodecIn)
            } else {
                !is_box_sym_safe_marshal_ty(interns, sig.result, MarshalSafetyMode::ExportIn)
            }
        }
        BodySemantic::JsCodecToJs => {
            let (Some(interns), Some(&value_ty)) = (interns, sig.arguments.first()) else {
                return true;
            };
            let Some(target_ty) = unwrap_shared_ref_for_marshal_ty(interns, value_ty, true) else {
                return false;
            };
            !is_box_sym_safe_marshal_ty(interns, target_ty, MarshalSafetyMode::CodecOut)
        }
        BodySemantic::JsCodecFromJs => {
            let Some(interns) = interns else {
                return true;
            };
            let Some((ok_ty, _)) = result_ok_err_tys(interns, sig.result) else {
                return true;
            };
            ok_ty.is_some_and(|ok| {
                !is_box_sym_safe_marshal_ty(interns, ok, MarshalSafetyMode::CodecIn)
            })
        }
        _ => false,
    }
}

/// Whether `body` forces [`crate::runtime_emit::BoxSymMode::NonEnumerable`] (mirrors
/// `link/emit/runtime.rs::select_box_sym_mode_with_prescan`).
pub(crate) fn body_needs_box_sym_non_enum(
    body: Option<&Body>,
    interns: Option<&crate::jir::Interns>,
) -> bool {
    let Some(body) = body else {
        return false;
    };
    let Some(fn_body) = body.as_fn() else {
        return false;
    };
    if marshal_body_needs_box_sym_non_enum(fn_body.semantic, &fn_body.signature, interns) {
        if box_sym_debug_enabled() {
            let args: Vec<String> = fn_body
                .signature
                .arguments
                .iter()
                .map(|&ty| describe_ty_for_box_sym_debug(interns, ty))
                .collect();
            let ret = describe_ty_for_box_sym_debug(interns, fn_body.signature.result);
            eprintln!(
                "[box_sym] fallback (marshal_semantic): item={:?} semantic={:?} args=[{}] ret={ret}",
                fn_body.item,
                fn_body.semantic,
                args.join(", "),
            );
        }
        return true;
    }
    for (block_idx, block) in fn_body.blocks.iter().enumerate() {
        let Terminator::Call(call) = &block.terminator else {
            continue;
        };
        if crate::link::emit::host_call_may_expose_box_sym(interns, call) {
            if box_sym_debug_enabled() {
                eprintln!(
                    "[box_sym] fallback (body_host_call): item={:?} semantic={:?} block={block_idx}",
                    fn_body.item, fn_body.semantic,
                );
            }
            return true;
        }
    }
    false
}
