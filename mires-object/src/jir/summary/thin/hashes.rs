//! Canonical per-item type-closure and origin-table hashing for [`super::ThinSummary`].
//!
//! All digests resolve CGU-local [`StrId`], [`SigId`], and [`SourceFactId`] indices to their
//! canonical contents so identical items compiled into different codegen units produce identical
//! hashes regardless of S1 intern numbering or S4 origin byte offsets.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::hash::{Hash128, Hasher128};
use crate::jir::interns::{Interns, SigId, StrId};
use crate::jir::origin::{OriginKind, OriginTable, SourceFact, SourceFactId};
use crate::jir::semantic::{
    AggregateKind, AssertMessage, Body, BodySemantic, Call, Callee, ConstTree, Constant,
    DefinitionId, DirectItemRef, GlobalReference, ItemId, Operand, OperandKind, Place, Projection,
    Rvalue, StatementKind, Terminator, TypeId,
};
use crate::jir::types::{
    AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, ExportFieldDefault,
    ExportFieldPolicy, ExportSchema, FieldDescriptor, FieldKey, FloatWidth, HeapAllocator,
    IntFacts, IntWidth, IteratorIdentity, JsFacts, JsShape, LayoutFacts, LayoutShape, Niche,
    NominalAbi, PinnedBoundary, PointerForm, SavedLocal, SigAbi, SigDescriptor, StructBoundaryKind,
    StructCandidate, StructMeta, TransparentField, TypeDescriptor, TypeKind, VariantDescriptor,
    WellKnownAdt, WireEnumRepr,
};

/// Per-`TypeId` memoized shallow descriptor digest and direct child `TypeId`s shared across items
/// within a single CGU [`crate::object::Writer`].
pub type TypeDescHashCache = BTreeMap<TypeId, (Hash128, Vec<TypeId>)>;

const TYPES_CLOSURE_DOMAIN: &[u8] = b"mires.jir.types_closure.v1\0";
const TYPE_DESC_DOMAIN: &[u8] = b"mires.jir.type_desc.v1\0";
const ORIGIN_LOCALS_DOMAIN: &[u8] = b"mires.jir.origin_locals.v1\0";
const ORIGIN_FULL_DOMAIN: &[u8] = b"mires.jir.origin_full.v1\0";

/// Computes the canonical digest of the transitive closure of `TypeDescriptor` + `ExportSchema` +
/// `SigDescriptor` reachable from `body`, memoizing per-`TypeId` shallow hashes in `cache`.
///
/// Guaranteed non-zero (`!= Hash128::default()`) so callers can distinguish populated summaries
/// from synthetic test placeholders.
pub(super) fn compute_types_hash(
    body: &Body,
    interns: &Interns,
    cache: &mut TypeDescHashCache,
) -> Hash128 {
    let mut visited = BTreeSet::new();
    let mut worklist = Vec::new();
    collect_body_root_types(body, &mut visited, &mut worklist);

    while let Some(ty) = worklist.pop() {
        let children = ensure_cached_type_desc(ty, interns, cache);
        for child in children {
            if visited.insert(child) {
                worklist.push(child);
            }
        }
    }

    let mut hasher = Hasher128::new();
    hasher.write(TYPES_CLOSURE_DOMAIN);
    hasher.write(&(visited.len() as u64).to_le_bytes());
    for ty in visited {
        hasher.write(&ty.0.to_le_bytes());
        let &(shallow, _) = cache
            .get(&ty)
            .expect("invariant: every visited TypeId is populated in cache");
        hasher.write(&shallow.to_bytes());
    }
    let digest = hasher.finish();
    if digest == Hash128::default() {
        Hash128 { lo: 1, hi: 0 }
    } else {
        digest
    }
}

/// Computes the canonical digest of `OriginTable::locals` (resolved `StrId` strings, zero CGU
/// indices). Returns `Hash128::default()` when no `OriginTable` is supplied.
pub(super) fn compute_origin_locals_hash(
    origins: Option<&OriginTable>,
    interns: &Interns,
) -> Hash128 {
    let Some(origins) = origins else {
        return Hash128::default();
    };
    let mut hasher = Hasher128::new();
    hasher.write(ORIGIN_LOCALS_DOMAIN);
    hasher.write(&(origins.locals.len() as u64).to_le_bytes());
    for &oid in &origins.locals {
        match origins.origin(oid) {
            Some(origin) => {
                hasher.write(&[1]);
                hash_opt_resolved_str(&mut hasher, origin.local_name, interns);
            }
            None => hasher.write(&[0]),
        }
    }
    hasher.finish()
}

/// Computes the canonical digest of the full [`OriginTable`] (resolved `StrId` strings +
/// `SourceFact` file/line/col, zero CGU indices or S4 byte offsets). Returns `Hash128::default()`
/// when no `OriginTable` is supplied.
pub fn compute_origin_full_hash(origins: Option<&OriginTable>, interns: &Interns) -> Hash128 {
    let Some(origins) = origins else {
        return Hash128::default();
    };
    let mut hasher = Hasher128::new();
    hasher.write(ORIGIN_FULL_DOMAIN);
    hash_resolved_str(&mut hasher, origins.item_path, interns);
    hash_opt_resolved_source_fact(&mut hasher, origins.root, interns);

    hasher.write(&(origins.origins.len() as u64).to_le_bytes());
    for origin in &origins.origins {
        match origin.kind {
            OriginKind::Statement => hasher.write(&[0]),
            OriginKind::Terminator => hasher.write(&[1]),
            OriginKind::Local => hasher.write(&[2]),
            OriginKind::Argument => hasher.write(&[3]),
            OriginKind::Constant => hasher.write(&[4]),
            OriginKind::Generated(id) => {
                hasher.write(&[5]);
                hash_resolved_str(&mut hasher, id, interns);
            }
        }
        hash_opt_resolved_source_fact(&mut hasher, origin.source, interns);
        hash_opt_resolved_str(&mut hasher, origin.local_name, interns);
        hasher.write(&(origin.inline_stack.len() as u64).to_le_bytes());
        for &inline_oid in &origin.inline_stack {
            hasher.write(&inline_oid.0.to_le_bytes());
        }
    }

    hasher.write(&(origins.statements.len() as u64).to_le_bytes());
    for &oid in &origins.statements {
        hasher.write(&oid.0.to_le_bytes());
    }
    hasher.write(&(origins.terminators.len() as u64).to_le_bytes());
    for &oid in &origins.terminators {
        hasher.write(&oid.0.to_le_bytes());
    }
    hasher.write(&(origins.locals.len() as u64).to_le_bytes());
    for &oid in &origins.locals {
        hasher.write(&oid.0.to_le_bytes());
    }

    hasher.finish()
}

// -------------------------------------------------------------------------------------------
// Body root TypeId collection
// -------------------------------------------------------------------------------------------

fn push_root_ty(ty: TypeId, visited: &mut BTreeSet<TypeId>, worklist: &mut Vec<TypeId>) {
    if visited.insert(ty) {
        worklist.push(ty);
    }
}

fn collect_body_root_types(
    body: &Body,
    visited: &mut BTreeSet<TypeId>,
    worklist: &mut Vec<TypeId>,
) {
    match body {
        Body::Function(func) => {
            push_root_ty(func.signature.result, visited, worklist);
            for &arg_ty in &func.signature.arguments {
                push_root_ty(arg_ty, visited, worklist);
            }
            if let BodySemantic::DropGlue { ty, .. } = func.semantic {
                push_root_ty(ty, visited, worklist);
            }
            for local in &func.locals {
                push_root_ty(local.ty, visited, worklist);
            }
            for block in &func.blocks {
                for stmt in &block.statements {
                    collect_stmt_types(&stmt.kind, visited, worklist);
                }
                collect_term_types(&block.terminator, visited, worklist);
            }
        }
        Body::Static(static_body) => {
            push_root_ty(static_body.ty, visited, worklist);
            collect_const_tree_types(&static_body.init, visited, worklist);
        }
        Body::Vtable(vtable) => {
            push_root_ty(vtable.concrete, visited, worklist);
        }
    }
}

fn collect_stmt_types(
    stmt: &StatementKind,
    visited: &mut BTreeSet<TypeId>,
    worklist: &mut Vec<TypeId>,
) {
    match stmt {
        StatementKind::Assign { destination, value } => {
            collect_place_types(destination, visited, worklist);
            collect_rvalue_types(value, visited, worklist);
        }
        StatementKind::SetDiscriminant { place, .. } => {
            collect_place_types(place, visited, worklist);
        }
        StatementKind::Assume(op) => collect_operand_types(op, visited, worklist),
        StatementKind::CopyNonOverlapping {
            source,
            destination,
            count,
        } => {
            collect_operand_types(source, visited, worklist);
            collect_operand_types(destination, visited, worklist);
            collect_operand_types(count, visited, worklist);
        }
        StatementKind::StorageLive(_) | StatementKind::StorageDead(_) | StatementKind::Nop => {}
    }
}

fn collect_rvalue_types(
    rvalue: &Rvalue,
    visited: &mut BTreeSet<TypeId>,
    worklist: &mut Vec<TypeId>,
) {
    match rvalue {
        Rvalue::Use(op)
        | Rvalue::Repeat { value: op, .. }
        | Rvalue::Unary { value: op, .. }
        | Rvalue::WrapUnsafeBinder(op) => collect_operand_types(op, visited, worklist),
        Rvalue::Reference { place, .. }
        | Rvalue::Reborrow { place, .. }
        | Rvalue::RawPointer { place, .. }
        | Rvalue::Discriminant(place)
        | Rvalue::CopyForDeref(place) => collect_place_types(place, visited, worklist),
        Rvalue::Cast { value, result, .. } => {
            push_root_ty(*result, visited, worklist);
            collect_operand_types(value, visited, worklist);
        }
        Rvalue::Binary { left, right, .. } => {
            collect_operand_types(left, visited, worklist);
            collect_operand_types(right, visited, worklist);
        }
        Rvalue::Aggregate {
            kind,
            result,
            operands,
        } => {
            push_root_ty(*result, visited, worklist);
            match *kind {
                AggregateKind::Array(ty) | AggregateKind::RawPointer { pointee: ty, .. } => {
                    push_root_ty(ty, visited, worklist);
                }
                AggregateKind::Tuple
                | AggregateKind::Adt { .. }
                | AggregateKind::Closure(_)
                | AggregateKind::Coroutine(_)
                | AggregateKind::CoroutineClosure(_) => {}
            }
            for op in operands {
                collect_operand_types(op, visited, worklist);
            }
        }
    }
}

fn collect_place_types(place: &Place, visited: &mut BTreeSet<TypeId>, worklist: &mut Vec<TypeId>) {
    push_root_ty(place.ty, visited, worklist);
    for proj in &place.projection {
        match *proj {
            Projection::Field { ty, .. }
            | Projection::OpaqueCast(ty)
            | Projection::UnwrapUnsafeBinder(ty) => push_root_ty(ty, visited, worklist),
            Projection::Deref
            | Projection::Index(_)
            | Projection::ConstantIndex { .. }
            | Projection::Subslice { .. }
            | Projection::Downcast { .. } => {}
        }
    }
}

fn collect_operand_types(op: &Operand, visited: &mut BTreeSet<TypeId>, worklist: &mut Vec<TypeId>) {
    push_root_ty(op.ty, visited, worklist);
    match &op.kind {
        OperandKind::Copy(place) | OperandKind::Move(place) => {
            collect_place_types(place, visited, worklist);
        }
        OperandKind::Constant(constant) => match constant {
            Constant::Pointer {
                target: GlobalReference::Type(ty),
                ..
            } => push_root_ty(*ty, visited, worklist),
            Constant::Memory(tree) => collect_const_tree_types(tree, visited, worklist),
            Constant::Pointer { .. }
            | Constant::ZeroSized
            | Constant::Scalar { .. }
            | Constant::String(_) => {}
        },
        OperandKind::RuntimeCheck(_) => {}
    }
}

fn collect_const_tree_types(
    root: &ConstTree,
    visited: &mut BTreeSet<TypeId>,
    worklist: &mut Vec<TypeId>,
) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Dyn { data, concrete, .. } => {
                push_root_ty(*concrete, visited, worklist);
                stack.push(data);
            }
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                ..
            } => push_root_ty(*ty, visited, worklist),
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Aggregate(items)
            | ConstTree::Variant { fields: items, .. }
            | ConstTree::Slice(items)
            | ConstTree::ConstSlot {
                elements: items, ..
            } => stack.extend(items.iter()),
            ConstTree::Global { .. }
            | ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. } => {}
        }
    }
}

fn collect_term_types(
    term: &Terminator,
    visited: &mut BTreeSet<TypeId>,
    worklist: &mut Vec<TypeId>,
) {
    match term {
        Terminator::Switch { discriminant, .. } => {
            collect_operand_types(discriminant, visited, worklist);
        }
        Terminator::Call(call) => collect_call_types(call, visited, worklist),
        Terminator::Drop { place, .. } => collect_place_types(place, visited, worklist),
        Terminator::Assert {
            condition, message, ..
        } => {
            collect_operand_types(condition, visited, worklist);
            collect_assert_message_types(message, visited, worklist);
        }
        Terminator::Goto(_)
        | Terminator::Return
        | Terminator::Unreachable
        | Terminator::UnwindResume
        | Terminator::UnwindTerminate(_)
        | Terminator::FalseEdge { .. }
        | Terminator::FalseUnwind { .. } => {}
    }
}

fn collect_call_types(call: &Call, visited: &mut BTreeSet<TypeId>, worklist: &mut Vec<TypeId>) {
    collect_place_types(&call.destination, visited, worklist);
    for arg in &call.arguments {
        collect_operand_types(arg, visited, worklist);
    }
    match &call.callee {
        Callee::Indirect {
            function,
            signature,
        } => {
            collect_operand_types(function, visited, worklist);
            push_root_ty(*signature, visited, worklist);
        }
        Callee::Intrinsic { types, .. } => {
            for &ty in types {
                push_root_ty(ty, visited, worklist);
            }
        }
        Callee::Virtual { receiver, .. } => push_root_ty(*receiver, visited, worklist),
        Callee::Direct(_) | Callee::Foreign { .. } | Callee::Runtime { .. } | Callee::Nop => {}
    }
}

fn collect_assert_message_types(
    message: &AssertMessage,
    visited: &mut BTreeSet<TypeId>,
    worklist: &mut Vec<TypeId>,
) {
    message.for_each_operand(|op| collect_operand_types(op, visited, worklist));
}

// -------------------------------------------------------------------------------------------
// Shallow per-TypeId descriptor + ExportSchema + SigDescriptor canonical hashing
// -------------------------------------------------------------------------------------------

fn ensure_cached_type_desc(
    ty: TypeId,
    interns: &Interns,
    cache: &mut TypeDescHashCache,
) -> Vec<TypeId> {
    if let Some((_, children)) = cache.get(&ty) {
        return children.clone();
    }
    let (shallow, children) = compute_shallow_type_desc(ty, interns);
    cache.insert(ty, (shallow, children.clone()));
    children
}

fn compute_shallow_type_desc(ty: TypeId, interns: &Interns) -> (Hash128, Vec<TypeId>) {
    let mut hasher = Hasher128::new();
    let mut children = Vec::new();
    hasher.write(TYPE_DESC_DOMAIN);
    hasher.write(&ty.0.to_le_bytes());

    match interns.types.get(ty) {
        Some(desc) => {
            hasher.write(&[1]);
            hash_type_descriptor(&mut hasher, desc, interns, &mut children);
        }
        None => hasher.write(&[0]),
    }

    match interns.export_schemas.get(&ty) {
        Some(schema) => {
            hasher.write(&[1]);
            hash_export_schema(&mut hasher, schema, interns);
        }
        None => hasher.write(&[0]),
    }

    children.sort_unstable();
    children.dedup();
    (hasher.finish(), children)
}

fn hash_type_descriptor(
    hasher: &mut Hasher128,
    desc: &TypeDescriptor,
    interns: &Interns,
    children: &mut Vec<TypeId>,
) {
    hasher.write(&desc.id.0.to_le_bytes());
    hash_opt_resolved_str(hasher, desc.name, interns);
    hash_type_kind(hasher, &desc.kind, interns, children);
    hash_layout_facts(hasher, desc.layout);
    hash_js_facts(hasher, &desc.js, interns, children);
}

fn hash_type_kind(
    hasher: &mut Hasher128,
    kind: &TypeKind,
    interns: &Interns,
    children: &mut Vec<TypeId>,
) {
    match kind {
        TypeKind::Bool => hasher.write(&[0]),
        TypeKind::Char => hasher.write(&[1]),
        TypeKind::Integer { signed, width } => {
            hasher.write(&[2, u8::from(*signed), int_width_tag(*width)]);
        }
        TypeKind::Float(width) => hasher.write(&[3, float_width_tag(*width)]),
        TypeKind::Str => hasher.write(&[4]),
        TypeKind::Never => hasher.write(&[5]),
        TypeKind::Tuple(elems) => {
            hasher.write(&[6]);
            hash_type_id_slice(hasher, elems, children);
        }
        TypeKind::Array { element, length } => {
            hasher.write(&[7]);
            push_and_hash_ty(hasher, *element, children);
            hasher.write(&length.to_le_bytes());
        }
        TypeKind::Slice(element) => {
            hasher.write(&[8]);
            push_and_hash_ty(hasher, *element, children);
        }
        TypeKind::Reference { pointee, mutable } => {
            hasher.write(&[9, u8::from(*mutable)]);
            push_and_hash_ty(hasher, *pointee, children);
        }
        TypeKind::RawPointer { pointee, mutable } => {
            hasher.write(&[10, u8::from(*mutable)]);
            push_and_hash_ty(hasher, *pointee, children);
        }
        TypeKind::Adt {
            def,
            args,
            abi,
            boundary,
            kind,
        } => {
            hasher.write(&[11]);
            hash_def_id(hasher, *def);
            hash_type_id_slice(hasher, args, children);
            hasher.write(&[nominal_abi_tag(*abi), pinned_boundary_tag(*boundary)]);
            hash_adt_kind(hasher, kind, interns, children);
        }
        TypeKind::Pattern(inner) => {
            hasher.write(&[12]);
            push_and_hash_ty(hasher, *inner, children);
        }
        TypeKind::Opaque => hasher.write(&[13]),
        TypeKind::FnDef { def, sig, instance } => {
            hasher.write(&[14]);
            hash_def_id(hasher, *def);
            hash_resolved_sig(hasher, *sig, interns, children);
            hash_opt_direct_item(hasher, *instance, interns);
        }
        TypeKind::FnPtr { sig } => {
            hasher.write(&[15]);
            hash_resolved_sig(hasher, *sig, interns, children);
        }
        TypeKind::Dynamic { principal, auto } => {
            hasher.write(&[16]);
            match principal {
                Some(key) => {
                    hasher.write(&[1]);
                    hash_def_id(hasher, key.def);
                    hasher.write(&key.args_hash.to_le_bytes());
                }
                None => hasher.write(&[0]),
            }
            hasher.write(&(auto.len() as u64).to_le_bytes());
            for &def in auto {
                hash_def_id(hasher, def);
            }
        }
        TypeKind::Closure {
            def,
            upvars,
            fn_pointer_shim,
        } => {
            hasher.write(&[17]);
            hash_def_id(hasher, *def);
            hash_type_id_slice(hasher, upvars, children);
            hash_opt_direct_item(hasher, *fn_pointer_shim, interns);
        }
        TypeKind::Coroutine(coro) => {
            hasher.write(&[18]);
            hash_def_id(hasher, coro.def);
            hash_type_id_slice(hasher, &coro.upvars, children);
            hasher.write(&(coro.saved_locals.len() as u64).to_le_bytes());
            for &SavedLocal { key, ty } in &coro.saved_locals {
                hash_resolved_str(hasher, key, interns);
                push_and_hash_ty(hasher, ty, children);
            }
            hasher.write(&(coro.states.len() as u64).to_le_bytes());
            for state in &coro.states {
                hasher.write(&(state.len() as u64).to_le_bytes());
                for &saved_id in state {
                    hasher.write(&saved_id.0.to_le_bytes());
                }
            }
        }
        TypeKind::CoroutineClosure { def, upvars } => {
            hasher.write(&[19]);
            hash_def_id(hasher, *def);
            hash_type_id_slice(hasher, upvars, children);
        }
        TypeKind::Foreign(def) => {
            hasher.write(&[20]);
            hash_def_id(hasher, *def);
        }
    }
}

fn hash_adt_kind(
    hasher: &mut Hasher128,
    kind: &AdtKind,
    interns: &Interns,
    children: &mut Vec<TypeId>,
) {
    match kind {
        AdtKind::Struct { name, fields, meta } => {
            hasher.write(&[0]);
            hash_resolved_str(hasher, *name, interns);
            hash_fields(hasher, fields.as_slice(), interns, children);
            hash_struct_meta(hasher, *meta);
        }
        AdtKind::Union {
            name,
            fields,
            opaque,
        } => {
            hasher.write(&[1, u8::from(*opaque)]);
            hash_resolved_str(hasher, *name, interns);
            hash_fields(hasher, fields.as_slice(), interns, children);
        }
        AdtKind::Enum {
            variants,
            tag_layout,
            result_ok_variant,
            tag_key,
            meta,
        } => {
            hasher.write(&[2]);
            hasher.write(&(variants.len() as u64).to_le_bytes());
            for variant in variants {
                hash_variant_descriptor(hasher, variant, interns, children);
            }
            hash_enum_tag_layout(hasher, tag_layout);
            match result_ok_variant {
                Some(idx) => {
                    hasher.write(&[1]);
                    hasher.write(&idx.0.to_le_bytes());
                }
                None => hasher.write(&[0]),
            }
            hash_opt_resolved_str(hasher, *tag_key, interns);
            hash_enum_meta(hasher, *meta);
        }
        AdtKind::Opaque => hasher.write(&[3]),
    }
}

fn hash_variant_descriptor(
    hasher: &mut Hasher128,
    variant: &VariantDescriptor,
    interns: &Interns,
    children: &mut Vec<TypeId>,
) {
    hash_resolved_str(hasher, variant.name, interns);
    hash_fields(hasher, variant.fields.as_slice(), interns, children);
    hasher.write(&variant.logical_discr.to_le_bytes());
}

fn hash_enum_tag_layout(hasher: &mut Hasher128, layout: &EnumTagLayout) {
    match layout {
        EnumTagLayout::None => hasher.write(&[0]),
        EnumTagLayout::Direct(width) => hasher.write(&[1, int_width_tag(*width)]),
        EnumTagLayout::Niche(Niche {
            untagged_variant,
            niche_field,
            niche_start,
            valid_range,
        }) => {
            hasher.write(&[2]);
            hasher.write(&untagged_variant.0.to_le_bytes());
            hasher.write(&(niche_field.len() as u64).to_le_bytes());
            for &field in niche_field {
                hasher.write(&field.0.to_le_bytes());
            }
            hasher.write(&niche_start.to_le_bytes());
            hasher.write(&valid_range.0.to_le_bytes());
            hasher.write(&valid_range.1.to_le_bytes());
        }
    }
}

fn hash_fields(
    hasher: &mut Hasher128,
    fields: &[FieldDescriptor],
    interns: &Interns,
    children: &mut Vec<TypeId>,
) {
    hasher.write(&(fields.len() as u64).to_le_bytes());
    for field in fields {
        match field.key {
            FieldKey::Name(id) => {
                hasher.write(&[0]);
                hash_resolved_str(hasher, id, interns);
            }
            FieldKey::Index(idx) => {
                hasher.write(&[1]);
                hasher.write(&idx.to_le_bytes());
            }
            FieldKey::Transparent => hasher.write(&[2]),
        }
        push_and_hash_ty(hasher, field.ty, children);
        hasher.write(&field.offset.to_le_bytes());
    }
}

fn hash_layout_facts(hasher: &mut Hasher128, layout: LayoutFacts) {
    match layout.shape {
        LayoutShape::Sized { size, align } => {
            hasher.write(&[0]);
            hasher.write(&size.to_le_bytes());
            hasher.write(&align.get().to_le_bytes());
        }
        LayoutShape::Unsized { prefix_size, align } => {
            hasher.write(&[1]);
            hasher.write(&prefix_size.to_le_bytes());
            hasher.write(&align.get().to_le_bytes());
        }
        LayoutShape::Unknown { sized } => {
            hasher.write(&[2, u8::from(sized)]);
        }
    }
    let drop_tag = match layout.drop {
        DropKind::None => 0,
        DropKind::Structural => 1,
        DropKind::Own => 2,
    };
    hasher.write(&[drop_tag]);
}

fn hash_js_facts(
    hasher: &mut Hasher128,
    js: &JsFacts,
    interns: &Interns,
    children: &mut Vec<TypeId>,
) {
    hasher.write(&[
        u8::from(js.is_indirect),
        u8::from(js.needs_clone),
        u8::from(js.crosses_transparent_union),
        u8::from(js.byte_element),
        u8::from(js.is_freeze),
    ]);
    match js.transparent {
        Some(TransparentField { field, ty }) => {
            hasher.write(&[1]);
            hasher.write(&field.0.to_le_bytes());
            push_and_hash_ty(hasher, ty, children);
        }
        None => hasher.write(&[0]),
    }
    push_and_hash_ty(hasher, js.peeled, children);
    match &js.shape {
        JsShape::Plain => hasher.write(&[0]),
        JsShape::Int(IntFacts { signed, width }) => {
            hasher.write(&[1, u8::from(*signed), int_width_tag(*width)]);
        }
        JsShape::Pointer(form) => hasher.write(&[2, pointer_form_tag(*form)]),
        JsShape::Enum(repr) => {
            hasher.write(&[3]);
            match *repr {
                WireEnumRepr::Number { width, signed } => {
                    hasher.write(&[0, int_width_tag(width), u8::from(signed)]);
                }
                WireEnumRepr::Tag { fieldless } => {
                    hasher.write(&[1, u8::from(fieldless)]);
                }
                WireEnumRepr::State => hasher.write(&[2]),
            }
        }
        JsShape::UnsizedTail(TransparentField { field, ty }) => {
            hasher.write(&[4]);
            hasher.write(&field.0.to_le_bytes());
            push_and_hash_ty(hasher, *ty, children);
        }
        JsShape::PositionalFields(fields) => {
            hasher.write(&[5]);
            hash_fields(hasher, fields.as_slice(), interns, children);
        }
        JsShape::Coroutine { upvar_fields } => {
            hasher.write(&[6]);
            hash_fields(hasher, upvar_fields.as_slice(), interns, children);
        }
    }
}

fn hash_export_schema(hasher: &mut Hasher128, schema: &ExportSchema, interns: &Interns) {
    let variant_names = schema.variant_names();
    hasher.write(&(variant_names.len() as u64).to_le_bytes());
    for &(v_idx, name) in variant_names {
        hasher.write(&v_idx.0.to_le_bytes());
        hash_resolved_str(hasher, name, interns);
    }
    let fields = schema.fields();
    hasher.write(&(fields.len() as u64).to_le_bytes());
    for &(v_idx, f_idx, policy) in fields {
        hasher.write(&v_idx.0.to_le_bytes());
        hasher.write(&f_idx.0.to_le_bytes());
        match policy {
            ExportFieldPolicy::Omit { default_fn } => {
                hasher.write(&[0]);
                hash_opt_direct_item(hasher, default_fn, interns);
            }
            ExportFieldPolicy::Wire {
                rename,
                default,
                skip_if_none,
            } => {
                hasher.write(&[1, u8::from(skip_if_none)]);
                hash_opt_resolved_str(hasher, rename, interns);
                match default {
                    ExportFieldDefault::Required => hasher.write(&[0]),
                    ExportFieldDefault::Default(default_fn) => {
                        hasher.write(&[1]);
                        hash_opt_direct_item(hasher, default_fn, interns);
                    }
                }
            }
        }
    }
}

fn hash_resolved_sig(
    hasher: &mut Hasher128,
    sig: SigId,
    interns: &Interns,
    children: &mut Vec<TypeId>,
) {
    match interns.sigs.get(sig) {
        Some(SigDescriptor {
            inputs,
            output,
            abi,
            track_caller,
            unwind,
        }) => {
            hasher.write(&[1]);
            hash_type_id_slice(hasher, inputs, children);
            push_and_hash_ty(hasher, *output, children);
            match *abi {
                SigAbi::Rust => hasher.write(&[0]),
                SigAbi::RustCall { spread_arity } => {
                    hasher.write(&[1]);
                    match spread_arity {
                        Some(arity) => {
                            hasher.write(&[1]);
                            hasher.write(&arity.to_le_bytes());
                        }
                        None => hasher.write(&[0]),
                    }
                }
                SigAbi::C => hasher.write(&[2]),
                SigAbi::Other(id) => {
                    hasher.write(&[3]);
                    hash_resolved_str(hasher, id, interns);
                }
            }
            hasher.write(&[u8::from(*track_caller), u8::from(*unwind)]);
        }
        None => hasher.write(&[0]),
    }
}

fn hash_struct_meta(hasher: &mut Hasher128, meta: StructMeta) {
    let (cand_tag, cand_alloc) = match meta.candidate {
        StructCandidate::None => (0u8, None),
        StructCandidate::Box(a) => (1, Some(a)),
        StructCandidate::Vec(a) => (2, Some(a)),
        StructCandidate::String => (3, None),
        StructCandidate::BTreeMap(a) => (4, Some(a)),
        StructCandidate::Rc(a) => (5, Some(a)),
        StructCandidate::Arc(a) => (6, Some(a)),
        StructCandidate::RefCell => (7, None),
        StructCandidate::RefCellRef => (8, None),
        StructCandidate::RefCellRefMut => (9, None),
        StructCandidate::Mutex => (10, None),
        StructCandidate::MutexGuard => (11, None),
        StructCandidate::RwLock => (12, None),
        StructCandidate::RwLockReadGuard => (13, None),
        StructCandidate::RwLockWriteGuard => (14, None),
    };
    let iter_tag = match meta.iterator {
        IteratorIdentity::None => 0u8,
        IteratorIdentity::Slice => 1,
        IteratorIdentity::Enumerate => 2,
        IteratorIdentity::Take => 3,
        IteratorIdentity::Skip => 4,
        IteratorIdentity::SliceMut => 5,
    };
    let (bnd_tag, bnd_alloc) = match meta.boundary_kind {
        StructBoundaryKind::None => (0u8, None),
        StructBoundaryKind::String => (1, None),
        StructBoundaryKind::Vec(a) => (2, Some(a)),
        StructBoundaryKind::Box(a) => (3, Some(a)),
        StructBoundaryKind::StdHashMap => (4, None),
        StructBoundaryKind::HostHashMap => (5, None),
        StructBoundaryKind::BTreeMap(a) => (6, Some(a)),
        StructBoundaryKind::StdHashSet => (7, None),
        StructBoundaryKind::HostHashSet => (8, None),
        StructBoundaryKind::BTreeSet => (9, None),
        StructBoundaryKind::JsMapEntries => (10, None),
        StructBoundaryKind::JsBTreeMapEntries => (11, None),
        StructBoundaryKind::JsSetEntries => (12, None),
        StructBoundaryKind::JsBTreeSetEntries => (13, None),
        StructBoundaryKind::HostAny => (14, None),
        StructBoundaryKind::JsString => (15, None),
        StructBoundaryKind::JsArray => (16, None),
        StructBoundaryKind::JsUint8Array => (17, None),
        StructBoundaryKind::JsFn => (18, None),
        StructBoundaryKind::Promise => (19, None),
        StructBoundaryKind::TypedPromise => (20, None),
        StructBoundaryKind::Opaque => (21, None),
        StructBoundaryKind::JsObject => (22, None),
        StructBoundaryKind::HostBox => (23, None),
        StructBoundaryKind::DisposableCallback => (24, None),
        StructBoundaryKind::JsCallback => (25, None),
    };
    let wk_tag = match meta.well_known {
        None => 0u8,
        Some(WellKnownAdt::PanicInfo) => 1,
        Some(WellKnownAdt::TwoWaySearcher) => 2,
        Some(WellKnownAdt::RawVec) => 3,
        Some(WellKnownAdt::RawVecInner) => 4,
    };
    hasher.write(&[
        cand_tag,
        opt_heap_allocator_tag(cand_alloc),
        iter_tag,
        bnd_tag,
        opt_heap_allocator_tag(bnd_alloc),
        wk_tag,
    ]);
}

fn hash_enum_meta(hasher: &mut Hasher128, meta: EnumMeta) {
    let bnd_tag = match meta.boundary_kind {
        EnumBoundaryKind::None => 0u8,
        EnumBoundaryKind::Option => 1,
        EnumBoundaryKind::Result => 2,
        EnumBoundaryKind::Opaque => 3,
    };
    hasher.write(&[u8::from(meta.structural_eq), bnd_tag]);
}

fn hash_resolved_str(hasher: &mut Hasher128, id: StrId, interns: &Interns) {
    match interns.str(id) {
        Some(s) => {
            hasher.write(&[1]);
            hasher.write(&(s.len() as u64).to_le_bytes());
            hasher.write(s.as_bytes());
        }
        None => hasher.write(&[0]),
    }
}

fn hash_opt_resolved_str(hasher: &mut Hasher128, id: Option<StrId>, interns: &Interns) {
    match id {
        Some(id) => {
            hasher.write(&[1]);
            hash_resolved_str(hasher, id, interns);
        }
        None => hasher.write(&[0]),
    }
}

fn hash_opt_resolved_source_fact(
    hasher: &mut Hasher128,
    id: Option<SourceFactId>,
    interns: &Interns,
) {
    match id {
        Some(fact_id) => {
            hasher.write(&[1]);
            match interns.source_fact(fact_id) {
                Some(&SourceFact { file, line, col }) => {
                    hasher.write(&[1]);
                    hash_resolved_str(hasher, file, interns);
                    hasher.write(&line.to_le_bytes());
                    hasher.write(&col.to_le_bytes());
                }
                None => hasher.write(&[0]),
            }
        }
        None => hasher.write(&[0]),
    }
}

fn hash_def_id(hasher: &mut Hasher128, def: DefinitionId) {
    hasher.write(&def.crate_id.to_le_bytes());
    hasher.write(&def.local_hash.to_le_bytes());
}

fn hash_item_id(hasher: &mut Hasher128, item: ItemId) {
    hash_def_id(hasher, item.definition);
    hasher.write(&item.instantiation.to_le_bytes());
}

fn hash_opt_direct_item(hasher: &mut Hasher128, item: Option<DirectItemRef>, interns: &Interns) {
    match item {
        Some(DirectItemRef { item, link_name }) => {
            hasher.write(&[1]);
            hash_item_id(hasher, item);
            hash_resolved_str(hasher, link_name, interns);
        }
        None => hasher.write(&[0]),
    }
}

fn push_and_hash_ty(hasher: &mut Hasher128, ty: TypeId, children: &mut Vec<TypeId>) {
    hasher.write(&ty.0.to_le_bytes());
    children.push(ty);
}

fn hash_type_id_slice(hasher: &mut Hasher128, types: &[TypeId], children: &mut Vec<TypeId>) {
    hasher.write(&(types.len() as u64).to_le_bytes());
    for &ty in types {
        push_and_hash_ty(hasher, ty, children);
    }
}

const fn int_width_tag(w: IntWidth) -> u8 {
    match w {
        IntWidth::W8 => 0,
        IntWidth::W16 => 1,
        IntWidth::W32 => 2,
        IntWidth::W64 => 3,
        IntWidth::W128 => 4,
    }
}

const fn float_width_tag(w: FloatWidth) -> u8 {
    match w {
        FloatWidth::F16 => 0,
        FloatWidth::F32 => 1,
        FloatWidth::F64 => 2,
        FloatWidth::F128 => 3,
    }
}

const fn nominal_abi_tag(abi: NominalAbi) -> u8 {
    match abi {
        NominalAbi::Rust => 0,
        NominalAbi::C => 1,
        NominalAbi::Transparent => 2,
    }
}

const fn pinned_boundary_tag(b: PinnedBoundary) -> u8 {
    match b {
        PinnedBoundary::None => 0,
        PinnedBoundary::Host => 1,
    }
}

const fn pointer_form_tag(p: PointerForm) -> u8 {
    match p {
        PointerForm::Thin => 0,
        PointerForm::Slot => 1,
        PointerForm::FatSlice => 2,
        PointerForm::FatDyn => 3,
        PointerForm::FatTail => 4,
        PointerForm::Str => 5,
    }
}

const fn opt_heap_allocator_tag(alloc: Option<HeapAllocator>) -> u8 {
    match alloc {
        None => 0,
        Some(HeapAllocator::Global) => 1,
        Some(HeapAllocator::Custom) => 2,
        Some(HeapAllocator::Unknown) => 3,
    }
}
