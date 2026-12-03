//! Link-time signed-`Int32` Smi `u32` struct-field scanning and selection.
//!
//! Identifies internal multi-field structs whose plain `u32` fields store high-bit constants
//! (`>= 0x8000_0000`, e.g. `u32::MAX` sentinel indices) and never escape through references,
//! raw pointers, statics, non-trivial transmutes/casts, or JS/host boundaries. Storing those
//! fields as signed `Int32` (`-2^31..=2^31-1`) keeps them as V8 Smis instead of boxing `u32::MAX`
//! into a `HeapNumber` `Double` field.

use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{
    Call, Callee, CastKind, ConstTree, Constant, Local, LocalId, Operand, OperandKind, Place,
    Projection, TypeId,
};
use rcgjs_object::jir::types::{
    EnumRepr, FieldKey, NominalAbi, NominalForm, PinnedBoundary, RepresentationCandidate,
    TypeDescriptor, TypeKind, TypeTable,
};

use super::enum_repr::{lookup_desc, peel_global, walk_type_id};

/// Mutable scan state accumulated across live MIR items for `smi_u32_fields` selection.
#[derive(Default)]
pub(crate) struct SmiScanState {
    bad_structs: BTreeSet<TypeId>,
    bad_fields: BTreeSet<(TypeId, u32)>,
    high_bit_structs: BTreeSet<TypeId>,
    visited_bad: BTreeSet<TypeId>,
    /// Pointer+length identity of the currently scanned function's `locals` slice.
    cur_locals: Option<(usize, usize)>,
    /// Pointer identity of the currently scanned item's `TypeTable`.
    cur_local_table: Option<usize>,
    /// Function-local `u32` locals known to currently hold a high-bit constant (`>= 0x8000_0000`).
    high_bit_locals: BTreeSet<LocalId>,
}

impl SmiScanState {
    fn sync_table(&mut self, local: &TypeTable) {
        let ptr = std::ptr::from_ref(local) as usize;
        if self.cur_local_table != Some(ptr) {
            self.cur_local_table = Some(ptr);
            self.cur_locals = None;
            self.high_bit_locals.clear();
        }
    }

    fn sync_function(&mut self, locals: &[Local], local: &TypeTable) {
        let locals_key = (locals.as_ptr() as usize, locals.len());
        let table_ptr = std::ptr::from_ref(local) as usize;
        if self.cur_locals != Some(locals_key) || self.cur_local_table != Some(table_ptr) {
            self.cur_locals = Some(locals_key);
            self.cur_local_table = Some(table_ptr);
            self.high_bit_locals.clear();
        }
    }

    fn record_const_memory_operand(
        &mut self,
        op: &Operand,
        local: &TypeTable,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        if let OperandKind::Constant(Constant::Memory(tree)) = &op.kind {
            self.walk_const_tree_high_bit(tree, op.ty, local, global_types, 0);
        }
    }

    fn walk_const_tree_high_bit(
        &mut self,
        tree: &ConstTree,
        ty: TypeId,
        local: &TypeTable,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
        depth: u32,
    ) {
        if depth > 32 {
            return;
        }
        let peeled = peel_global(ty, global_types);
        let Some(desc) = lookup_desc(peeled, local, global_types) else {
            return;
        };
        match tree {
            ConstTree::Aggregate(fields) => match &desc.kind {
                TypeKind::Adt {
                    form: NominalForm::Struct,
                    variants,
                    ..
                } => {
                    if let Some(variant) = variants.first() {
                        for (field_tree, field_desc) in fields.iter().zip(&variant.fields) {
                            if matches!(
                                field_tree,
                                ConstTree::Scalar { bits, .. } if is_high_bit_u32_bits(*bits)
                            ) && is_u32_ty(field_desc.ty, local, global_types)
                            {
                                self.high_bit_structs.insert(peeled);
                            }
                            self.walk_const_tree_high_bit(
                                field_tree,
                                field_desc.ty,
                                local,
                                global_types,
                                depth + 1,
                            );
                        }
                    }
                }
                TypeKind::Array { element, .. } => {
                    for elem in fields {
                        self.walk_const_tree_high_bit(
                            elem,
                            *element,
                            local,
                            global_types,
                            depth + 1,
                        );
                    }
                }
                TypeKind::Tuple(elems) => {
                    for (elem, &elem_ty) in fields.iter().zip(elems) {
                        self.walk_const_tree_high_bit(
                            elem,
                            elem_ty,
                            local,
                            global_types,
                            depth + 1,
                        );
                    }
                }
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    for (elem, &upvar_ty) in fields.iter().zip(upvars) {
                        self.walk_const_tree_high_bit(
                            elem,
                            upvar_ty,
                            local,
                            global_types,
                            depth + 1,
                        );
                    }
                }
                _ => {}
            },
            ConstTree::Variant { variant, fields } => {
                if let TypeKind::Adt { variants, .. } = &desc.kind {
                    if let Some(v) = variants.get(*variant as usize) {
                        for (field_tree, field_desc) in fields.iter().zip(&v.fields) {
                            self.walk_const_tree_high_bit(
                                field_tree,
                                field_desc.ty,
                                local,
                                global_types,
                                depth + 1,
                            );
                        }
                    }
                }
            }
            ConstTree::Reference(inner) => {
                if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } =
                    desc.kind
                {
                    self.walk_const_tree_high_bit(inner, pointee, local, global_types, depth + 1);
                }
            }
            ConstTree::Slice(elems) => {
                let elem_ty = match desc.kind {
                    TypeKind::Slice(e) | TypeKind::Array { element: e, .. } => Some(e),
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                        match lookup_desc(peel_global(pointee, global_types), local, global_types)
                            .map(|d| &d.kind)
                        {
                            Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => {
                                Some(*e)
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(elem_ty) = elem_ty {
                    for elem in elems {
                        self.walk_const_tree_high_bit(
                            elem,
                            elem_ty,
                            local,
                            global_types,
                            depth + 1,
                        );
                    }
                }
            }
            ConstTree::Dyn { data, concrete, .. } => {
                self.walk_const_tree_high_bit(data, *concrete, local, global_types, depth + 1);
            }
            _ => {}
        }
    }

    /// Marks every struct reachable from a `Static` item's type as ineligible for Smi storage.
    pub(crate) fn record_static(
        &mut self,
        ty: TypeId,
        interns: &Interns,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        walk_type_id(
            ty,
            interns,
            global_types,
            &mut self.bad_structs,
            &mut self.visited_bad,
        );
    }

    /// Disqualifies structs participating in non-trivial `Transmute` or `PtrToPtr` casts.
    pub(crate) fn record_cast(
        &mut self,
        kind: CastKind,
        op: &Operand,
        result: TypeId,
        local: &TypeTable,
        interns: &Interns,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.sync_table(local);
        self.record_const_memory_operand(op, local, global_types);
        let bad_cast = match kind {
            CastKind::Transmute => {
                peel_global(op.ty, global_types) != peel_global(result, global_types)
                    && !is_harmless_ptr_to_ptr(op.ty, result, local, global_types)
                    && !is_ptr_addr_transmute(op.ty, result, local, global_types)
            }
            CastKind::PtrToPtr => !is_harmless_ptr_to_ptr(op.ty, result, local, global_types),
            _ => false,
        };
        if bad_cast {
            walk_type_id(
                op.ty,
                interns,
                global_types,
                &mut self.bad_structs,
                &mut self.visited_bad,
            );
            walk_type_id(
                result,
                interns,
                global_types,
                &mut self.bad_structs,
                &mut self.visited_bad,
            );
        }
    }

    /// Records structs whose field is assigned a high-bit `u32` constant (`>= 0x8000_0000`) and
    /// propagates known high-bit `u32` locals across `Copy`/`Move` within the current function.
    pub(crate) fn record_use_assign(
        &mut self,
        place: &Place,
        op: &Operand,
        locals: &[Local],
        local: &TypeTable,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.sync_function(locals, local);
        self.record_const_memory_operand(op, local, global_types);
        let is_high = is_high_bit_u32_operand(op, &self.high_bit_locals, local, global_types);
        if place.projection.is_empty() {
            if is_high && is_u32_ty(place.ty, local, global_types) {
                self.high_bit_locals.insert(place.local);
            } else {
                self.high_bit_locals.remove(&place.local);
            }
            return;
        }
        if is_high {
            walk_place_struct_fields(place, locals, local, global_types, |struct_ty, _| {
                self.high_bit_structs.insert(struct_ty);
            });
        }
    }

    /// Records an aggregate construction containing a high-bit `u32` constant (or local holding one).
    pub(crate) fn record_aggregate_operand(
        &mut self,
        result: TypeId,
        op: &Operand,
        local: &TypeTable,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.sync_table(local);
        self.record_const_memory_operand(op, local, global_types);
        if is_high_bit_u32_operand(op, &self.high_bit_locals, local, global_types) {
            self.high_bit_structs
                .insert(peel_global(result, global_types));
        }
    }

    /// Marks any struct field whose address is taken via reference/raw-pointer/reborrow.
    pub(crate) fn record_ref_place(
        &mut self,
        place: &Place,
        locals: &[Local],
        local: &TypeTable,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.sync_function(locals, local);
        walk_place_struct_fields(place, locals, local, global_types, |struct_ty, field| {
            self.bad_fields.insert((struct_ty, field));
        });
    }

    /// Disqualifies structs crossing a non-trivial `transmute` / `transmute_unchecked` intrinsic.
    pub(crate) fn record_call(
        &mut self,
        call: &Call,
        local: &TypeTable,
        interns: &Interns,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.sync_table(local);
        if call.destination.projection.is_empty() {
            self.high_bit_locals.remove(&call.destination.local);
        }
        for arg in &call.arguments {
            self.record_const_memory_operand(arg, local, global_types);
        }
        let is_smi_raw_call = matches!(
            &call.callee,
            Callee::Intrinsic { name, .. }
                if matches!(
                    interns.str(*name).unwrap_or(""),
                    "transmute" | "transmute_unchecked"
                )
        ) && !(call.arguments.len() == 1
            && (peel_global(call.arguments[0].ty, global_types)
                == peel_global(call.destination.ty, global_types)
                || is_harmless_ptr_to_ptr(
                    call.arguments[0].ty,
                    call.destination.ty,
                    local,
                    global_types,
                )
                || is_ptr_addr_transmute(
                    call.arguments[0].ty,
                    call.destination.ty,
                    local,
                    global_types,
                )));
        if is_smi_raw_call {
            for arg in &call.arguments {
                walk_type_id(
                    arg.ty,
                    interns,
                    global_types,
                    &mut self.bad_structs,
                    &mut self.visited_bad,
                );
            }
            walk_type_id(
                call.destination.ty,
                interns,
                global_types,
                &mut self.bad_structs,
                &mut self.visited_bad,
            );
        }
    }

    /// Selects internal multi-field struct `u32` fields eligible for signed-`Int32` Smi storage.
    pub(crate) fn select(
        &self,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
        excluded_enums: &BTreeSet<TypeId>,
    ) -> BTreeSet<(TypeId, u32)> {
        let mut out = BTreeSet::new();
        for (&id, desc) in global_types {
            if desc.js.peeled != id
                || !self.high_bit_structs.contains(&id)
                || excluded_enums.contains(&id)
                || self.bad_structs.contains(&id)
                || desc.meta.abi == NominalAbi::C
                || desc.meta.boundary != PinnedBoundary::None
                || desc.meta.candidate != RepresentationCandidate::None
                || desc.js.transparent.is_some()
                || desc.js.crosses_transparent_union
                || desc.js.unsized_tail.is_some()
            {
                continue;
            }
            let TypeKind::Adt {
                form: NominalForm::Struct,
                variants,
                ..
            } = &desc.kind
            else {
                continue;
            };
            if variants.len() != 1 || variants[0].fields.len() < 2 {
                continue;
            }
            for (fi, field) in variants[0].fields.iter().enumerate() {
                if matches!(field.key, FieldKey::Transparent) {
                    continue;
                }
                let Some(fdesc) = global_types.get(&field.ty) else {
                    continue;
                };
                if matches!(
                    fdesc.kind,
                    TypeKind::Integer {
                        signed: false,
                        bits: 32
                    }
                ) && !self.bad_fields.contains(&(id, fi as u32))
                {
                    out.insert((id, fi as u32));
                }
            }
        }
        out
    }
}

fn is_ptr_addr_transmute(
    from_ty: TypeId,
    to_ty: TypeId,
    local_table: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> bool {
    let is_ptr = |ty: TypeId| -> bool {
        matches!(
            lookup_desc(peel_global(ty, global), local_table, global).map(|d| &d.kind),
            Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
        )
    };
    let is_addr_scalar = |ty: TypeId| -> bool {
        let Some(d) = lookup_desc(peel_global(ty, global), local_table, global) else {
            return false;
        };
        matches!(d.kind, TypeKind::Integer { .. })
            || matches!(d.js.enum_repr, Some(EnumRepr::Number { .. }))
    };
    (is_ptr(from_ty) && is_addr_scalar(to_ty)) || (is_addr_scalar(from_ty) && is_ptr(to_ty))
}

fn is_harmless_ptr_to_ptr(
    from_ty: TypeId,
    to_ty: TypeId,
    local_table: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> bool {
    let pointee = |ty: TypeId| -> Option<TypeId> {
        let peeled = peel_global(ty, global);
        match lookup_desc(peeled, local_table, global).map(|d| &d.kind)? {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                Some(peel_global(*pointee, global))
            }
            _ => None,
        }
    };
    let (Some(a), Some(b)) = (pointee(from_ty), pointee(to_ty)) else {
        return false;
    };
    if a == b {
        return true;
    }
    let is_zst_elem = |ty: TypeId| -> bool {
        matches!(lookup_desc(ty, local_table, global), Some(d) if d.layout.zst)
    };
    let elem_of = |ty: TypeId| -> Option<TypeId> {
        match lookup_desc(ty, local_table, global).map(|d| &d.kind)? {
            TypeKind::Slice(e) | TypeKind::Array { element: e, .. } => {
                Some(peel_global(*e, global))
            }
            _ => None,
        }
    };
    // Only ZST/type-erased `*const ()` / `*const c_void` pointers are harmless here; byte-pointer
    // casts (`*const S <-> *const u8`) can observe or unpack the raw `u32` representation through
    // byte views or chained pointer casts, so disqualify structs involved in byte-pointer casts.
    let is_zst_erased =
        |ty: TypeId| -> bool { is_zst_elem(ty) || elem_of(ty).is_some_and(is_zst_elem) };
    if is_zst_erased(a) || is_zst_erased(b) {
        return true;
    }
    let ea = elem_of(a);
    let eb = elem_of(b);
    ea == Some(b) || eb == Some(a) || (ea.is_some() && ea == eb)
}

fn is_u32_ty(
    ty: TypeId,
    local_table: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> bool {
    let peeled = peel_global(ty, global);
    matches!(
        lookup_desc(peeled, local_table, global).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            bits: 32
        })
    )
}

fn is_high_bit_u32_bits(bits: u128) -> bool {
    bits >= 0x8000_0000 && bits <= u128::from(u32::MAX)
}

fn is_high_bit_u32_operand(
    op: &Operand,
    high_bit_locals: &BTreeSet<LocalId>,
    local_table: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> bool {
    if !is_u32_ty(op.ty, local_table, global) {
        return false;
    }
    match &op.kind {
        OperandKind::Constant(
            Constant::Scalar { bits, .. } | Constant::Memory(ConstTree::Scalar { bits, .. }),
        ) => is_high_bit_u32_bits(*bits),
        OperandKind::Copy(place) | OperandKind::Move(place) if place.projection.is_empty() => {
            high_bit_locals.contains(&place.local)
        }
        _ => false,
    }
}

/// Walks every non-downcast `Projection::Field` along `place`, invoking `on_field(peeled_struct, field_idx)`.
fn walk_place_struct_fields(
    place: &Place,
    locals: &[Local],
    local_table: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    mut on_field: impl FnMut(TypeId, u32),
) {
    let Some(mut cur_ty) = locals.get(place.local.0 as usize).map(|l| l.ty) else {
        return;
    };
    let mut downcast = false;
    for proj in &place.projection {
        match proj {
            Projection::Deref => {
                downcast = false;
                let peeled = peel_global(cur_ty, global);
                let Some(desc) = lookup_desc(peeled, local_table, global) else {
                    return;
                };
                match desc.kind {
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                        cur_ty = pointee;
                    }
                    _ => return,
                }
            }
            Projection::Field { field, ty } => {
                if !downcast {
                    on_field(peel_global(cur_ty, global), *field);
                }
                downcast = false;
                cur_ty = *ty;
            }
            Projection::Index(_) | Projection::ConstantIndex { .. } => {
                downcast = false;
                let peeled = peel_global(cur_ty, global);
                let Some(desc) = lookup_desc(peeled, local_table, global) else {
                    return;
                };
                match desc.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                        cur_ty = element;
                    }
                    _ => return,
                }
            }
            Projection::Subslice { .. } => {
                downcast = false;
            }
            Projection::Downcast { .. } => {
                downcast = true;
            }
            Projection::OpaqueCast(ty) | Projection::UnwrapUnsafeBinder(ty) => {
                downcast = false;
                cur_ty = *ty;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgjs_object::jir::interns::StrId;
    use rcgjs_object::jir::semantic::{DefinitionId, LocalRole};
    use rcgjs_object::jir::types::{
        FieldDescriptor, IntFacts, IntRepr, JsFacts, LayoutFacts, TypeMeta, VariantDescriptor,
    };

    const U32: TypeId = TypeId(1);
    const NODE: TypeId = TypeId(2);

    fn make_types() -> (TypeTable, BTreeMap<TypeId, TypeDescriptor>) {
        let u32_desc = TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            layout: LayoutFacts {
                size: Some(4),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    bits: 32,
                    repr: IntRepr::Number,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: U32,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        };
        let node_desc = TypeDescriptor {
            id: NODE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 42,
                },
                args: Vec::new(),
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: StrId(0),
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(1)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(2)),
                            ty: U32,
                            offset: 4,
                        },
                    ],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            layout: LayoutFacts {
                size: Some(8),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: NODE,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        };
        let mut local = TypeTable::new();
        local.insert(u32_desc.clone());
        local.insert(node_desc.clone());
        let mut global = BTreeMap::new();
        global.insert(U32, u32_desc);
        global.insert(NODE, node_desc);
        (local, global)
    }

    fn local_place(id: u32, ty: TypeId) -> Place {
        Place {
            local: LocalId(id),
            projection: Vec::new(),
            ty,
        }
    }

    #[test]
    fn propagates_high_bit_u32_through_local_copies_into_aggregate_and_field_store() {
        let (local, global) = make_types();
        let locals = vec![
            Local {
                id: LocalId(0),
                role: LocalRole::Return,
                ty: NODE,
            },
            Local {
                id: LocalId(1),
                role: LocalRole::Temporary,
                ty: U32,
            },
            Local {
                id: LocalId(2),
                role: LocalRole::Temporary,
                ty: U32,
            },
        ];
        let mut state = SmiScanState::default();
        // `_1 = const u32::MAX; _2 = copy _1; Node { a: move _2, b: 0 }`
        state.record_use_assign(
            &local_place(1, U32),
            &Operand {
                ty: U32,
                kind: OperandKind::Constant(Constant::Scalar {
                    bits: u128::from(u32::MAX),
                    bytes: 4,
                }),
            },
            &locals,
            &local,
            &global,
        );
        state.record_use_assign(
            &local_place(2, U32),
            &Operand {
                ty: U32,
                kind: OperandKind::Copy(local_place(1, U32)),
            },
            &locals,
            &local,
            &global,
        );
        state.record_aggregate_operand(
            NODE,
            &Operand {
                ty: U32,
                kind: OperandKind::Move(local_place(2, U32)),
            },
            &local,
            &global,
        );
        let selected = state.select(&global, &BTreeSet::new());
        assert_eq!(selected, BTreeSet::from([(NODE, 0), (NODE, 1)]));

        // Overwriting `_1 = 0u32` clears its high-bit status; subsequent field assign does not mark.
        let mut overwritten = SmiScanState::default();
        overwritten.record_use_assign(
            &local_place(1, U32),
            &Operand {
                ty: U32,
                kind: OperandKind::Constant(Constant::Scalar {
                    bits: u128::from(u32::MAX),
                    bytes: 4,
                }),
            },
            &locals,
            &local,
            &global,
        );
        overwritten.record_use_assign(
            &local_place(1, U32),
            &Operand {
                ty: U32,
                kind: OperandKind::Constant(Constant::Scalar { bits: 0, bytes: 4 }),
            },
            &locals,
            &local,
            &global,
        );
        overwritten.record_use_assign(
            &Place {
                local: LocalId(0),
                projection: vec![Projection::Field { field: 0, ty: U32 }],
                ty: U32,
            },
            &Operand {
                ty: U32,
                kind: OperandKind::Copy(local_place(1, U32)),
            },
            &locals,
            &local,
            &global,
        );
        assert!(overwritten.select(&global, &BTreeSet::new()).is_empty());
    }

    #[test]
    fn recognizes_const_memory_scalar_and_aggregate_sentinels() {
        let (local, global) = make_types();
        let locals = vec![Local {
            id: LocalId(0),
            role: LocalRole::Return,
            ty: NODE,
        }];
        let mut state = SmiScanState::default();
        state.record_use_assign(
            &local_place(0, NODE),
            &Operand {
                ty: NODE,
                kind: OperandKind::Constant(Constant::Memory(ConstTree::Aggregate(vec![
                    ConstTree::Scalar {
                        bits: u128::from(u32::MAX),
                        bytes: 4,
                    },
                    ConstTree::Scalar { bits: 0, bytes: 4 },
                ]))),
            },
            &locals,
            &local,
            &global,
        );
        let selected = state.select(&global, &BTreeSet::new());
        assert_eq!(selected, BTreeSet::from([(NODE, 0), (NODE, 1)]));
    }
}
