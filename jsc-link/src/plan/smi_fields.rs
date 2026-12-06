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
    AdtKind, FieldKey, IntWidth, NominalAbi, PinnedBoundary, TypeDescriptor, TypeKind, TypeTable,
    WireEnumRepr,
};

use crate::analysis::type_escape::{lookup_desc, peel_global, TypeEscapeAudit, TypeEscapeFlags};

/// Mutable scan state accumulated across live MIR items for `smi_u32_fields` selection.
#[derive(Default)]
pub(crate) struct SmiScanState {
    bad_fields: BTreeSet<(TypeId, u32)>,
    high_bit_structs: BTreeSet<TypeId>,
}

/// RAII lifetime-scoped per-function scanner for `smi_u32_fields`.
///
/// Owns the function-local `high_bit_locals` set so `LocalId` facts are discarded automatically
/// when scanning of that function completes and can never leak across functions sharing a
/// [`TypeTable`].
pub(crate) struct SmiFuncScanner<'a> {
    state: &'a mut SmiScanState,
    table: &'a TypeTable,
    locals: &'a [Local],
    /// Function-local `u32` locals known to currently hold a high-bit constant (`>= 0x8000_0000`).
    high_bit_locals: BTreeSet<LocalId>,
}

impl SmiScanState {
    /// Opens a fresh per-function scanner scoped to one MIR function's `table` and `locals`.
    pub(crate) fn for_function<'a>(
        &'a mut self,
        table: &'a TypeTable,
        locals: &'a [Local],
    ) -> SmiFuncScanner<'a> {
        SmiFuncScanner {
            state: self,
            table,
            locals,
            high_bit_locals: BTreeSet::new(),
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
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                } => {
                    for (field_tree, field_desc) in fields.iter().zip(sfields) {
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
                if let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                {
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
        ty: TypeId,
        interns: &Interns,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
        audit: &mut TypeEscapeAudit,
    ) {
        audit.mark_closure(ty, TypeEscapeFlags::STATIC_INIT, interns, global_types);
    }

    /// Selects internal multi-field struct `u32` fields eligible for signed-`Int32` Smi storage.
    pub(crate) fn select(
        &self,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
        audit: &TypeEscapeAudit,
    ) -> BTreeSet<(TypeId, u32)> {
        let mut out = BTreeSet::new();
        for (&id, desc) in global_types {
            if desc.js.peeled != id
                || !self.high_bit_structs.contains(&id)
                || audit.is_smi_disqualified(id)
                || desc.abi() == NominalAbi::C
                || desc.boundary() != PinnedBoundary::None
                || desc.candidate().is_special_repr()
                || desc.js.transparent.is_some()
                || desc.js.crosses_transparent_union
                || desc.js.unsized_tail.is_some()
            {
                continue;
            }
            let TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } = &desc.kind
            else {
                continue;
            };
            if fields.len() < 2 {
                continue;
            }
            for (fi, field) in fields.iter().enumerate() {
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
                        width: IntWidth::W32,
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

impl SmiFuncScanner<'_> {
    /// Disqualifies structs participating in non-trivial `Transmute` or `PtrToPtr` casts.
    pub(crate) fn record_cast(
        &mut self,
        kind: CastKind,
        op: &Operand,
        result: TypeId,
        interns: &Interns,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
        audit: &mut TypeEscapeAudit,
    ) {
        debug_assert!(std::ptr::eq(self.table, &interns.types));
        self.state
            .record_const_memory_operand(op, self.table, global_types);
        let bad_cast = match kind {
            CastKind::Transmute => {
                peel_global(op.ty, global_types) != peel_global(result, global_types)
                    && !is_harmless_ptr_to_ptr(op.ty, result, self.table, global_types)
                    && !is_ptr_addr_transmute(op.ty, result, self.table, global_types)
            }
            CastKind::PtrToPtr => !is_harmless_ptr_to_ptr(op.ty, result, self.table, global_types),
            _ => false,
        };
        if bad_cast {
            audit.mark_closure(op.ty, TypeEscapeFlags::TRANSMUTED, interns, global_types);
            audit.mark_closure(result, TypeEscapeFlags::TRANSMUTED, interns, global_types);
        }
    }

    /// Records structs whose field is assigned a high-bit `u32` constant (`>= 0x8000_0000`) and
    /// propagates known high-bit `u32` locals across `Copy`/`Move` within the current function.
    pub(crate) fn record_use_assign(
        &mut self,
        place: &Place,
        op: &Operand,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.state
            .record_const_memory_operand(op, self.table, global_types);
        let is_high = is_high_bit_u32_operand(op, &self.high_bit_locals, self.table, global_types);
        if place.projection.is_empty() {
            if is_high && is_u32_ty(place.ty, self.table, global_types) {
                self.high_bit_locals.insert(place.local);
            } else {
                self.high_bit_locals.remove(&place.local);
            }
            return;
        }
        if is_high {
            walk_place_struct_fields(
                place,
                self.locals,
                self.table,
                global_types,
                |struct_ty, _| {
                    self.state.high_bit_structs.insert(struct_ty);
                },
            );
        }
    }

    /// Records an aggregate construction containing a high-bit `u32` constant (or local holding one).
    pub(crate) fn record_aggregate_operand(
        &mut self,
        result: TypeId,
        op: &Operand,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.state
            .record_const_memory_operand(op, self.table, global_types);
        if is_high_bit_u32_operand(op, &self.high_bit_locals, self.table, global_types) {
            self.state
                .high_bit_structs
                .insert(peel_global(result, global_types));
        }
    }

    /// Marks any struct field whose address is taken via reference/raw-pointer/reborrow.
    pub(crate) fn record_ref_place(
        &mut self,
        place: &Place,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
        audit: &mut TypeEscapeAudit,
    ) {
        audit.mark_direct(place.ty, TypeEscapeFlags::RAW_PTR_TAKEN);
        walk_place_struct_fields(
            place,
            self.locals,
            self.table,
            global_types,
            |struct_ty, field| {
                self.state.bad_fields.insert((struct_ty, field));
            },
        );
    }

    /// Disqualifies structs crossing a non-trivial `transmute` / `transmute_unchecked` intrinsic.
    pub(crate) fn record_call(
        &mut self,
        call: &Call,
        interns: &Interns,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
        audit: &mut TypeEscapeAudit,
    ) {
        debug_assert!(std::ptr::eq(self.table, &interns.types));
        if call.destination.projection.is_empty() {
            self.high_bit_locals.remove(&call.destination.local);
        }
        for arg in &call.arguments {
            self.state
                .record_const_memory_operand(arg, self.table, global_types);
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
                    self.table,
                    global_types,
                )
                || is_ptr_addr_transmute(
                    call.arguments[0].ty,
                    call.destination.ty,
                    self.table,
                    global_types,
                )));
        if is_smi_raw_call {
            for arg in &call.arguments {
                audit.mark_closure(arg.ty, TypeEscapeFlags::TRANSMUTED, interns, global_types);
            }
            audit.mark_closure(
                call.destination.ty,
                TypeEscapeFlags::TRANSMUTED,
                interns,
                global_types,
            );
        }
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
            || matches!(d.js.enum_repr, Some(WireEnumRepr::Number { .. }))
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
        matches!(lookup_desc(ty, local_table, global), Some(d) if d.layout.is_zst())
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
            width: IntWidth::W32,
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
    use rcgjs_object::jir::types::{FieldDescriptor, IntFacts, JsFacts, LayoutFacts};

    const U32: TypeId = TypeId(1);
    const NODE: TypeId = TypeId(2);

    fn make_types() -> (TypeTable, BTreeMap<TypeId, TypeDescriptor>) {
        let u32_desc = TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: rcgjs_object::jir::types::IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: U32,
                unsized_tail: None,
                enum_repr: None,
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
                kind: rcgjs_object::jir::types::AdtKind::Struct {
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
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: NODE,
                unsized_tail: None,
                enum_repr: None,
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
                role: LocalRole::Return,
                ty: NODE,
            },
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            },
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            },
        ];
        let mut state = SmiScanState::default();
        // `_1 = const u32::MAX; _2 = copy _1; Node { a: move _2, b: 0 }`
        {
            let mut scanner = state.for_function(&local, &locals);
            scanner.record_use_assign(
                &local_place(1, U32),
                &Operand {
                    ty: U32,
                    kind: OperandKind::Constant(Constant::Scalar {
                        bits: u128::from(u32::MAX),
                        bytes: 4,
                    }),
                },
                &global,
            );
            scanner.record_use_assign(
                &local_place(2, U32),
                &Operand {
                    ty: U32,
                    kind: OperandKind::Copy(local_place(1, U32)),
                },
                &global,
            );
            scanner.record_aggregate_operand(
                NODE,
                &Operand {
                    ty: U32,
                    kind: OperandKind::Move(local_place(2, U32)),
                },
                &global,
            );
        }
        let selected = state.select(&global, &TypeEscapeAudit::default());
        assert_eq!(selected, BTreeSet::from([(NODE, 0), (NODE, 1)]));

        let mut transmuted = TypeEscapeAudit::default();
        transmuted.mark_direct(NODE, TypeEscapeFlags::TRANSMUTED);
        assert!(state.select(&global, &transmuted).is_empty());

        // Overwriting `_1 = 0u32` clears its high-bit status; subsequent field assign does not mark.
        let mut overwritten = SmiScanState::default();
        {
            let mut scanner = overwritten.for_function(&local, &locals);
            scanner.record_use_assign(
                &local_place(1, U32),
                &Operand {
                    ty: U32,
                    kind: OperandKind::Constant(Constant::Scalar {
                        bits: u128::from(u32::MAX),
                        bytes: 4,
                    }),
                },
                &global,
            );
            scanner.record_use_assign(
                &local_place(1, U32),
                &Operand {
                    ty: U32,
                    kind: OperandKind::Constant(Constant::Scalar { bits: 0, bytes: 4 }),
                },
                &global,
            );
            scanner.record_use_assign(
                &Place {
                    local: LocalId(0),
                    projection: vec![Projection::Field { field: 0, ty: U32 }],
                    ty: U32,
                },
                &Operand {
                    ty: U32,
                    kind: OperandKind::Copy(local_place(1, U32)),
                },
                &global,
            );
        }
        assert!(overwritten
            .select(&global, &TypeEscapeAudit::default())
            .is_empty());
    }

    #[test]
    fn recognizes_const_memory_scalar_and_aggregate_sentinels() {
        let (local, global) = make_types();
        let locals = vec![Local {
            role: LocalRole::Return,
            ty: NODE,
        }];
        let mut state = SmiScanState::default();
        {
            let mut scanner = state.for_function(&local, &locals);
            scanner.record_use_assign(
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
                &global,
            );
        }
        let selected = state.select(&global, &TypeEscapeAudit::default());
        assert_eq!(selected, BTreeSet::from([(NODE, 0), (NODE, 1)]));
    }

    #[test]
    fn consecutive_functions_sharing_type_table_do_not_leak_high_bit_locals() {
        let (local, global) = make_types();
        let locals_fn1 = vec![
            Local {
                role: LocalRole::Return,
                ty: NODE,
            },
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            },
        ];
        let locals_fn2 = locals_fn1.clone();
        let mut state = SmiScanState::default();

        // Function 1 sets `_1 = u32::MAX` without storing it into `NODE`.
        {
            let mut fn1 = state.for_function(&local, &locals_fn1);
            fn1.record_use_assign(
                &local_place(1, U32),
                &Operand {
                    ty: U32,
                    kind: OperandKind::Constant(Constant::Scalar {
                        bits: u128::from(u32::MAX),
                        bytes: 4,
                    }),
                },
                &global,
            );
        }

        // Function 2 shares the same `TypeTable` and constructs `NODE` using its own `_1`
        // (never assigned a high-bit constant). Neither aggregate construction nor field store
        // may observe Function 1's `high_bit_locals`.
        {
            let mut fn2 = state.for_function(&local, &locals_fn2);
            fn2.record_aggregate_operand(
                NODE,
                &Operand {
                    ty: U32,
                    kind: OperandKind::Move(local_place(1, U32)),
                },
                &global,
            );
            fn2.record_use_assign(
                &Place {
                    local: LocalId(0),
                    projection: vec![Projection::Field { field: 0, ty: U32 }],
                    ty: U32,
                },
                &Operand {
                    ty: U32,
                    kind: OperandKind::Copy(local_place(1, U32)),
                },
                &global,
            );
        }

        // Even reusing the exact same `locals_fn1` slice address in a third function must start
        // with empty `high_bit_locals`.
        {
            let mut fn3 = state.for_function(&local, &locals_fn1);
            fn3.record_aggregate_operand(
                NODE,
                &Operand {
                    ty: U32,
                    kind: OperandKind::Copy(local_place(1, U32)),
                },
                &global,
            );
        }

        assert!(
            state
                .select(&global, &TypeEscapeAudit::default())
                .is_empty(),
            "high_bit_locals from function 1 must never leak into subsequent functions",
        );
    }
}
