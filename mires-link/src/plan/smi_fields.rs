//! Link-time signed-`Int32` Smi `u32` struct-field scanning and selection.
//!
//! Identifies internal multi-field structs whose plain `u32` fields store high-bit constants
//! (`>= 0x8000_0000`, e.g. `u32::MAX` sentinel indices) and never escape through references,
//! raw pointers, statics, non-trivial transmutes/casts, or JS/host boundaries. Storing those
//! fields as signed `Int32` (`-2^31..=2^31-1`) keeps them as V8 Smis instead of boxing `u32::MAX`
//! into a `HeapNumber` `Double` field.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Call, Callee, CastKind, ConstTree, Constant, Local, LocalId, Operand, OperandKind, Place,
    Projection, TypeId,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FieldKey, FloatWidth, IntWidth, IteratorIdentity, NominalAbi,
    PinnedBoundary, PointerForm, RepresentationCandidate, TypeDescriptor, TypeKind, TypeTable,
    WireEnumRepr,
};

/// Maximum JS object own properties allowed on a struct after splitting `i64`/`u64` fields into
/// `(f$lo, f$hi)` `Int32` lanes (matches `UNIFORM_INT_TAG_MAX_KEYS` / V8 in-object property cap).
pub(crate) const SPLIT_I64_MAX_KEYS: usize = 12;

/// Canonical `(lo, hi)` signed-`Int32` JS property names for a split `i64`/`u64` struct field.
pub(crate) fn split_i64_field_keys(key: &str) -> (String, String) {
    (format!("{key}$lo"), format!("{key}$hi"))
}

use crate::analysis::type_escape::{
    lookup_desc, peel_global, TypeCycleGuard, TypeEscapeAudit, TypeEscapeFlags,
};

/// Sink receiving escape facts discovered while scanning MIR items for `smi_u32_fields`.
pub(crate) trait SmiEscapeSink {
    fn mark_direct_raw_ptr(&mut self, ty: TypeId);
    fn mark_transmuted_closure(
        &mut self,
        ty: TypeId,
        interns: &Interns,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    );
    /// Defers a cast safety check when a required descriptor was absent from both `local` and
    /// `global_types` (used during partition-local scanning without a whole-program type map).
    fn defer_smi_cast(&mut self, _is_transmute: bool, _from_ty: TypeId, _to_ty: TypeId) {}
}

impl SmiEscapeSink for TypeEscapeAudit {
    fn mark_direct_raw_ptr(&mut self, ty: TypeId) {
        self.mark_direct(ty, TypeEscapeFlags::RAW_PTR_TAKEN);
    }

    fn mark_transmuted_closure(
        &mut self,
        ty: TypeId,
        interns: &Interns,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.mark_closure(ty, TypeEscapeFlags::TRANSMUTED, interns, global_types);
    }
}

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
    pub(crate) fn merge(&mut self, other: Self) {
        self.bad_fields.extend(other.bad_fields);
        self.high_bit_structs.extend(other.high_bit_structs);
    }

    pub(crate) fn into_parts(self) -> (BTreeSet<TypeId>, BTreeSet<(TypeId, u32)>) {
        (self.high_bit_structs, self.bad_fields)
    }

    pub(crate) fn from_parts_peeled(
        high_bit_structs: impl IntoIterator<Item = TypeId>,
        bad_fields: impl IntoIterator<Item = (TypeId, u32)>,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) -> Self {
        Self {
            high_bit_structs: high_bit_structs
                .into_iter()
                .map(|ty| peel_global(ty, global_types))
                .collect(),
            bad_fields: bad_fields
                .into_iter()
                .map(|(ty, field)| (peel_global(ty, global_types), field))
                .collect(),
        }
    }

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
        let (peeled, _) = peel_local_or_global(ty, local, global_types);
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
                    if let Some(v) = variants.get(*variant) {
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
                        let (pointee_peeled, _) =
                            peel_local_or_global(pointee, local, global_types);
                        match lookup_desc(pointee_peeled, local, global_types).map(|d| &d.kind) {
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

    /// Selects internal multi-field struct `u32` fields eligible for signed-`Int32` Smi storage.
    ///
    /// Yields priority to [`crate::plan::flat_fields::FlatFieldsPlan`] for small plain-leaf child
    /// structs embedded by value in another flattenable Rust struct: flattening the child directly
    /// into its parent eliminates a nested object allocation and property indirection on every
    /// access while preserving exact unsigned `u32` semantics everywhere.
    pub(crate) fn select(
        &self,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
        audit: &TypeEscapeAudit,
    ) -> BTreeSet<(TypeId, u32)> {
        let flat_embeddable_children = collect_flat_embeddable_children(global_types, audit);
        let union_by_value = collect_union_by_value_types(global_types);
        let mut out = BTreeSet::new();
        for (&id, desc) in global_types {
            if desc.js.peeled != id
                || !self.high_bit_structs.contains(&id)
                || flat_embeddable_children.contains(&id)
                || union_by_value.contains(&id)
                || audit.is_smi_disqualified(id)
                || desc.abi() == NominalAbi::C
                || desc.boundary() != PinnedBoundary::None
                || desc.candidate().is_special_repr()
                || desc.js.transparent.is_some()
                || desc.js.crosses_transparent_union
                || desc.js.unsized_tail().is_some()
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

    /// Selects internal struct `i64`/`u64` fields eligible to be stored as `(f$lo, f$hi)`
    /// signed-`Int32` pairs directly on the JS struct object instead of boxed `BigInt`s.
    pub(crate) fn select_split_i64_fields(
        &self,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
        audit: &TypeEscapeAudit,
    ) -> BTreeSet<(TypeId, u32)> {
        let union_by_value = collect_union_by_value_types(global_types);
        let mut out = BTreeSet::new();
        for (&id, desc) in global_types {
            if desc.js.peeled != id
                || union_by_value.contains(&id)
                || audit.is_smi_disqualified(id)
                || desc.abi() == NominalAbi::C
                || desc.boundary() != PinnedBoundary::None
                || desc.boundary_kind() != BoundaryKind::None
                || desc.candidate().is_special_repr()
                || desc.js.transparent.is_some()
                || desc.js.crosses_transparent_union
                || desc.js.unsized_tail().is_some()
                || !desc.layout.is_sized()
                || desc.layout.is_zst()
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
            if fields.is_empty() {
                continue;
            }
            let mut candidates: Vec<u32> = Vec::new();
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
                        width: IntWidth::W64,
                        ..
                    }
                ) && !self.bad_fields.contains(&(id, fi as u32))
                {
                    candidates.push(fi as u32);
                }
            }
            if !candidates.is_empty() && fields.len() + candidates.len() <= SPLIT_I64_MAX_KEYS {
                for fi in candidates {
                    out.insert((id, fi));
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
        audit: &mut impl SmiEscapeSink,
    ) {
        debug_assert!(std::ptr::eq(self.table, &interns.types));
        self.state
            .record_const_memory_operand(op, self.table, global_types);
        let is_transmute = match kind {
            CastKind::Transmute => true,
            CastKind::PtrToPtr => false,
            _ => return,
        };
        match check_smi_cast_safety(is_transmute, op.ty, result, self.table, global_types) {
            SmiCastSafety::Safe => {}
            SmiCastSafety::Unsafe => {
                audit.mark_transmuted_closure(op.ty, interns, global_types);
                audit.mark_transmuted_closure(result, interns, global_types);
            }
            SmiCastSafety::MissingDescriptor => {
                if global_types.is_empty() {
                    audit.defer_smi_cast(is_transmute, op.ty, result);
                } else {
                    audit.mark_transmuted_closure(op.ty, interns, global_types);
                    audit.mark_transmuted_closure(result, interns, global_types);
                }
            }
        }
    }

    /// Tracks `u32` assignments from bit-31-producing operations (shifts, XOR/OR/NOT/MUL,
    /// `i32`/`i64`/`u64` -> `u32` casts, or bit-manipulation intrinsics) so structs holding
    /// bitbuffers, hash states, or CRCs receive signed-`Int32` Smi storage without affecting
    /// plain counter/index structs.
    pub(crate) fn record_bit31_assign(
        &mut self,
        place: &Place,
        may_set_bit31: bool,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        if place.projection.is_empty() {
            if may_set_bit31 && is_u32_ty(place.ty, self.table, global_types) {
                self.high_bit_locals.insert(place.local);
            } else {
                self.high_bit_locals.remove(&place.local);
            }
            return;
        }
        if may_set_bit31 && is_u32_ty(place.ty, self.table, global_types) {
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

    /// Returns `true` when casting `from_ty -> to_ty` via `IntToInt` into `u32` can set bit 31
    /// (signed integers or `>= 64`-bit truncations).
    pub(crate) fn cast_may_set_bit31(
        &self,
        kind: CastKind,
        from_ty: TypeId,
        to_ty: TypeId,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) -> bool {
        if kind != CastKind::IntToInt || !is_u32_ty(to_ty, self.table, global_types) {
            return false;
        }
        let (from_peeled, _) = peel_local_or_global(from_ty, self.table, global_types);
        matches!(
            lookup_desc(from_peeled, self.table, global_types).map(|d| &d.kind),
            Some(TypeKind::Integer { signed: true, .. })
                | Some(TypeKind::Integer {
                    width: IntWidth::W64 | IntWidth::W128,
                    ..
                })
        )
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
            let (peeled, _) = peel_local_or_global(result, self.table, global_types);
            self.state.high_bit_structs.insert(peeled);
        }
    }

    /// Marks any struct field whose address is taken via reference/raw-pointer/reborrow.
    pub(crate) fn record_ref_place(
        &mut self,
        place: &Place,
        global_types: &BTreeMap<TypeId, TypeDescriptor>,
        audit: &mut impl SmiEscapeSink,
    ) {
        audit.mark_direct_raw_ptr(place.ty);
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
        audit: &mut impl SmiEscapeSink,
    ) {
        debug_assert!(std::ptr::eq(self.table, &interns.types));
        let may_set_bit31_call = matches!(
            &call.callee,
            Callee::Intrinsic { name, .. }
                if matches!(
                    interns.str(*name).unwrap_or(""),
                    "rotate_left"
                        | "rotate_right"
                        | "bswap"
                        | "bitreverse"
                        | "wrapping_mul"
                        | "unchecked_mul"
                        | "unchecked_shl"
                        | "disjoint_bitor"
                )
        );
        self.record_bit31_assign(&call.destination, may_set_bit31_call, global_types);
        for arg in &call.arguments {
            self.state
                .record_const_memory_operand(arg, self.table, global_types);
        }
        let is_transmute_intrinsic = matches!(
            &call.callee,
            Callee::Intrinsic { name, .. }
                if matches!(
                    interns.str(*name).unwrap_or(""),
                    "transmute" | "transmute_unchecked"
                )
        );
        if !is_transmute_intrinsic {
            return;
        }
        if call.arguments.len() != 1 {
            for arg in &call.arguments {
                audit.mark_transmuted_closure(arg.ty, interns, global_types);
            }
            audit.mark_transmuted_closure(call.destination.ty, interns, global_types);
            return;
        }
        let from_ty = call.arguments[0].ty;
        let to_ty = call.destination.ty;
        match check_smi_cast_safety(true, from_ty, to_ty, self.table, global_types) {
            SmiCastSafety::Safe => {}
            SmiCastSafety::Unsafe => {
                audit.mark_transmuted_closure(from_ty, interns, global_types);
                audit.mark_transmuted_closure(to_ty, interns, global_types);
            }
            SmiCastSafety::MissingDescriptor => {
                if global_types.is_empty() {
                    audit.defer_smi_cast(true, from_ty, to_ty);
                } else {
                    audit.mark_transmuted_closure(from_ty, interns, global_types);
                    audit.mark_transmuted_closure(to_ty, interns, global_types);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SmiCastSafety {
    Safe,
    Unsafe,
    MissingDescriptor,
}

/// Peels transparent/pattern wrappers through `local` then `global`, returning `(peeled, complete)`
/// where `complete` is `true` iff the fixed-point descriptor was present in `local` or `global`.
fn peel_local_or_global(
    mut ty: TypeId,
    local: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> (TypeId, bool) {
    let Some(first) = lookup_desc(ty, local, global) else {
        return (ty, false);
    };
    if first.js.peeled == ty {
        return (ty, true);
    }
    let start = ty;
    ty = first.js.peeled;
    let Some(second) = lookup_desc(ty, local, global) else {
        return (ty, false);
    };
    if second.js.peeled == ty {
        return (ty, true);
    }
    let mut seen = TypeCycleGuard::default();
    seen.insert(start);
    while seen.insert(ty) {
        let Some(desc) = lookup_desc(ty, local, global) else {
            return (ty, false);
        };
        if desc.js.peeled == ty {
            return (ty, true);
        }
        ty = desc.js.peeled;
    }
    (ty, true)
}

pub(crate) fn check_smi_cast_safety(
    is_transmute: bool,
    from_ty: TypeId,
    to_ty: TypeId,
    local_table: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> SmiCastSafety {
    let (from_p, from_ok) = peel_local_or_global(from_ty, local_table, global);
    let (to_p, to_ok) = peel_local_or_global(to_ty, local_table, global);
    if is_transmute && from_p == to_p && from_ok && to_ok {
        return SmiCastSafety::Safe;
    }
    let mut missing = !from_ok || !to_ok;
    match check_harmless_ptr_to_ptr(from_p, to_p, local_table, global) {
        SmiCastSafety::Safe => return SmiCastSafety::Safe,
        SmiCastSafety::MissingDescriptor => missing = true,
        SmiCastSafety::Unsafe => {}
    }
    if is_transmute {
        match check_ptr_addr_transmute(from_p, to_p, local_table, global) {
            SmiCastSafety::Safe => return SmiCastSafety::Safe,
            SmiCastSafety::MissingDescriptor => missing = true,
            SmiCastSafety::Unsafe => {}
        }
    }
    if missing {
        SmiCastSafety::MissingDescriptor
    } else {
        SmiCastSafety::Unsafe
    }
}

/// Evaluates whether a deferred `Transmute` or `PtrToPtr` cast disqualifies `from_ty` / `to_ty`
/// from Smi `u32` struct-field storage against the merged `global_types` map.
pub(crate) fn is_bad_smi_cast_global(
    is_transmute: bool,
    from_ty: TypeId,
    to_ty: TypeId,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> bool {
    let empty = TypeTable::new();
    !matches!(
        check_smi_cast_safety(is_transmute, from_ty, to_ty, &empty, global),
        SmiCastSafety::Safe
    )
}

fn check_ptr_addr_transmute(
    from_peeled: TypeId,
    to_peeled: TypeId,
    local_table: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> SmiCastSafety {
    let Some(from_desc) = lookup_desc(from_peeled, local_table, global) else {
        return SmiCastSafety::MissingDescriptor;
    };
    let Some(to_desc) = lookup_desc(to_peeled, local_table, global) else {
        return SmiCastSafety::MissingDescriptor;
    };
    let is_ptr = |d: &TypeDescriptor| {
        matches!(
            d.kind,
            TypeKind::Reference { .. } | TypeKind::RawPointer { .. }
        )
    };
    let is_addr_scalar = |d: &TypeDescriptor| {
        matches!(d.kind, TypeKind::Integer { .. })
            || matches!(d.js.enum_repr(), Some(WireEnumRepr::Number { .. }))
    };
    if (is_ptr(from_desc) && is_addr_scalar(to_desc))
        || (is_addr_scalar(from_desc) && is_ptr(to_desc))
    {
        SmiCastSafety::Safe
    } else {
        SmiCastSafety::Unsafe
    }
}

fn check_harmless_ptr_to_ptr(
    from_peeled: TypeId,
    to_peeled: TypeId,
    local_table: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> SmiCastSafety {
    let pointee = |peeled: TypeId| -> Result<Option<TypeId>, ()> {
        let Some(desc) = lookup_desc(peeled, local_table, global) else {
            return Err(());
        };
        match desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                let (p, ok) = peel_local_or_global(pointee, local_table, global);
                if !ok {
                    return Err(());
                }
                Ok(Some(p))
            }
            _ => Ok(None),
        }
    };
    let (a, b) = match (pointee(from_peeled), pointee(to_peeled)) {
        (Ok(Some(a)), Ok(Some(b))) => (a, b),
        (Err(()), _) | (_, Err(())) => return SmiCastSafety::MissingDescriptor,
        _ => return SmiCastSafety::Unsafe,
    };
    if a == b {
        return SmiCastSafety::Safe;
    }
    let Some(da) = lookup_desc(a, local_table, global) else {
        return SmiCastSafety::MissingDescriptor;
    };
    let Some(db) = lookup_desc(b, local_table, global) else {
        return SmiCastSafety::MissingDescriptor;
    };
    let elem_of = |d: &TypeDescriptor| -> Result<Option<TypeId>, ()> {
        match d.kind {
            TypeKind::Slice(e) | TypeKind::Array { element: e, .. } => {
                let (ep, ok) = peel_local_or_global(e, local_table, global);
                if !ok {
                    return Err(());
                }
                Ok(Some(ep))
            }
            _ => Ok(None),
        }
    };
    let ea = match elem_of(da) {
        Ok(ea) => ea,
        Err(()) => return SmiCastSafety::MissingDescriptor,
    };
    let eb = match elem_of(db) {
        Ok(eb) => eb,
        Err(()) => return SmiCastSafety::MissingDescriptor,
    };
    let is_zst_ty = |ty: TypeId| -> Result<bool, ()> {
        lookup_desc(ty, local_table, global)
            .map(|d| d.layout.is_zst())
            .ok_or(())
    };
    // Only ZST/type-erased `*const ()` / `*const c_void` pointers are harmless here; byte-pointer
    // casts (`*const S <-> *const u8`) can observe or unpack the raw `u32` representation through
    // byte views or chained pointer casts, so disqualify structs involved in byte-pointer casts.
    if da.layout.is_zst() || db.layout.is_zst() {
        return SmiCastSafety::Safe;
    }
    if let Some(e) = ea {
        match is_zst_ty(e) {
            Ok(true) => return SmiCastSafety::Safe,
            Err(()) => return SmiCastSafety::MissingDescriptor,
            Ok(false) => {}
        }
    }
    if let Some(e) = eb {
        match is_zst_ty(e) {
            Ok(true) => return SmiCastSafety::Safe,
            Err(()) => return SmiCastSafety::MissingDescriptor,
            Ok(false) => {}
        }
    }
    if ea == Some(b) || eb == Some(a) || (ea.is_some() && ea == eb) {
        SmiCastSafety::Safe
    } else {
        SmiCastSafety::Unsafe
    }
}

fn is_flat_struct_candidate_for_smi_yield(
    id: TypeId,
    desc: &TypeDescriptor,
    audit: &TypeEscapeAudit,
) -> bool {
    let flat_escape_mask = TypeEscapeFlags::BOUNDARY_WALK
        .union(TypeEscapeFlags::REPR_C)
        .union(TypeEscapeFlags::STATIC_INIT)
        .union(TypeEscapeFlags::UNSAFE_CELL);
    desc.js.peeled == id
        && desc.abi() == NominalAbi::Rust
        && desc.boundary() == PinnedBoundary::None
        && desc.boundary_kind() == BoundaryKind::None
        && !desc.candidate().is_special_repr()
        && desc.iterator() == IteratorIdentity::None
        && desc.js.transparent.is_none()
        && !desc.js.crosses_transparent_union
        && desc.js.unsized_tail().is_none()
        && desc.js.is_indirect
        && desc.layout.is_sized()
        && !desc.layout.is_zst()
        && !desc.layout.has_own_drop()
        && !audit.intersects(id, flat_escape_mask)
}

fn is_plain_flat_leaf_for_smi_yield(
    ty: TypeId,
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
) -> bool {
    let Some(raw) = global_types.get(&ty) else {
        return false;
    };
    if raw.layout.is_zst()
        || !raw.layout.is_sized()
        || raw.js.is_indirect
        || raw.js.crosses_transparent_union
        || raw.boundary() != PinnedBoundary::None
        || raw.boundary_kind() != BoundaryKind::None
        || audit.intersects(ty, TypeEscapeFlags::UNSAFE_CELL)
    {
        return false;
    }
    if raw.candidate() == RepresentationCandidate::Box
        && raw.js.pointer_form() == Some(PointerForm::Thin)
        && !raw.layout.has_own_drop()
    {
        return true;
    }
    let peeled = peel_global(ty, global_types);
    let Some(desc) = global_types.get(&peeled) else {
        return false;
    };
    if desc.layout.is_zst()
        || !desc.layout.is_sized()
        || desc.js.is_indirect
        || desc.js.crosses_transparent_union
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
        || audit.intersects(peeled, TypeEscapeFlags::UNSAFE_CELL)
    {
        return false;
    }
    match &desc.kind {
        TypeKind::Float(FloatWidth::F64 | FloatWidth::F32)
        | TypeKind::Integer {
            width: IntWidth::W32,
            ..
        }
        | TypeKind::Bool => !desc.layout.needs_drop() && !desc.layout.has_own_drop(),
        TypeKind::Reference { .. } => desc.js.pointer_form() == Some(PointerForm::Thin),
        _ => false,
    }
}

/// Identifies small plain-leaf internal Rust structs (`1..=MAX_EMBEDDED_CHILD_LEAVES` direct leaf
/// fields) that appear directly by value as a field of another flattenable Rust struct whose
/// expanded property count fits within `MAX_FLAT_STRUCT_KEYS`.
fn collect_flat_embeddable_children(
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
) -> BTreeSet<TypeId> {
    let mut plain_child_leaf_counts: BTreeMap<TypeId, usize> = BTreeMap::new();
    for (&id, desc) in global_types {
        if !is_flat_struct_candidate_for_smi_yield(id, desc, audit) {
            continue;
        }
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        let mut leaves = 0usize;
        let mut all_plain = true;
        for f in fields {
            let Some(fdesc) = global_types.get(&f.ty) else {
                all_plain = false;
                break;
            };
            if fdesc.layout.is_zst() {
                continue;
            }
            if matches!(f.key, FieldKey::Transparent)
                || !is_plain_flat_leaf_for_smi_yield(f.ty, global_types, audit)
            {
                all_plain = false;
                break;
            }
            leaves += 1;
        }
        if all_plain && (1..=crate::plan::flat_fields::MAX_EMBEDDED_CHILD_LEAVES).contains(&leaves)
        {
            plain_child_leaf_counts.insert(id, leaves);
        }
    }
    if plain_child_leaf_counts.is_empty() {
        return BTreeSet::new();
    }

    let mut embeddable = BTreeSet::new();
    for (&parent_id, pdesc) in global_types {
        if !is_flat_struct_candidate_for_smi_yield(parent_id, pdesc, audit) {
            continue;
        }
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &pdesc.kind
        else {
            continue;
        };
        let mut non_zst_count = 0usize;
        let mut all_sized = true;
        for f in fields {
            let Some(fdesc) = global_types.get(&f.ty) else {
                all_sized = false;
                break;
            };
            if !fdesc.layout.is_sized() {
                all_sized = false;
                break;
            }
            if !fdesc.layout.is_zst() {
                non_zst_count += 1;
            }
        }
        if !all_sized || non_zst_count == 0 {
            continue;
        }
        for f in fields {
            if matches!(f.key, FieldKey::Transparent) || f.ty == parent_id {
                continue;
            }
            if let Some(&child_leaves) = plain_child_leaf_counts.get(&f.ty) {
                if non_zst_count.saturating_add(child_leaves).saturating_sub(1)
                    <= crate::plan::flat_fields::MAX_FLAT_STRUCT_KEYS
                {
                    embeddable.insert(f.ty);
                }
            }
        }
    }
    embeddable
}

/// Collects every type reachable by value inside any non-transparent / multi-field
/// `AdtKind::Union` (stopping at references, raw pointers, function pointers, slices, and
/// dynamic/foreign types) so `smi_u32_fields` and `split_i64_fields` never alter structs whose
/// layout may be reinterpreted by `pod_codec` or union byte views.
fn collect_union_by_value_types(
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
) -> BTreeSet<TypeId> {
    let mut stack: Vec<TypeId> = Vec::new();
    for (&ty, desc) in global_types {
        let TypeKind::Adt {
            kind: AdtKind::Union { fields, opaque, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        let non_zst_fields = fields
            .iter()
            .filter(|f| global_types.get(&f.ty).is_none_or(|d| !d.layout.is_zst()))
            .count();
        if *opaque || desc.js.transparent.is_none() || non_zst_fields > 1 {
            stack.push(ty);
        }
    }
    let mut out = BTreeSet::new();
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        out.insert(cur);
        let peeled = peel_global(cur, global_types);
        out.insert(peeled);
        if peeled != cur {
            stack.push(peeled);
        }
        let Some(desc) = global_types.get(&cur) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Array { element, .. } => stack.push(*element),
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. } => {
                stack.extend(elems.iter().copied());
            }
            TypeKind::Pattern(inner) => stack.push(*inner),
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|l| l.ty));
            }
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        stack.extend(v.fields.iter().map(|f| f.ty));
                    }
                }
                AdtKind::Opaque => {}
            },
            TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Slice(_)
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::FnDef { .. }
            | TypeKind::Opaque => {}
        }
    }
    out
}

fn is_u32_ty(
    ty: TypeId,
    local_table: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> bool {
    let (peeled, _) = peel_local_or_global(ty, local_table, global);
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
                let (peeled, _) = peel_local_or_global(cur_ty, local_table, global);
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
                    let (peeled, _) = peel_local_or_global(cur_ty, local_table, global);
                    on_field(peeled, field.as_u32());
                }
                downcast = false;
                cur_ty = *ty;
            }
            Projection::Index(_) | Projection::ConstantIndex { .. } => {
                downcast = false;
                let (peeled, _) = peel_local_or_global(cur_ty, local_table, global);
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
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::StrId;
    use mires_object::jir::semantic::{DefinitionId, LocalRole};
    use mires_object::jir::types::{
        FieldDescriptor, FieldIdx, IntFacts, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, StructMeta,
    };

    const U32: TypeId = TypeId(1);
    const NODE: TypeId = TypeId(2);

    fn make_types() -> (TypeTable, BTreeMap<TypeId, TypeDescriptor>) {
        let u32_desc = TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                ..JsFacts::plain(U32)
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
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![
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
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(NODE)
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
                        width: IntWidth::W32,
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
                        width: IntWidth::W32,
                    }),
                },
                &global,
            );
            scanner.record_use_assign(
                &local_place(1, U32),
                &Operand {
                    ty: U32,
                    kind: OperandKind::Constant(Constant::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                },
                &global,
            );
            scanner.record_use_assign(
                &Place {
                    local: LocalId(0),
                    projection: vec![Projection::Field {
                        field: FieldIdx(0),
                        ty: U32,
                    }],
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
                            width: IntWidth::W32,
                        },
                        ConstTree::Scalar {
                            bits: 0,
                            width: IntWidth::W32,
                        },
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
                        width: IntWidth::W32,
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
                    projection: vec![Projection::Field {
                        field: FieldIdx(0),
                        ty: U32,
                    }],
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

    #[test]
    fn bit31_rvalue_assign_selects_smi_fields_without_tainting_plain_counters() {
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
        ];

        let mut plain_state = SmiScanState::default();
        {
            let mut scanner = plain_state.for_function(&local, &locals);
            scanner.record_bit31_assign(&local_place(1, U32), false, &global);
            scanner.record_aggregate_operand(
                NODE,
                &Operand {
                    ty: U32,
                    kind: OperandKind::Copy(local_place(1, U32)),
                },
                &global,
            );
        }
        assert!(
            plain_state
                .select(&global, &TypeEscapeAudit::default())
                .is_empty(),
            "plain counter ops must not force smi_u32_fields"
        );

        let mut bit31_state = SmiScanState::default();
        {
            let mut scanner = bit31_state.for_function(&local, &locals);
            scanner.record_bit31_assign(&local_place(1, U32), true, &global);
            scanner.record_aggregate_operand(
                NODE,
                &Operand {
                    ty: U32,
                    kind: OperandKind::Copy(local_place(1, U32)),
                },
                &global,
            );
        }
        assert_eq!(
            bit31_state.select(&global, &TypeEscapeAudit::default()),
            BTreeSet::from([(NODE, 0), (NODE, 1)]),
            "bit-31-producing u32 op stored in struct should select smi_u32_fields"
        );
    }

    #[test]
    fn embedded_plain_leaf_child_yields_to_flat_fields_while_standalone_and_pinned_keep_smi() {
        const ID_TY: TypeId = TypeId(10);
        const ITEM_TY: TypeId = TypeId(11);
        const EXPORTED_CHILD: TypeId = TypeId(12);
        const EXPORTED_PARENT: TypeId = TypeId(13);
        const REPRC_CHILD: TypeId = TypeId(14);
        const REPRC_PARENT: TypeId = TypeId(15);

        let (mut local, mut global) = make_types();
        let make_u32_pair = |id: TypeId, hash: u64| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![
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
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(id)
            },
        };
        let make_parent = |id: TypeId, hash: u64, child: TypeId, abi: NominalAbi| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(1)),
                            ty: child,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(2)),
                            ty: U32,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(id)
            },
        };

        for desc in [
            make_u32_pair(ID_TY, 100),
            make_parent(ITEM_TY, 101, ID_TY, NominalAbi::Rust),
            make_u32_pair(EXPORTED_CHILD, 102),
            make_parent(EXPORTED_PARENT, 103, EXPORTED_CHILD, NominalAbi::Rust),
            make_u32_pair(REPRC_CHILD, 104),
            make_parent(REPRC_PARENT, 105, REPRC_CHILD, NominalAbi::C),
        ] {
            local.insert(desc.clone());
            global.insert(desc.id, desc);
        }

        let locals = vec![
            Local {
                role: LocalRole::Return,
                ty: NODE,
            },
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            },
        ];
        let mut state = SmiScanState::default();
        {
            let mut scanner = state.for_function(&local, &locals);
            scanner.record_bit31_assign(&local_place(1, U32), true, &global);
            for ty in [NODE, ID_TY, ITEM_TY, EXPORTED_CHILD, REPRC_CHILD] {
                scanner.record_aggregate_operand(
                    ty,
                    &Operand {
                        ty: U32,
                        kind: OperandKind::Copy(local_place(1, U32)),
                    },
                    &global,
                );
            }
        }

        let mut audit = TypeEscapeAudit::default();
        audit.mark_direct(EXPORTED_PARENT, TypeEscapeFlags::EXPORTED);
        let selected = state.select(&global, &audit);

        assert!(
            !selected.contains(&(ID_TY, 0)) && !selected.contains(&(ID_TY, 1)),
            "plain-leaf child ID_TY embedded in flattenable ITEM_TY must yield to FlatFieldsPlan: {selected:?}"
        );
        assert!(
            selected.contains(&(ITEM_TY, 1)),
            "direct u32 field on outer parent ITEM_TY can still use smi_u32_fields: {selected:?}"
        );
        assert!(
            selected.contains(&(NODE, 0)) && selected.contains(&(NODE, 1)),
            "standalone NODE must stay selected for smi_u32_fields: {selected:?}"
        );
        assert!(
            selected.contains(&(EXPORTED_CHILD, 0)) && selected.contains(&(EXPORTED_CHILD, 1)),
            "child embedded only in an EXPORTED parent must keep smi_u32_fields: {selected:?}"
        );
        assert!(
            selected.contains(&(REPRC_CHILD, 0)) && selected.contains(&(REPRC_CHILD, 1)),
            "child embedded only in a #[repr(C)] parent must keep smi_u32_fields: {selected:?}"
        );
    }

    #[test]
    fn structs_inside_multi_field_union_are_disqualified_from_smi_and_split_i64() {
        const U64: TypeId = TypeId(20);
        const UNION_CHILD: TypeId = TypeId(21);
        const PTR_TARGET: TypeId = TypeId(22);
        const PTR_TO_TARGET: TypeId = TypeId(23);
        const MULTI_UNION: TypeId = TypeId(24);
        const STANDALONE_I64: TypeId = TypeId(25);

        let (mut local, mut global) = make_types();
        let u64_desc = TypeDescriptor {
            id: U64,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W64,
                }),
                ..JsFacts::plain(U64)
            },
        };
        let make_mixed_struct = |id: TypeId, hash: u64| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(1)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(2)),
                            ty: U64,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(id)
            },
        };
        let mut ptr_desc = TypeDescriptor {
            id: PTR_TO_TARGET,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: PTR_TARGET,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(PTR_TO_TARGET),
        };
        ptr_desc.js.shape = JsShape::Pointer(PointerForm::Slot);

        let union_desc = TypeDescriptor {
            id: MULTI_UNION,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 204,
                },
                args: Vec::new(),
                abi: NominalAbi::C,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: StrId(0),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(1)),
                            ty: UNION_CHILD,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(2)),
                            ty: PTR_TO_TARGET,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(MULTI_UNION)
            },
        };

        for desc in [
            u64_desc,
            make_mixed_struct(UNION_CHILD, 201),
            make_mixed_struct(PTR_TARGET, 202),
            ptr_desc,
            union_desc,
            make_mixed_struct(STANDALONE_I64, 205),
        ] {
            local.insert(desc.clone());
            global.insert(desc.id, desc);
        }

        let locals = vec![
            Local {
                role: LocalRole::Return,
                ty: NODE,
            },
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            },
        ];
        let mut state = SmiScanState::default();
        {
            let mut scanner = state.for_function(&local, &locals);
            scanner.record_bit31_assign(&local_place(1, U32), true, &global);
            for ty in [UNION_CHILD, PTR_TARGET, STANDALONE_I64] {
                scanner.record_aggregate_operand(
                    ty,
                    &Operand {
                        ty: U32,
                        kind: OperandKind::Copy(local_place(1, U32)),
                    },
                    &global,
                );
            }
        }

        let audit = TypeEscapeAudit::default();
        let smi = state.select(&global, &audit);
        let split_i64 = state.select_split_i64_fields(&global, &audit);

        assert!(
            !smi.contains(&(UNION_CHILD, 0)) && !split_i64.contains(&(UNION_CHILD, 1)),
            "by-value struct inside multi-field union must be excluded from smi_u32 and split_i64: smi={smi:?}, split={split_i64:?}"
        );
        assert!(
            smi.contains(&(PTR_TARGET, 0)) && split_i64.contains(&(PTR_TARGET, 1)),
            "struct only behind a raw pointer field in a union must not be over-disqualified: smi={smi:?}, split={split_i64:?}"
        );
        assert!(
            smi.contains(&(STANDALONE_I64, 0)) && split_i64.contains(&(STANDALONE_I64, 1)),
            "standalone struct must stay eligible: smi={smi:?}, split={split_i64:?}"
        );
    }
}
