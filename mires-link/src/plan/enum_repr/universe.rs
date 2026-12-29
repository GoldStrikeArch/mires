//! Shared [`TypeLookup`], [`TypeLookupMut`], and [`TypeUniverse`] abstractions unifying
//! whole-program (`BTreeMap<TypeId, TypeDescriptor>` + `TypeEscapeAudit`) and ThinLTO dense
//! (`DenseTypeGraph` + `DenseAudit`) representation solvers.
//!
//! Monomorphizing the newtype-erasure and enum-representation solvers over [`TypeUniverse`]
//! ensures both pipelines execute the exact same soundness and classification rules while keeping
//! O(1) dense array indexing and zero-copy `Cow` descriptors on the ThinLTO path.

use std::collections::BTreeMap;

use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::TypeId;
use mires_object::jir::types::{
    AdtKind, EnumRepr, FieldDescriptor, FieldIdx, FieldKey, IntFacts, JsShape, PointerForm,
    SpecializedEnumRepr, TransparentField, TypeDescriptor, TypeKind, WireEnumRepr,
    MAX_TAGGED_INT_VARIANTS,
};

use crate::analysis::type_escape::{
    transparent_step, TypeCycleGuard, TypeEscapeAudit, TypeEscapeFlags,
};

/// Read-only type descriptor lookup shared by whole-program (`BTreeMap<TypeId, TypeDescriptor>`)
/// and ThinLTO dense (`DenseTypeGraph`) views.
pub(super) trait TypeLookup {
    /// Compact key into this descriptor table (`TypeId` for whole-program, dense `u32` index for
    /// ThinLTO). `Ord` on `Key` MUST be monotonic with `TypeId` order so deterministic tie-breaks
    /// match identically across both universes.
    type Key: Copy + Ord;

    fn key_of(&self, ty: TypeId) -> Option<Self::Key>;
    fn type_id(&self, key: Self::Key) -> TypeId;
    fn desc_by_key(&self, key: Self::Key) -> &TypeDescriptor;
    fn for_each_key(&self, f: impl FnMut(Self::Key));

    #[inline]
    fn get(&self, ty: TypeId) -> Option<&TypeDescriptor> {
        self.key_of(ty).map(|k| self.desc_by_key(k))
    }

    #[inline]
    fn is_zst(&self, ty: TypeId) -> bool {
        self.get(ty).is_some_and(|d| d.layout.is_zst())
    }

    /// Follows `desc.js.peeled` links to the canonical peeled `TypeId`, guarding against cycles.
    fn peel(&self, mut ty: TypeId) -> TypeId {
        let Some(first) = self.get(ty) else {
            return ty;
        };
        if first.js.peeled == ty {
            return ty;
        }
        let start = ty;
        ty = first.js.peeled;
        let Some(second) = self.get(ty) else {
            return ty;
        };
        if second.js.peeled == ty {
            return ty;
        }
        let mut seen = TypeCycleGuard::default();
        seen.insert(start);
        while seen.insert(ty) {
            let Some(desc) = self.get(ty) else {
                break;
            };
            if desc.js.peeled == ty {
                break;
            }
            ty = desc.js.peeled;
        }
        ty
    }

    fn single_non_zst_field(
        &self,
        fields: &IndexVec<FieldIdx, FieldDescriptor>,
    ) -> Option<(FieldIdx, TypeId)> {
        let mut found = None;
        for (idx, field) in fields.iter_enumerated() {
            if self.is_zst(field.ty) {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some((idx, field.ty));
        }
        found
    }

    fn is_uninhabited(&self, ty: TypeId) -> bool {
        self.is_uninhabited_at(ty, 0)
    }

    fn is_uninhabited_at(&self, ty: TypeId, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        let peeled = self.peel(ty);
        match self.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Never) => true,
            Some(TypeKind::Pattern(base)) => self.is_uninhabited_at(*base, depth + 1),
            Some(TypeKind::Tuple(elements)) => elements
                .iter()
                .any(|&e| self.is_uninhabited_at(e, depth + 1)),
            Some(TypeKind::Array { element, length }) => {
                *length > 0 && self.is_uninhabited_at(*element, depth + 1)
            }
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            }) => fields
                .iter()
                .any(|f| self.is_uninhabited_at(f.ty, depth + 1)),
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) => variants.iter().all(|variant| {
                variant
                    .fields
                    .iter()
                    .any(|f| self.is_uninhabited_at(f.ty, depth + 1))
            }),
            _ => false,
        }
    }

    /// Counts transparent + single-field-enum nesting depth across `2..=MAX_TAGGED_INT_VARIANTS`
    /// enums so inner enums (`Option<T>`, `Result<T, E>`, `TypeofUnion`, `TaggedInt`) are always
    /// decided strictly before any outer enum wrapping them (directly or through transparent
    /// wrappers).
    fn transparent_enum_depth(&self, ty: TypeId) -> u32 {
        let mut path = [TypeId(0); 16];
        self.transparent_enum_depth_at(ty, &mut path, 0)
    }

    fn transparent_enum_depth_at(&self, ty: TypeId, path: &mut [TypeId; 16], depth: usize) -> u32 {
        if depth >= path.len() || path[..depth].contains(&ty) {
            return 0;
        }
        let Some(desc) = self.get(ty) else {
            return 0;
        };
        path[depth] = ty;
        if let Some(next) = transparent_step(desc) {
            return 1 + self.transparent_enum_depth_at(next, path, depth + 1);
        }
        if let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        {
            if (2..=MAX_TAGGED_INT_VARIANTS).contains(&variants.len()) {
                let mut max_child: Option<u32> = None;
                for v in variants {
                    if let Some((_, inner)) = self.single_non_zst_field(&v.fields) {
                        let child_d = self.transparent_enum_depth_at(inner, path, depth + 1);
                        max_child = Some(max_child.map_or(child_d, |prev| prev.max(child_d)));
                    }
                }
                if let Some(child_d) = max_child {
                    return 1 + child_d;
                }
            }
        }
        0
    }
}

/// Mutable descriptor update interface for applying newtype erasures in place.
pub(super) trait TypeLookupMut: TypeLookup {
    fn desc_mut_by_key(&mut self, key: Self::Key) -> &mut TypeDescriptor;
}

/// Combined type-descriptor table + escape audit view used by the shared newtype-erasure and
/// enum-representation solvers.
pub(super) trait TypeUniverse: TypeLookup {
    type DecisionMap;

    fn is_enum_pinned(&self, key: Self::Key) -> bool;
    fn is_codec_only_exported_enum(&self, key: Self::Key) -> bool;
    fn is_newtype_or_enum_pinned(&self, key: Self::Key) -> bool;
    fn is_vtable_concrete(&self, key: Self::Key) -> bool;
    fn is_host_boundary(&self, key: Self::Key) -> bool;
    fn is_mutated(&self, key: Self::Key) -> bool;
    fn is_unsafe_cell(&self, key: Self::Key) -> bool;
    fn is_static_init(&self, key: Self::Key) -> bool;
    fn is_tagged_int_disqualified(&self, key: Self::Key) -> bool;

    fn new_decisions(&self) -> Self::DecisionMap;
    fn decision_by_key(
        decisions: &Self::DecisionMap,
        key: Self::Key,
    ) -> Option<SpecializedEnumRepr>;
    fn set_decision(decisions: &mut Self::DecisionMap, key: Self::Key, repr: SpecializedEnumRepr);
    fn for_each_decision(
        &self,
        decisions: &Self::DecisionMap,
        f: impl FnMut(Self::Key, TypeId, SpecializedEnumRepr),
    );

    #[inline]
    fn effective_repr(
        &self,
        key: Self::Key,
        desc: &TypeDescriptor,
        decisions: &Self::DecisionMap,
    ) -> Option<EnumRepr> {
        Self::decision_by_key(decisions, key)
            .map(EnumRepr::from)
            .or_else(|| desc.js.enum_repr().map(EnumRepr::from))
    }
}

impl TypeLookup for BTreeMap<TypeId, TypeDescriptor> {
    type Key = TypeId;

    #[inline]
    fn key_of(&self, ty: TypeId) -> Option<TypeId> {
        self.contains_key(&ty).then_some(ty)
    }

    #[inline]
    fn type_id(&self, key: TypeId) -> TypeId {
        key
    }

    #[inline]
    fn desc_by_key(&self, key: TypeId) -> &TypeDescriptor {
        &self[&key]
    }

    #[inline]
    fn get(&self, ty: TypeId) -> Option<&TypeDescriptor> {
        BTreeMap::get(self, &ty)
    }

    fn for_each_key(&self, mut f: impl FnMut(TypeId)) {
        for &id in self.keys() {
            f(id);
        }
    }
}

impl TypeLookupMut for BTreeMap<TypeId, TypeDescriptor> {
    #[inline]
    fn desc_mut_by_key(&mut self, key: TypeId) -> &mut TypeDescriptor {
        self.get_mut(&key).expect("key came from this BTreeMap")
    }
}

/// Whole-program [`TypeUniverse`] backed by `BTreeMap<TypeId, TypeDescriptor>` and
/// [`TypeEscapeAudit`].
pub(super) struct GlobalTypeUniverse<'a> {
    pub(super) types: &'a BTreeMap<TypeId, TypeDescriptor>,
    pub(super) audit: &'a TypeEscapeAudit,
}

impl TypeLookup for GlobalTypeUniverse<'_> {
    type Key = TypeId;

    #[inline]
    fn key_of(&self, ty: TypeId) -> Option<TypeId> {
        self.types.key_of(ty)
    }

    #[inline]
    fn type_id(&self, key: TypeId) -> TypeId {
        key
    }

    #[inline]
    fn desc_by_key(&self, key: TypeId) -> &TypeDescriptor {
        self.types.desc_by_key(key)
    }

    #[inline]
    fn get(&self, ty: TypeId) -> Option<&TypeDescriptor> {
        self.types.get(&ty)
    }

    fn for_each_key(&self, f: impl FnMut(TypeId)) {
        self.types.for_each_key(f);
    }
}

impl TypeUniverse for GlobalTypeUniverse<'_> {
    type DecisionMap = BTreeMap<TypeId, SpecializedEnumRepr>;

    #[inline]
    fn is_enum_pinned(&self, key: TypeId) -> bool {
        self.audit.is_enum_pinned(key)
    }

    #[inline]
    fn is_codec_only_exported_enum(&self, key: TypeId) -> bool {
        self.audit.has(key, TypeEscapeFlags::EXPORTED)
            && !self.audit.intersects(
                key,
                TypeEscapeFlags::HOST_BOUNDARY
                    | TypeEscapeFlags::REPR_C
                    | TypeEscapeFlags::UNLOWERED_REF,
            )
    }

    #[inline]
    fn is_newtype_or_enum_pinned(&self, key: TypeId) -> bool {
        self.audit.intersects(
            key,
            TypeEscapeFlags::ENUM_PINNED | TypeEscapeFlags::NEWTYPE_PINNED,
        )
    }

    #[inline]
    fn is_vtable_concrete(&self, key: TypeId) -> bool {
        self.audit.has(key, TypeEscapeFlags::VTABLE_CONCRETE)
    }

    #[inline]
    fn is_host_boundary(&self, key: TypeId) -> bool {
        self.audit.has(key, TypeEscapeFlags::HOST_BOUNDARY)
    }

    #[inline]
    fn is_mutated(&self, key: TypeId) -> bool {
        self.audit.has(key, TypeEscapeFlags::MUTATED)
    }

    #[inline]
    fn is_unsafe_cell(&self, key: TypeId) -> bool {
        self.audit.has(key, TypeEscapeFlags::UNSAFE_CELL)
    }

    #[inline]
    fn is_static_init(&self, key: TypeId) -> bool {
        self.audit.has(key, TypeEscapeFlags::STATIC_INIT)
    }

    #[inline]
    fn is_tagged_int_disqualified(&self, key: TypeId) -> bool {
        self.audit
            .has(key, TypeEscapeFlags::TAGGED_INT_DISQUALIFIED)
    }

    fn new_decisions(&self) -> Self::DecisionMap {
        BTreeMap::new()
    }

    #[inline]
    fn decision_by_key(decisions: &Self::DecisionMap, key: TypeId) -> Option<SpecializedEnumRepr> {
        decisions.get(&key).copied()
    }

    #[inline]
    fn set_decision(decisions: &mut Self::DecisionMap, key: TypeId, repr: SpecializedEnumRepr) {
        decisions.insert(key, repr);
    }

    fn for_each_decision(
        &self,
        decisions: &Self::DecisionMap,
        mut f: impl FnMut(TypeId, TypeId, SpecializedEnumRepr),
    ) {
        for (&id, &repr) in decisions {
            f(id, id, repr);
        }
    }
}

#[derive(Clone, Copy)]
enum PeeledShapeCopy {
    Plain,
    Int(IntFacts),
    Pointer(PointerForm),
    Enum(WireEnumRepr),
    UnsizedTail(TransparentField),
}

impl PeeledShapeCopy {
    fn from_shape(shape: &JsShape) -> Self {
        match *shape {
            JsShape::Plain | JsShape::PositionalFields(_) => Self::Plain,
            JsShape::Int(int) => Self::Int(int),
            JsShape::Pointer(pf) => Self::Pointer(pf),
            JsShape::Enum(repr) => Self::Enum(repr),
            JsShape::Coroutine { .. } => Self::Enum(WireEnumRepr::State),
            JsShape::UnsizedTail(tail) => Self::UnsizedTail(tail),
        }
    }

    fn into_js_shape(self) -> JsShape {
        match self {
            Self::Plain => JsShape::Plain,
            Self::Int(int) => JsShape::Int(int),
            Self::Pointer(pf) => JsShape::Pointer(pf),
            Self::Enum(repr) => JsShape::Enum(repr),
            Self::UnsizedTail(tail) => JsShape::UnsizedTail(tail),
        }
    }
}

/// Copyable snapshot of the peeled `JsFacts` fields copied from a transparent target onto its
/// wrapper, avoiding full `TypeDescriptor` clones during in-place erasure updates.
#[derive(Clone, Copy)]
pub(super) struct PeeledFactsCopy {
    peeled: TypeId,
    flags: u8,
    shape: PeeledShapeCopy,
}

impl PeeledFactsCopy {
    const IS_INDIRECT: u8 = 1 << 0;
    const NEEDS_CLONE: u8 = 1 << 1;
    const BYTE_ELEMENT: u8 = 1 << 2;
    const CROSSES_TRANSPARENT_UNION: u8 = 1 << 3;

    pub(super) fn from_desc(target: &TypeDescriptor) -> Self {
        let mut flags = 0u8;
        if target.js.is_indirect {
            flags |= Self::IS_INDIRECT;
        }
        if target.js.needs_clone {
            flags |= Self::NEEDS_CLONE;
        }
        if target.js.byte_element {
            flags |= Self::BYTE_ELEMENT;
        }
        if target.js.crosses_transparent_union {
            flags |= Self::CROSSES_TRANSPARENT_UNION;
        }
        Self {
            peeled: target.js.peeled,
            flags,
            shape: PeeledShapeCopy::from_shape(&target.js.shape),
        }
    }

    pub(super) fn apply_to(self, desc: &mut TypeDescriptor) {
        let crosses_union = desc.js.crosses_transparent_union
            || (self.flags & Self::CROSSES_TRANSPARENT_UNION) != 0;
        desc.js.peeled = self.peeled;
        desc.js.is_indirect = if crosses_union {
            false
        } else {
            (self.flags & Self::IS_INDIRECT) != 0
        };
        desc.js.needs_clone = (self.flags & Self::NEEDS_CLONE) != 0;
        desc.js.byte_element = (self.flags & Self::BYTE_ELEMENT) != 0;
        desc.js.crosses_transparent_union = crosses_union;
        desc.js.shape = self.shape.into_js_shape();
    }

    pub(super) fn apply_transparent_to(self, desc: &mut TypeDescriptor, tf: TransparentField) {
        desc.js.transparent = Some(tf);
        self.apply_to(desc);
        if let Some(fields) = desc.aggregate_fields_mut() {
            if let Some(field) = fields.get_mut(tf.field) {
                field.key = FieldKey::Transparent;
            }
        }
    }
}

/// Computes topological erasure depth for a candidate newtype so inner newtypes are applied
/// before outer newtypes wrapping them.
pub(super) fn newtype_chain_depth(
    start: TypeId,
    erasures: &BTreeMap<TypeId, TransparentField>,
    mut lookup_inner: impl FnMut(TypeId) -> Option<TypeId>,
) -> u32 {
    let mut cur = start;
    let mut depth = 0u32;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(cur) {
        let next = erasures
            .get(&cur)
            .map(|tf| tf.ty)
            .or_else(|| lookup_inner(cur));
        match next {
            Some(n) if n != cur => {
                depth += 1;
                cur = n;
            }
            _ => break,
        }
    }
    depth
}

/// Applies `erasures` to any [`TypeLookupMut`] universe before enum niche selection so
/// `Option<Newtype>` observes the exact peeled inner type.
pub(super) fn apply_newtype_erasures_in<T: TypeLookupMut>(
    types: &mut T,
    erasures: &BTreeMap<TypeId, TransparentField>,
) {
    let mut ordered: Vec<(u32, TypeId, TransparentField)> = erasures
        .iter()
        .map(|(&id, &tf)| {
            let depth =
                newtype_chain_depth(id, erasures, |t| types.get(t).and_then(transparent_step));
            (depth, id, tf)
        })
        .collect();
    ordered.sort_by_key(|&(d, id, _)| (d, id));

    for (_, id, tf) in ordered {
        let target_peeled = types.peel(tf.ty);
        let Some(target_facts) = types.get(target_peeled).map(PeeledFactsCopy::from_desc) else {
            continue;
        };
        if let Some(key) = types.key_of(id) {
            target_facts.apply_transparent_to(types.desc_mut_by_key(key), tf);
        }
    }

    // Cascade `peeled` + facts on any pre-existing outer transparent / `Pattern` wrappers.
    let mut wrapper_keys: Vec<T::Key> = Vec::new();
    types.for_each_key(|key| {
        let desc = types.desc_by_key(key);
        if desc.js.peeled != desc.id {
            wrapper_keys.push(key);
        }
    });
    for key in wrapper_keys {
        let id = types.type_id(key);
        let new_peeled = types.peel(id);
        if types.desc_by_key(key).js.peeled != new_peeled {
            if let Some(target_facts) = types.get(new_peeled).map(PeeledFactsCopy::from_desc) {
                target_facts.apply_to(types.desc_mut_by_key(key));
            }
        }
    }
}
