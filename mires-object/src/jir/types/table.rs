//! Copy-on-write [`TypeTable`] storage, link-time specialization overlays, and type query helpers.

use std::collections::BTreeSet;
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::super::verify::VerifyError;
use super::{
    AdtKind, EnumRepr, FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntRepr, PointerForm,
    SpecializedEnumRepr, TransparentField, TypeDescriptor, TypeId, TypeKind, VariantDescriptor,
    VariantIdx,
};

/// Zero-cost `BuildHasher` for pre-hashed [`TypeId`] (`u128`) keys and dense `usize` indices.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct BuildIdentityHasher;

#[derive(Default)]
pub(super) struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut acc = self.0;
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            acc ^= u64::from_le_bytes(buf);
        }
        self.0 = acc;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 ^= i;
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.0 ^= (i as u64) ^ ((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        // Mix dense base indices so SwissTable's top-7-bit h2 tag stays distributed.
        self.0 ^= (i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl BuildHasher for BuildIdentityHasher {
    type Hasher = IdentityHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        IdentityHasher(0)
    }
}

#[expect(
    clippy::disallowed_types,
    reason = "private O(1) TypeId lookup/overlay map inside TypeTable; never serialized or iterated for emission"
)]
pub(super) type TypeIdMap<V> = std::collections::HashMap<TypeId, V, BuildIdentityHasher>;

#[expect(
    clippy::disallowed_types,
    reason = "private O(1) base-index override map inside TypeTable; never serialized or iterated for emission"
)]
pub(super) type OverrideMap = std::collections::HashMap<usize, TypeDescriptor, BuildIdentityHasher>;

#[expect(clippy::disallowed_types, reason = "constructs private O(1) TypeIdMap")]
#[inline]
fn new_type_id_map<V>() -> TypeIdMap<V> {
    std::collections::HashMap::with_hasher(BuildIdentityHasher)
}

#[expect(
    clippy::disallowed_types,
    reason = "constructs private O(1) TypeIdMap with capacity"
)]
#[inline]
fn type_id_map_with_capacity<V>(capacity: usize) -> TypeIdMap<V> {
    std::collections::HashMap::with_capacity_and_hasher(capacity, BuildIdentityHasher)
}

#[expect(
    clippy::disallowed_types,
    reason = "constructs private O(1) OverrideMap"
)]
#[inline]
fn new_override_map() -> OverrideMap {
    std::collections::HashMap::with_hasher(BuildIdentityHasher)
}

fn remove_specialized_enum_repr(
    slot: &mut Option<Arc<TypeIdMap<SpecializedEnumRepr>>>,
    id: TypeId,
) {
    if let Some(specs) = slot.as_mut() {
        if specs.contains_key(&id) {
            let map = Arc::make_mut(specs);
            map.remove(&id);
            if map.is_empty() {
                *slot = None;
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct TypeTableBase {
    pub(super) entries: Vec<TypeDescriptor>,
    pub(super) by_id: TypeIdMap<usize>,
}

/// Deterministic insertion-order iterator over a [`TypeTable`]'s base (with sparse overrides
/// applied) and appended delta entries.
#[derive(Clone, Debug)]
pub struct TypeTableIter<'a> {
    base: &'a [TypeDescriptor],
    base_front: usize,
    base_back: usize,
    extra: std::slice::Iter<'a, TypeDescriptor>,
    override_bits: &'a [u64],
    overrides: Option<&'a OverrideMap>,
}

impl<'a> Iterator for TypeTableIter<'a> {
    type Item = &'a TypeDescriptor;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.base_front < self.base_back {
            let idx = self.base_front;
            self.base_front += 1;
            if !self.override_bits.is_empty()
                && (self.override_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
            {
                if let Some(overridden) = self.overrides.and_then(|map| map.get(&idx)) {
                    return Some(overridden);
                }
            }
            return Some(&self.base[idx]);
        }
        self.extra.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = (self.base_back - self.base_front) + self.extra.len();
        (len, Some(len))
    }
}

impl<'a> DoubleEndedIterator for TypeTableIter<'a> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if let Some(desc) = self.extra.next_back() {
            return Some(desc);
        }
        if self.base_front < self.base_back {
            self.base_back -= 1;
            let idx = self.base_back;
            if !self.override_bits.is_empty()
                && (self.override_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
            {
                if let Some(overridden) = self.overrides.and_then(|map| map.get(&idx)) {
                    return Some(overridden);
                }
            }
            return Some(&self.base[idx]);
        }
        None
    }
}

impl ExactSizeIterator for TypeTableIter<'_> {
    #[inline]
    fn len(&self) -> usize {
        (self.base_back - self.base_front) + self.extra.len()
    }
}

impl std::iter::FusedIterator for TypeTableIter<'_> {}

/// The type table: every descriptor of one object, keyed by [`TypeId`].
///
/// Entries live in a shared [`Arc`] base with O(1) lookup (`by_id`) and are sorted by [`TypeId`] on
/// serialization so object files remain canonical. Cloning shares the base and overlays in O(1);
/// mutations on a shared clone record appended types in `extra` and mutated base descriptors in
/// `overrides` (guarded by `override_bits`) without copying the base table.
///
/// Link-time enum representation specializations (`specialized_enum_reprs`, `sentinel_none`, and
/// `err_box_ctor`) live in non-serialized overlay fields populated by `mires-link`'s `enum_repr`
/// pass.
#[derive(Debug)]
pub struct TypeTable {
    pub(super) base: Arc<TypeTableBase>,
    pub(super) extra: Vec<TypeDescriptor>,
    pub(super) extra_by_id: TypeIdMap<usize>,
    /// Dense bitset (1 bit per `base.entries` index) flagging overridden base entries.
    /// Empty iff `overrides` is `None`; `base.entries` never grows while non-empty.
    pub(super) override_bits: Vec<u64>,
    /// Sparse overrides for `get_mut`/`replace` on base entries when `base` is shared,
    /// keyed by `base.entries` index and wrapped in `Arc` for O(1) cloning.
    pub(super) overrides: Option<Arc<OverrideMap>>,
    /// Link-time specialized enum representations (`NullNiche`, `IntTag`, `SentinelNiche`,
    /// `ErrBox`), never serialized in `.o` files; wrapped in `Arc` for O(1) cloning.
    pub(super) specialized_enum_reprs: Option<Arc<TypeIdMap<SpecializedEnumRepr>>>,
    /// Link-time private module-scope sentinel binding (`const $sn = {};`) used by
    /// [`SpecializedEnumRepr::SentinelNiche`], never serialized in `.o` files.
    sentinel_none: Option<String>,
    /// Link-time private module-scope constructor (`function $er(e){this._0=e}`) used by
    /// [`SpecializedEnumRepr::ErrBox`], never serialized in `.o` files.
    err_box_ctor: Option<String>,
}

impl Default for TypeTable {
    fn default() -> Self {
        Self {
            base: Arc::new(TypeTableBase::default()),
            extra: Vec::new(),
            extra_by_id: new_type_id_map(),
            override_bits: Vec::new(),
            overrides: None,
            specialized_enum_reprs: None,
            sentinel_none: None,
            err_box_ctor: None,
        }
    }
}

impl Clone for TypeTable {
    fn clone(&self) -> Self {
        let (extra, extra_by_id) = if self.extra.is_empty() {
            (Vec::new(), new_type_id_map())
        } else {
            (self.extra.clone(), self.extra_by_id.clone())
        };
        Self {
            base: Arc::clone(&self.base),
            extra,
            extra_by_id,
            override_bits: self.override_bits.clone(),
            overrides: self.overrides.clone(),
            specialized_enum_reprs: self.specialized_enum_reprs.clone(),
            sentinel_none: self.sentinel_none.clone(),
            err_box_ctor: self.err_box_ctor.clone(),
        }
    }
}

impl PartialEq for TypeTable {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len()
            || !self.specialized_enum_reprs_eq(other)
            || self.sentinel_none != other.sentinel_none
            || self.err_box_ctor != other.err_box_ctor
        {
            return false;
        }
        let same_overrides = match (&self.overrides, &other.overrides) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        if Arc::ptr_eq(&self.base, &other.base)
            && self.extra.is_empty()
            && other.extra.is_empty()
            && same_overrides
        {
            return true;
        }
        self.iter().all(|desc| other.get(desc.id) == Some(desc))
    }
}

impl Eq for TypeTable {}

impl Serialize for TypeTable {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut refs: Vec<&TypeDescriptor> = self.iter().collect();
        refs.sort_by_key(|descriptor| descriptor.id);
        let mut seq = serializer.serialize_seq(Some(refs.len()))?;
        for descriptor in refs {
            seq.serialize_element(descriptor)?;
        }
        seq.end()
    }
}

impl<'de> Deserialize<'de> for TypeTable {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::<TypeDescriptor>::deserialize(deserializer).map(Self::from_vec)
    }
}

impl From<Vec<TypeDescriptor>> for TypeTable {
    /// Builds a table in O(N), deduplicating by id (first occurrence wins).
    fn from(descriptors: Vec<TypeDescriptor>) -> Self {
        Self::from_vec(descriptors)
    }
}

impl From<TypeTable> for Vec<TypeDescriptor> {
    fn from(mut table: TypeTable) -> Self {
        table.materialize_unique();
        let mut entries = Arc::try_unwrap(table.base)
            .expect("invariant: materialize_unique leaves base uniquely owned")
            .entries;
        entries.sort_by_key(|descriptor| descriptor.id);
        entries
    }
}

/// How deeply [`TypeTable::visit_types`] descends through a type graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TypeWalk {
    /// Structural by-value containment only (stops at references/raw pointers and skips `Adt::args`).
    ByValue,
    /// Descends through references and raw pointers, but skips unstored `Adt::args`.
    ThroughPointers,
    /// Descends through references, raw pointers, and `Adt::args` (e.g. `PhantomData<T>`).
    WithAdtArgs,
}

impl TypeTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a table from `entries` in O(N), keeping the first occurrence of each [`TypeId`].
    ///
    /// Preserves the input order of unique entries, so deserializing a canonically sorted table
    /// keeps its sorted order without re-sorting.
    pub fn from_vec(mut entries: Vec<TypeDescriptor>) -> Self {
        let mut by_id = type_id_map_with_capacity(entries.len());
        let mut write = 0usize;
        for read in 0..entries.len() {
            let id = entries[read].id;
            if let std::collections::hash_map::Entry::Vacant(slot) = by_id.entry(id) {
                slot.insert(write);
                if write != read {
                    entries.swap(write, read);
                }
                write += 1;
            }
        }
        entries.truncate(write);
        Self {
            base: Arc::new(TypeTableBase { entries, by_id }),
            extra: Vec::new(),
            extra_by_id: new_type_id_map(),
            override_bits: Vec::new(),
            overrides: None,
            specialized_enum_reprs: None,
            sentinel_none: None,
            err_box_ctor: None,
        }
    }

    fn specialized_enum_reprs_eq(&self, other: &Self) -> bool {
        match (&self.specialized_enum_reprs, &other.specialized_enum_reprs) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        }
    }

    #[inline]
    pub(super) fn has_override(&self, base_idx: usize) -> bool {
        !self.override_bits.is_empty()
            && (self.override_bits[base_idx >> 6] & (1u64 << (base_idx & 63))) != 0
    }

    fn set_override(&mut self, base_idx: usize, descriptor: TypeDescriptor) -> &mut TypeDescriptor {
        if self.override_bits.is_empty() {
            self.override_bits
                .resize(self.base.entries.len().div_ceil(64), 0);
        }
        self.override_bits[base_idx >> 6] |= 1u64 << (base_idx & 63);
        let overrides = Arc::make_mut(
            self.overrides
                .get_or_insert_with(|| Arc::new(new_override_map())),
        );
        overrides.insert(base_idx, descriptor);
        overrides
            .get_mut(&base_idx)
            .expect("invariant: override just inserted")
    }

    fn materialize_unique(&mut self) {
        let base = Arc::make_mut(&mut self.base);
        if let Some(overrides_arc) = self.overrides.take() {
            match Arc::try_unwrap(overrides_arc) {
                Ok(overrides) => {
                    for (idx, desc) in overrides {
                        if let Some(slot) = base.entries.get_mut(idx) {
                            *slot = desc;
                        }
                    }
                }
                Err(shared) => {
                    for (&idx, desc) in shared.iter() {
                        if let Some(slot) = base.entries.get_mut(idx) {
                            *slot = desc.clone();
                        }
                    }
                }
            }
        }
        self.override_bits = Vec::new();
        if !self.extra.is_empty() {
            let extra = std::mem::take(&mut self.extra);
            base.entries.reserve(extra.len());
            base.by_id.reserve(extra.len());
            for desc in extra {
                let idx = base.entries.len();
                base.by_id.insert(desc.id, idx);
                base.entries.push(desc);
            }
            self.extra_by_id = new_type_id_map();
        }
    }

    /// Merges any pending overrides and delta entries into `base` so subsequent lookups hit a
    /// single table with zero overlay overhead. No-op when no overlay entries exist.
    pub fn compact_base(&mut self) {
        if self.overrides.is_some() || !self.extra.is_empty() {
            self.materialize_unique();
        }
    }

    /// Inserts `descriptor` unless its id is present. Returns whether it was inserted.
    pub fn insert(&mut self, descriptor: TypeDescriptor) -> bool {
        let id = descriptor.id;
        if self.contains(id) {
            return false;
        }
        if self.extra.is_empty() && self.overrides.is_none() {
            if let Some(base) = Arc::get_mut(&mut self.base) {
                let index = base.entries.len();
                base.entries.push(descriptor);
                base.by_id.insert(id, index);
                return true;
            }
        }
        let index = self.extra.len();
        self.extra.push(descriptor);
        self.extra_by_id.insert(id, index);
        true
    }

    /// Replaces the descriptor stored under `descriptor.id`, or inserts it.
    ///
    /// The encoder inserts an opaque placeholder before walking a recursive type and replaces it
    /// with the finished descriptor afterwards.
    pub fn replace(&mut self, descriptor: TypeDescriptor) {
        let id = descriptor.id;
        if let Some(&base_idx) = self.base.by_id.get(&id) {
            if !self.has_override(base_idx) {
                if let Some(base) = Arc::get_mut(&mut self.base) {
                    base.entries[base_idx] = descriptor;
                    return;
                }
            }
            self.set_override(base_idx, descriptor);
            return;
        }
        if !self.extra_by_id.is_empty() {
            if let Some(&index) = self.extra_by_id.get(&id) {
                self.extra[index] = descriptor;
                return;
            }
        }
        let inserted = self.insert(descriptor);
        debug_assert!(inserted);
    }

    /// Removes the descriptor stored under `id`. Returns whether one was there.
    ///
    /// The encoder rolls back the descriptors one failed item inserted, so a placeholder it left
    /// behind never masquerades as a finished descriptor for the next item.
    pub fn remove(&mut self, id: TypeId) -> bool {
        if !self.contains(id) {
            return false;
        }
        self.materialize_unique();
        let base = Arc::get_mut(&mut self.base)
            .expect("invariant: materialize_unique leaves base uniquely owned");
        let Some(index) = base.by_id.remove(&id) else {
            return false;
        };
        base.entries.swap_remove(index);
        if let Some(moved) = base.entries.get(index) {
            base.by_id.insert(moved.id, index);
        }
        remove_specialized_enum_repr(&mut self.specialized_enum_reprs, id);
        true
    }

    /// Truncates the type table to `len` entries, removing popped descriptors from the lookup
    /// index and `specialized_enum_reprs` overlay, and clearing `sentinel_none` when
    /// `clear_sentinel` is set.
    pub fn truncate(&mut self, len: usize, clear_sentinel: bool) {
        self.truncate_with_err_box(len, clear_sentinel, false);
    }

    pub fn truncate_with_err_box(&mut self, len: usize, clear_sentinel: bool, clear_err_box: bool) {
        let base_len = self.base.entries.len();
        if len >= base_len {
            let new_extra_len = len - base_len;
            if new_extra_len < self.extra.len() {
                for descriptor in self.extra.drain(new_extra_len..) {
                    self.extra_by_id.remove(&descriptor.id);
                    remove_specialized_enum_repr(&mut self.specialized_enum_reprs, descriptor.id);
                }
            }
        } else {
            self.materialize_unique();
            let base = Arc::get_mut(&mut self.base)
                .expect("invariant: materialize_unique leaves base uniquely owned");
            for descriptor in base.entries.drain(len..) {
                base.by_id.remove(&descriptor.id);
                remove_specialized_enum_repr(&mut self.specialized_enum_reprs, descriptor.id);
            }
        }
        if clear_sentinel {
            self.sentinel_none = None;
        }
        if clear_err_box {
            self.err_box_ctor = None;
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.base.entries.len() + self.extra.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.base.entries.is_empty() && self.extra.is_empty()
    }

    /// Iterates over all stored descriptors in deterministic insertion order (with any sparse
    /// overrides applied).
    pub fn iter(&self) -> TypeTableIter<'_> {
        TypeTableIter {
            base: &self.base.entries,
            base_front: 0,
            base_back: self.base.entries.len(),
            extra: self.extra.iter(),
            override_bits: &self.override_bits,
            overrides: self.overrides.as_deref(),
        }
    }

    /// Iterates over stored descriptors starting from position `start`.
    pub fn iter_from(&self, start: usize) -> TypeTableIter<'_> {
        let base_len = self.base.entries.len();
        if start <= base_len {
            TypeTableIter {
                base: &self.base.entries,
                base_front: start,
                base_back: base_len,
                extra: self.extra.iter(),
                override_bits: &self.override_bits,
                overrides: self.overrides.as_deref(),
            }
        } else {
            let extra_start = (start - base_len).min(self.extra.len());
            TypeTableIter {
                base: &[],
                base_front: 0,
                base_back: 0,
                extra: self.extra[extra_start..].iter(),
                override_bits: &[],
                overrides: None,
            }
        }
    }

    /// Returns the descriptor at insertion position `index`, if in bounds.
    #[inline]
    pub fn get_at(&self, index: usize) -> Option<&TypeDescriptor> {
        let base_len = self.base.entries.len();
        if index < base_len {
            if self.has_override(index) {
                if let Some(overridden) = self.overrides.as_deref().and_then(|map| map.get(&index))
                {
                    return Some(overridden);
                }
            }
            Some(&self.base.entries[index])
        } else {
            self.extra.get(index - base_len)
        }
    }

    /// Mutable access to descriptors for link-time representation specialization.
    pub fn descriptors_mut(&mut self) -> &mut [TypeDescriptor] {
        self.materialize_unique();
        &mut Arc::get_mut(&mut self.base)
            .expect("invariant: materialize_unique leaves base uniquely owned")
            .entries
    }

    pub fn ids(&self) -> impl DoubleEndedIterator<Item = TypeId> + ExactSizeIterator + '_ {
        self.iter().map(|descriptor| descriptor.id)
    }

    #[inline]
    pub fn contains(&self, id: TypeId) -> bool {
        self.base.by_id.contains_key(&id)
            || (!self.extra_by_id.is_empty() && self.extra_by_id.contains_key(&id))
    }

    #[inline]
    pub fn get(&self, id: TypeId) -> Option<&TypeDescriptor> {
        if let Some(&idx) = self.base.by_id.get(&id) {
            if !self.override_bits.is_empty()
                && (self.override_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
            {
                return self.overrides.as_deref().and_then(|map| map.get(&idx));
            }
            return Some(&self.base.entries[idx]);
        }
        if !self.extra_by_id.is_empty() {
            return self.extra_by_id.get(&id).map(|&i| &self.extra[i]);
        }
        None
    }

    /// Mutable lookup by type id for link-time representation specialization.
    pub fn get_mut(&mut self, id: TypeId) -> Option<&mut TypeDescriptor> {
        if let Some(&base_idx) = self.base.by_id.get(&id) {
            if self.has_override(base_idx) {
                let overrides = Arc::make_mut(
                    self.overrides
                        .as_mut()
                        .expect("invariant: override bit set implies overrides map exists"),
                );
                return overrides.get_mut(&base_idx);
            }
            if Arc::get_mut(&mut self.base).is_some() {
                let base = Arc::get_mut(&mut self.base)
                    .expect("invariant: base just verified uniquely owned");
                return Some(&mut base.entries[base_idx]);
            }
            let cloned = self.base.entries[base_idx].clone();
            return Some(self.set_override(base_idx, cloned));
        }
        if !self.extra_by_id.is_empty() {
            if let Some(&index) = self.extra_by_id.get(&id) {
                return Some(&mut self.extra[index]);
            }
        }
        None
    }

    /// The descriptor of `id`, or a verify error naming `context`.
    #[inline]
    pub fn require(&self, id: TypeId, context: &str) -> Result<&TypeDescriptor, VerifyError> {
        self.get(id)
            .ok_or_else(|| VerifyError::missing_type(id, context))
    }

    // Query helpers answered from stored facts. Each returns a conservative default for an
    // unknown id (not indirect, no clone, no enum, no int) so lowering stays total; `verify`
    // rejects unknown ids before lowering ever runs.

    /// Whether a reference to a place of this type is the place's own JS value. See
    /// [`super::JsFacts::is_indirect`].
    #[inline]
    pub fn is_indirect(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.is_indirect)
    }

    /// Whether `Operand::Copy` has to clone. See [`super::JsFacts::needs_clone`].
    #[inline]
    pub fn needs_clone(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.needs_clone)
    }

    /// Whether the type occupies no space (`undefined` in JavaScript).
    #[inline]
    pub fn is_zst(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.layout.is_zst())
    }

    /// The type with every transparent wrapper peeled off. See [`super::JsFacts::peeled`].
    #[inline]
    pub fn peeled(&self, id: TypeId) -> TypeId {
        self.get(id).map_or(id, |descriptor| descriptor.js.peeled)
    }

    /// The transparent field of the type, if it has one.
    #[inline]
    pub fn transparent_field(&self, id: TypeId) -> Option<TransparentField> {
        self.get(id)
            .and_then(|descriptor| descriptor.js.transparent)
    }

    /// Whether a union is among the transparent wrappers of the type.
    #[inline]
    pub fn crosses_transparent_union(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.crosses_transparent_union)
    }

    /// Effective link-time enum representation for `id` (checking the link-time specialization
    /// overlay first, then falling back to the wire representation), or `None` for a non-enum.
    #[inline]
    pub fn enum_repr(&self, id: TypeId) -> Option<EnumRepr> {
        if let Some(specs) = self.specialized_enum_reprs.as_deref() {
            if let Some(&spec) = specs.get(&id) {
                return Some(EnumRepr::Specialized(spec));
            }
        }
        self.get(id)
            .and_then(|descriptor| descriptor.js.enum_repr())
            .map(EnumRepr::Wire)
    }

    /// Returns the link-time specialized enum representation installed for `id`, if any.
    #[inline]
    pub fn specialized_enum_repr(&self, id: TypeId) -> Option<SpecializedEnumRepr> {
        self.specialized_enum_reprs
            .as_deref()
            .and_then(|specs| specs.get(&id).copied())
    }

    /// Installs a link-time specialized enum representation for `id` in the non-serialized
    /// overlay.
    pub fn set_specialized_enum_repr(&mut self, id: TypeId, repr: SpecializedEnumRepr) {
        if let Some(specs) = self.specialized_enum_reprs.as_deref() {
            if specs.get(&id) == Some(&repr) {
                return;
            }
        }
        Arc::make_mut(
            self.specialized_enum_reprs
                .get_or_insert_with(|| Arc::new(new_type_id_map())),
        )
        .insert(id, repr);
    }

    /// Clears any link-time specialized enum representation for `id`.
    pub fn clear_specialized_enum_repr(&mut self, id: TypeId) {
        remove_specialized_enum_repr(&mut self.specialized_enum_reprs, id);
    }

    /// Link-time module-scope sentinel identifier for [`SpecializedEnumRepr::SentinelNiche`], if
    /// active.
    pub fn sentinel_none(&self) -> Option<&str> {
        self.sentinel_none.as_deref()
    }

    /// Sets the link-time module-scope sentinel identifier for
    /// [`SpecializedEnumRepr::SentinelNiche`].
    pub fn set_sentinel_none(&mut self, name: Option<String>) {
        self.sentinel_none = name;
    }

    /// Link-time module-scope constructor identifier for [`SpecializedEnumRepr::ErrBox`], if
    /// active.
    pub fn err_box_ctor(&self) -> Option<&str> {
        self.err_box_ctor.as_deref()
    }

    /// Sets the link-time module-scope constructor identifier for [`SpecializedEnumRepr::ErrBox`].
    pub fn set_err_box_ctor(&mut self, name: Option<String>) {
        self.err_box_ctor = name;
    }

    /// Whether the type is an enum whose JavaScript value is a primitive (a number or a string),
    /// derived from [`Self::enum_repr`] and `!layout.is_zst()`.
    #[inline]
    pub fn is_primitive_enum(&self, id: TypeId) -> bool {
        let Some(descriptor) = self.get(id) else {
            return false;
        };
        if descriptor.layout.is_zst() {
            return false;
        }
        let repr = self
            .specialized_enum_reprs
            .as_deref()
            .and_then(|specs| specs.get(&id).copied().map(EnumRepr::Specialized))
            .or_else(|| descriptor.js.enum_repr().map(EnumRepr::Wire));
        repr.is_some_and(EnumRepr::is_primitive)
    }

    /// The integer facts (`signed`, `width`) of an integer type, or `None`.
    #[inline]
    pub fn int_facts(&self, id: TypeId) -> Option<IntFacts> {
        self.get(id).and_then(|descriptor| descriptor.js.int())
    }

    /// The signedness and bit width of an integer type (`(signed, bits)`), or `None`.
    #[inline]
    pub fn int_info(&self, id: TypeId) -> Option<(bool, u32)> {
        self.int_facts(id).map(|int| (int.signed, int.bits()))
    }

    /// The JavaScript representation of an integer type. Non-integers report
    /// [`IntRepr::Number`], which is what `bool`, `char` and the floats all are.
    #[inline]
    pub fn int_repr(&self, id: TypeId) -> IntRepr {
        self.int_facts(id).map_or(IntRepr::Number, IntFacts::repr)
    }

    /// The unsized tail of a struct that has one.
    #[inline]
    pub fn unsized_tail(&self, id: TypeId) -> Option<TransparentField> {
        self.get(id)
            .and_then(|descriptor| descriptor.js.unsized_tail())
    }

    /// Whether the type is a one-byte element.
    #[inline]
    pub fn byte_element(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.byte_element)
    }

    /// Whether the type satisfies `core::marker::Freeze` (contains no `UnsafeCell` outside
    /// indirection). Fail-closed (`false`) for unknown type IDs.
    #[inline]
    pub fn is_freeze(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.is_freeze)
    }

    /// The JavaScript shape of a pointer type.
    #[inline]
    pub fn pointer_form(&self, id: TypeId) -> Option<PointerForm> {
        self.get(id)
            .and_then(|descriptor| descriptor.js.pointer_form())
    }

    /// For a reference or raw pointer type (after peeling transparent wrappers), returns
    /// `(pointee, mutable, is_raw)`.
    pub fn ptr_info(&self, ty: TypeId) -> Option<(TypeId, bool, bool)> {
        let peeled = self.peeled(ty);
        match self.get(peeled)?.kind {
            TypeKind::Reference { pointee, mutable } => Some((pointee, mutable, false)),
            TypeKind::RawPointer { pointee, mutable } => Some((pointee, mutable, true)),
            _ => None,
        }
    }

    /// The pointee type of a reference or raw pointer type, after peeling transparent wrappers.
    pub fn pointee(&self, ty: TypeId) -> Option<TypeId> {
        self.ptr_info(ty).map(|(pointee, _, _)| pointee)
    }

    /// Visits `ty` and every transitively reachable type in DFS pre-order according to `walk`,
    /// guarding against recursive type cycles.
    pub fn visit_types(&self, ty: TypeId, walk: TypeWalk, f: &mut impl FnMut(TypeId)) {
        let follow_ptrs = matches!(walk, TypeWalk::ThroughPointers | TypeWalk::WithAdtArgs);
        let follow_adt_args = matches!(walk, TypeWalk::WithAdtArgs);
        let mut seen = BTreeSet::new();
        let mut stack = vec![ty];
        while let Some(current) = stack.pop() {
            if !seen.insert(current) {
                continue;
            }
            f(current);
            let Some(descriptor) = self.get(current) else {
                continue;
            };
            match &descriptor.kind {
                TypeKind::Tuple(elements) => {
                    for &elem in elements.iter().rev() {
                        stack.push(elem);
                    }
                }
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Pattern(element) => stack.push(*element),
                TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                    if follow_ptrs {
                        stack.push(*pointee);
                    }
                }
                TypeKind::Adt { args, kind, .. } => {
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            for field in fields.iter().rev() {
                                stack.push(field.ty);
                            }
                        }
                        AdtKind::Enum { variants, .. } => {
                            for variant in variants.iter().rev() {
                                for field in variant.fields.iter().rev() {
                                    stack.push(field.ty);
                                }
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                    if follow_adt_args {
                        for &arg in args.iter().rev() {
                            stack.push(arg);
                        }
                    }
                }
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    for &upvar in upvars.iter().rev() {
                        stack.push(upvar);
                    }
                }
                TypeKind::Coroutine(coro) => {
                    for saved in coro.saved_locals.iter().rev() {
                        stack.push(saved.ty);
                    }
                    for &upvar in coro.upvars.iter().rev() {
                        stack.push(upvar);
                    }
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Opaque
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Foreign(_) => {}
            }
        }
    }

    /// The variants of an [`AdtKind::Enum`]; empty for structs, unions, coroutines, and
    /// non-ADTs.
    pub fn variants(&self, id: TypeId) -> &[VariantDescriptor] {
        match self.get(id).map(|descriptor| &descriptor.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) => variants.as_slice(),
            _ => &[],
        }
    }

    /// Returns the descriptor for `variant` of an [`AdtKind::Enum`], or `None` if `id` is not an
    /// enum or `variant` is out of range.
    pub fn variant(&self, id: TypeId, variant: VariantIdx) -> Option<&VariantDescriptor> {
        match self.get(id).map(|descriptor| &descriptor.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) => variants.get(variant),
            _ => None,
        }
    }

    /// Number of variants of an enum or states of a coroutine (`0` for non-sum types).
    pub fn variant_count(&self, id: TypeId) -> usize {
        match self.get(id).map(|descriptor| &descriptor.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) => variants.len(),
            Some(TypeKind::Coroutine(coro)) => coro.states.len(),
            _ => 0,
        }
    }

    /// Logical discriminant of `variant` on an enum or coroutine state (`state as i128`).
    pub fn logical_discriminant(&self, id: TypeId, variant: VariantIdx) -> Option<i128> {
        match self.get(id).map(|descriptor| &descriptor.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) => variants.get(variant).map(|v| v.logical_discr),
            Some(TypeKind::Coroutine(coro)) => {
                (variant.as_usize() < coro.states.len()).then_some(i128::from(variant.as_u32()))
            }
            _ => None,
        }
    }

    /// Declared fields of a struct ADT, if `id` is one.
    pub fn struct_fields(&self, id: TypeId) -> Option<&[FieldDescriptor]> {
        self.get(id).and_then(TypeDescriptor::struct_fields)
    }

    /// Declared fields of a struct or union ADT, if `id` is one.
    pub fn adt_fields(&self, id: TypeId) -> Option<&[FieldDescriptor]> {
        self.get(id).and_then(TypeDescriptor::adt_fields)
    }

    /// Where to find field `field` of a place of type `id`, downcast to `variant` when given.
    ///
    /// The zero-sized and transparent cases answer [`FieldKey::Transparent`] whichever field is
    /// named: a field projection of an all-ZST aggregate must keep `undefined`, and a transparent
    /// wrapper is its field. An enum without a downcast reads its first variant. A coroutine
    /// without a downcast reads an upvar by index; with one, a saved local under its `$s{n}` key.
    pub fn field(
        &self,
        id: TypeId,
        variant: Option<VariantIdx>,
        field: FieldIdx,
    ) -> Option<FieldDescriptor> {
        let descriptor = self.get(id)?;
        let transparent = |ty: TypeId| {
            Some(FieldDescriptor {
                key: FieldKey::Transparent,
                ty,
                offset: 0,
            })
        };
        if descriptor.layout.is_zst() {
            let ty = Self::declared_field_type(descriptor, variant, field).unwrap_or(id);
            return transparent(ty);
        }
        if let Some(inner) = descriptor.js.transparent {
            let ty = Self::declared_field_type(descriptor, variant, field).unwrap_or(inner.ty);
            return transparent(ty);
        }
        match &descriptor.kind {
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    fields.get(field).cloned()
                }
                AdtKind::Enum { variants, .. } => {
                    let index = variant.unwrap_or(VariantIdx(0));
                    if let Some(spec) = self.specialized_enum_repr(id) {
                        if let Some((_, some_variant, some_field)) = spec.niche_variants() {
                            if index == some_variant && field == some_field {
                                let ty = variants.get(index)?.fields.get(field)?.ty;
                                return transparent(ty);
                            }
                        }
                        if let Some((ok_variant, ok_field, _, _)) = spec.err_box_variants() {
                            if index == ok_variant && field == ok_field {
                                let ty = variants.get(index)?.fields.get(field)?.ty;
                                return transparent(ty);
                            }
                        }
                        if let Some(tu) = spec.typeof_union() {
                            if tu
                                .variant(index)
                                .and_then(crate::jir::types::TypeofVariant::field_idx)
                                == Some(field)
                            {
                                let ty = variants.get(index)?.fields.get(field)?.ty;
                                return transparent(ty);
                            }
                        }
                    }
                    variants.get(index)?.fields.get(field).cloned()
                }
                AdtKind::Opaque => None,
            },
            TypeKind::Coroutine(coro) => match variant {
                None => descriptor
                    .js
                    .positional_fields()
                    .get(field.as_usize())
                    .cloned(),
                Some(state) => {
                    let saved_id = *coro.states.get(state.as_usize())?.get(field.as_usize())?;
                    let saved = coro.saved_locals.get(saved_id)?;
                    Some(FieldDescriptor {
                        key: FieldKey::Name(saved.key),
                        ty: saved.ty,
                        offset: 0,
                    })
                }
            },
            TypeKind::Tuple(_)
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Array { .. } => descriptor
                .js
                .positional_fields()
                .get(field.as_usize())
                .cloned(),
            _ => None,
        }
    }

    /// The declared type of a field, ignoring representation (for the transparent answers).
    fn declared_field_type(
        descriptor: &TypeDescriptor,
        variant: Option<VariantIdx>,
        field: FieldIdx,
    ) -> Option<TypeId> {
        match &descriptor.kind {
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    fields.get(field).map(|field| field.ty)
                }
                AdtKind::Enum { variants, .. } => {
                    let index = variant.unwrap_or(VariantIdx(0));
                    variants.get(index)?.fields.get(field).map(|field| field.ty)
                }
                AdtKind::Opaque => None,
            },
            TypeKind::Coroutine(coro) => match variant {
                None => descriptor
                    .js
                    .positional_fields()
                    .get(field.as_usize())
                    .map(|field| field.ty),
                Some(state) => {
                    let saved_id = *coro.states.get(state.as_usize())?.get(field.as_usize())?;
                    coro.saved_locals.get(saved_id).map(|saved| saved.ty)
                }
            },
            _ => descriptor
                .js
                .positional_fields()
                .get(field.as_usize())
                .map(|field| field.ty),
        }
    }

    /// The variant of `id` whose logical discriminant is `discriminant` (as the raw unsigned bit
    /// pattern MIR's `SwitchInt` carries), if any.
    ///
    /// A `SwitchInt` over a discriminant carries the discriminant *values*, and a tagged enum
    /// switches over names, so every case value has to be looked back up here. The comparison
    /// re-signs the raw bits through the discriminant width so `-1i8` (`255`) matches.
    pub fn variant_with_discriminant(&self, id: TypeId, discriminant: u128) -> Option<VariantIdx> {
        let descriptor = self.get(id)?;
        let peeled = self.get(descriptor.js.peeled).unwrap_or(descriptor);
        let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &peeled.kind
        else {
            return None;
        };
        variants.iter_enumerated().find_map(|(idx, variant)| {
            (variant.logical_discr == discriminant as i128
                || variant.logical_discr as u128 == discriminant)
                .then_some(idx)
        })
    }
}
