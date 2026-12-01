//! Interned identifiers and the crate-scope tables they index.
//!
//! Every string, byte blob, function signature, source location, and type a body mentions lives in
//! one of these tables once, and the body carries a small integer id. That is what keeps a body's
//! semantic content free of paths and text (two crates describing the same monomorphic item through
//! different paths still produce equal bodies), and what lets the object format store the tables in
//! one section (S1) and decode bodies lazily.
//!
//! Ids are stable within one [`Interns`]: interning the same value twice returns the same id, and
//! ids are dense in insertion order. Ids from two different [`Interns`] are unrelated; a consumer
//! merging objects re-interns.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{Hash, Hasher};

use serde::{Deserialize, Serialize};

use super::origin::SourceFact;
use super::types::{
    ExportSchema, SigDescriptor, SigTable, TypeDescriptor, TypeId, TypeKind, TypeTable,
};
use super::verify::VerifyError;

/// Deterministic 64-bit FNV-1a hasher with a SplitMix64 finalizer for lookup-index buckets.
struct DeterministicHasher(u64);

impl DeterministicHasher {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET)
    }
}

impl Hasher for DeterministicHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn finish(&self) -> u64 {
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
}

fn hash_key<T: Hash + ?Sized>(value: &T) -> u64 {
    let mut hasher = DeterministicHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// Indices stored in one hash bucket of a [`HashIndex`], avoiding heap allocation in the common
/// no-collision case.
#[derive(Clone, Debug)]
enum Bucket {
    One(u32),
    Many(Vec<u32>),
}

impl Bucket {
    fn push(&mut self, index: u32) {
        match self {
            Self::One(first) => {
                let first = *first;
                *self = Self::Many(vec![first, index]);
            }
            Self::Many(list) => list.push(index),
        }
    }

    fn as_slice(&self) -> &[u32] {
        match self {
            Self::One(one) => std::slice::from_ref(one),
            Self::Many(many) => many.as_slice(),
        }
    }
}

/// Compact hash-bucket index mapping a deterministic 64-bit hash to table indices without owning a
/// second copy of the indexed values.
#[derive(Clone, Debug, Default)]
struct HashIndex {
    buckets: HashMap<u64, Bucket>,
    /// Number of distinct table entries indexed (unaffected by hash collisions).
    entries: usize,
}

impl HashIndex {
    fn reset(&mut self, capacity: usize) {
        self.buckets.clear();
        self.buckets.reserve(capacity);
        self.entries = 0;
    }

    fn find(&self, hash: u64, mut matches: impl FnMut(u32) -> bool) -> Option<u32> {
        let bucket = self.buckets.get(&hash)?;
        bucket.as_slice().iter().copied().find(|&idx| matches(idx))
    }

    fn insert(&mut self, hash: u64, index: u32) {
        self.buckets
            .entry(hash)
            .and_modify(|bucket| bucket.push(index))
            .or_insert(Bucket::One(index));
        self.entries += 1;
    }
}

/// An interned string: an index into [`Interns::strings`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct StrId(pub u32);

/// An interned byte blob: an index into [`Interns::bytes`].
///
/// Host payloads (`js!{}` block sections, `#[js_extern]` descriptors) are bytes rather than
/// strings so a malformed section is a decline at lowering time, never a decode failure.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct BytesId(pub u32);

/// An interned function signature: an index into [`Interns::sigs`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct SigId(pub u32);

/// The crate-scope tables every body of one object refers into.
///
/// Built once per codegen unit by the encoder and written as object section S1. Read accessors
/// return `Option` so a stale or foreign id is an error the caller reports rather than a panic.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Interns {
    /// Indexed by [`StrId`].
    pub strings: Vec<String>,
    /// Indexed by [`BytesId`].
    pub bytes: Vec<Vec<u8>>,
    /// Indexed by [`SigId`].
    pub sigs: SigTable,
    /// Indexed by [`super::origin::SourceFactId`].
    pub source_facts: Vec<SourceFact>,
    /// Keyed by [`TypeId`], sorted.
    pub types: TypeTable,
    /// Per-ADT export/codec metadata (`#[js(...)]` / `#[js_export(...)]`), keyed by [`TypeId`].
    pub export_schemas: BTreeMap<TypeId, ExportSchema>,
    #[serde(skip)]
    string_index: HashIndex,
    #[serde(skip)]
    bytes_index: HashIndex,
    #[serde(skip)]
    sig_index: HashIndex,
    #[serde(skip)]
    source_fact_index: HashIndex,
}

impl PartialEq for Interns {
    fn eq(&self, other: &Self) -> bool {
        let Self {
            strings,
            bytes,
            sigs,
            source_facts,
            types,
            export_schemas,
            string_index: _,
            bytes_index: _,
            sig_index: _,
            source_fact_index: _,
        } = self;
        *strings == other.strings
            && *bytes == other.bytes
            && *sigs == other.sigs
            && *source_facts == other.source_facts
            && *types == other.types
            && *export_schemas == other.export_schemas
    }
}

impl Eq for Interns {}

impl Interns {
    /// Empty tables.
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuilds the dedup indices after deserialization, so interning can continue on a table read
    /// back from an object.
    ///
    /// The tables themselves are authoritative; the indices are a cache. A table with duplicate
    /// entries (which the writer never produces) keeps the first occurrence as the canonical id.
    pub fn rebuild_indices(&mut self) {
        self.string_index.reset(self.strings.len());
        for (index, string) in self.strings.iter().enumerate() {
            let hash = hash_key(string.as_str());
            if self
                .string_index
                .find(hash, |idx| self.strings[idx as usize] == *string)
                .is_none()
            {
                self.string_index.insert(hash, index as u32);
            }
        }
        self.bytes_index.reset(self.bytes.len());
        for (index, bytes) in self.bytes.iter().enumerate() {
            let hash = hash_key(bytes.as_slice());
            if self
                .bytes_index
                .find(hash, |idx| self.bytes[idx as usize] == *bytes)
                .is_none()
            {
                self.bytes_index.insert(hash, index as u32);
            }
        }
        self.sig_index.reset(self.sigs.descriptors.len());
        for (index, sig) in self.sigs.descriptors.iter().enumerate() {
            let hash = hash_key(sig);
            if self
                .sig_index
                .find(hash, |idx| self.sigs.descriptors[idx as usize] == *sig)
                .is_none()
            {
                self.sig_index.insert(hash, index as u32);
            }
        }
        self.source_fact_index.reset(self.source_facts.len());
        for (index, fact) in self.source_facts.iter().enumerate() {
            let hash = hash_key(fact);
            if self
                .source_fact_index
                .find(hash, |idx| self.source_facts[idx as usize] == *fact)
                .is_none()
            {
                self.source_fact_index.insert(hash, index as u32);
            }
        }
    }

    /// The id of `value`, interning it on first use.
    pub fn intern_str(&mut self, value: &str) -> StrId {
        let hash = hash_key(value);
        if let Some(idx) = self.string_index.find(hash, |idx| {
            self.strings.get(idx as usize).map(String::as_str) == Some(value)
        }) {
            return StrId(idx);
        }
        let idx = self.strings.len() as u32;
        self.strings.push(value.to_owned());
        self.string_index.insert(hash, idx);
        StrId(idx)
    }

    /// The id of `value`, interning it on first use.
    pub fn intern_bytes(&mut self, value: &[u8]) -> BytesId {
        let hash = hash_key(value);
        if let Some(idx) = self.bytes_index.find(hash, |idx| {
            self.bytes.get(idx as usize).map(Vec::as_slice) == Some(value)
        }) {
            return BytesId(idx);
        }
        let idx = self.bytes.len() as u32;
        self.bytes.push(value.to_vec());
        self.bytes_index.insert(hash, idx);
        BytesId(idx)
    }

    /// The id of `sig`, interning it on first use.
    pub fn intern_sig(&mut self, sig: SigDescriptor) -> SigId {
        let hash = hash_key(&sig);
        if let Some(idx) = self.sig_index.find(hash, |idx| {
            self.sigs.descriptors.get(idx as usize) == Some(&sig)
        }) {
            return SigId(idx);
        }
        let idx = self.sigs.descriptors.len() as u32;
        self.sigs.descriptors.push(sig);
        self.sig_index.insert(hash, idx);
        SigId(idx)
    }

    /// The id of `fact`, interning it on first use.
    pub fn intern_source_fact(&mut self, fact: SourceFact) -> super::origin::SourceFactId {
        let hash = hash_key(&fact);
        if let Some(idx) = self.source_fact_index.find(hash, |idx| {
            self.source_facts.get(idx as usize) == Some(&fact)
        }) {
            return super::origin::SourceFactId(idx);
        }
        let idx = self.source_facts.len() as u32;
        self.source_facts.push(fact);
        self.source_fact_index.insert(hash, idx);
        super::origin::SourceFactId(idx)
    }

    /// Records a type descriptor under its own id.
    ///
    /// A descriptor already present is left alone: two encodings of one type are equal by
    /// construction, and the first one wins. Returns whether the descriptor was new.
    pub fn intern_type(&mut self, descriptor: TypeDescriptor) -> bool {
        self.types.insert(descriptor)
    }

    /// Whether the type table already describes `id`.
    ///
    /// The encoder inserts a placeholder before walking a type's components so a recursive
    /// nominal type terminates; this is the check it makes first.
    pub fn has_type(&self, id: TypeId) -> bool {
        self.types.get(id).is_some()
    }

    pub fn str(&self, id: StrId) -> Option<&str> {
        self.strings.get(id.0 as usize).map(String::as_str)
    }

    /// Whether `value` is one of [`Self::strings`].
    ///
    /// A table built through [`Self::intern_str`] or read back through [`Self::rebuild_indices`]
    /// indexes every string exactly once, so the index answers. A table whose `strings` were
    /// filled by hand (tests push to the public field) is not indexed in full, and is searched.
    /// The length comparison is exact only while `strings` is append-only: editing an entry in
    /// place or truncating and re-pushing to the same length would leave a stale index.
    pub fn contains_str(&self, value: &str) -> bool {
        if self.string_index.entries == self.strings.len() {
            let hash = hash_key(value);
            self.string_index
                .find(hash, |idx| self.str(StrId(idx)) == Some(value))
                .is_some()
        } else {
            self.strings.iter().any(|string| string == value)
        }
    }

    pub fn bytes(&self, id: BytesId) -> Option<&[u8]> {
        self.bytes.get(id.0 as usize).map(Vec::as_slice)
    }

    pub fn sig(&self, id: SigId) -> Option<&SigDescriptor> {
        self.sigs.get(id)
    }

    pub fn source_fact(&self, id: super::origin::SourceFactId) -> Option<&SourceFact> {
        self.source_facts.get(id.0 as usize)
    }

    pub fn ty(&self, id: TypeId) -> Option<&TypeDescriptor> {
        self.types.get(id)
    }

    /// Records a per-ADT export/codec schema under `id` if non-empty and not already present.
    pub fn intern_export_schema(&mut self, id: TypeId, schema: ExportSchema) {
        if !schema.is_empty() {
            self.export_schemas.entry(id).or_insert(schema);
        }
    }

    /// Returns the per-ADT export/codec schema for `id`, if any.
    pub fn export_schema(&self, id: TypeId) -> Option<&ExportSchema> {
        self.export_schemas.get(&id)
    }

    /// Verifies that every entry in [`Self::export_schemas`] references existing types and valid
    /// interned strings/item link names.
    pub fn verify_export_schemas(&self) -> Result<(), VerifyError> {
        for (&ty_id, schema) in &self.export_schemas {
            self.types.require(ty_id, "export schema")?;
            for &(_, name_id) in &schema.variant_names {
                if self.str(name_id).is_none() {
                    return Err(VerifyError::new(format!(
                        "late-IR export schema references missing variant name string {}",
                        name_id.0
                    )));
                }
            }
            for (_, _, field) in &schema.fields {
                if let Some(name_id) = field.js_name {
                    if self.str(name_id).is_none() {
                        return Err(VerifyError::new(format!(
                            "late-IR export schema references missing field name string {}",
                            name_id.0
                        )));
                    }
                }
                if let Some(default_fn) = field.default_fn {
                    match self.str(default_fn.link_name) {
                        Some(name) if !name.is_empty() => {}
                        Some(_) => {
                            return Err(VerifyError::new(
                                "late-IR export schema default_fn has an empty link name",
                            ));
                        }
                        None => {
                            return Err(VerifyError::new(format!(
                                "late-IR export schema default_fn references missing string {}",
                                default_fn.link_name.0
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Collects all `Default::default` link-name `StrId`s referenced by [`Self::export_schemas`]
    /// on types transitively reachable from `roots`.
    pub fn reachable_export_default_fns(
        &self,
        roots: impl IntoIterator<Item = TypeId>,
    ) -> BTreeSet<StrId> {
        let mut out = BTreeSet::new();
        if self.export_schemas.is_empty() {
            return out;
        }
        let mut seen = BTreeSet::new();
        let mut work: Vec<TypeId> = roots.into_iter().collect();
        while let Some(ty_id) = work.pop() {
            if !seen.insert(ty_id) {
                continue;
            }
            if let Some(schema) = self.export_schemas.get(&ty_id) {
                for (_, _, field) in &schema.fields {
                    if let Some(default_fn) = field.default_fn {
                        out.insert(default_fn.link_name);
                    }
                }
            }
            let Some(desc) = self.types.get(ty_id) else {
                continue;
            };
            work.push(desc.js.peeled);
            if let Some(transparent) = desc.js.transparent {
                work.push(transparent.ty);
            }
            match &desc.kind {
                TypeKind::Tuple(elems) => work.extend(elems.iter().copied()),
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Reference {
                    pointee: element, ..
                }
                | TypeKind::RawPointer {
                    pointee: element, ..
                }
                | TypeKind::Pattern(element) => work.push(*element),
                TypeKind::Adt { args, variants, .. } => {
                    work.extend(args.iter().copied());
                    for variant in variants {
                        for field in &variant.fields {
                            work.push(field.ty);
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::Interns;
    use crate::jir::origin::SourceFact;
    use crate::jir::types::{
        JsFacts, LayoutFacts, SigAbi, SigDescriptor, TypeDescriptor, TypeId, TypeKind, TypeMeta,
    };

    fn scalar_descriptor(id: u128, kind: TypeKind) -> TypeDescriptor {
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts::default(),
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    fn string_membership_holds_for_indexed_and_hand_filled_tables() {
        let strings = ["$invoke0", "foo", "$caught"];
        let mut interned = Interns::new();
        for string in strings {
            interned.intern_str(string);
        }
        let hand_filled = Interns {
            strings: strings.map(str::to_owned).to_vec(),
            ..Interns::default()
        };
        assert_eq!(hand_filled, interned);
        let mut decoded = hand_filled.clone();
        decoded.rebuild_indices();
        let mut duplicated = Interns {
            strings: ["foo", "foo", "$caught"].map(str::to_owned).to_vec(),
            ..Interns::default()
        };
        duplicated.rebuild_indices();
        let mut appended = interned.clone();
        appended.strings.push("$exception".to_owned());
        for table in [&interned, &decoded, &hand_filled, &duplicated, &appended] {
            for probe in ["$invoke0", "foo", "$caught", "$exception", "", "$invoke0$1"] {
                assert_eq!(
                    table.contains_str(probe),
                    table.strings.iter().any(|string| string == probe),
                    "{probe:?} in {:?}",
                    table.strings
                );
            }
        }
    }

    #[test]
    fn postcard_roundtrip_compares_equal_without_rebuild_indices() {
        let mut interns = Interns::new();
        let file = interns.intern_str("src/lib.rs");
        let _sym = interns.intern_str("main$h1");
        let _blob = interns.intern_bytes(b"payload");
        interns.intern_type(scalar_descriptor(1, TypeKind::Bool));
        interns.intern_type(scalar_descriptor(2, TypeKind::Char));
        let _sig = interns.intern_sig(SigDescriptor {
            inputs: vec![TypeId(1)],
            output: TypeId(2),
            abi: SigAbi::Rust,
            spread_arity: None,
            track_caller: false,
            unwind: true,
        });
        let _fact = interns.intern_source_fact(SourceFact {
            file,
            line: 12,
            col: 4,
        });

        let encoded = postcard::to_allocvec(&interns).expect("serialize interns");
        let mut decoded: Interns = postcard::from_bytes(&encoded).expect("deserialize interns");
        // Equality compares only the canonical serialized tables, not the skipped lookup caches.
        assert_eq!(decoded, interns);

        // Mutating any canonical field breaks equality.
        let mut diff_str = decoded.clone();
        diff_str.strings.push("extra".to_owned());
        assert_ne!(diff_str, interns);

        let mut diff_bytes = decoded.clone();
        diff_bytes.bytes.push(vec![1, 2, 3]);
        assert_ne!(diff_bytes, interns);

        let mut diff_sigs = decoded.clone();
        diff_sigs.sigs.descriptors.pop();
        assert_ne!(diff_sigs, interns);

        let mut diff_facts = decoded.clone();
        diff_facts.source_facts.pop();
        assert_ne!(diff_facts, interns);

        let mut diff_types = decoded.clone();
        diff_types.intern_type(scalar_descriptor(3, TypeKind::Never));
        assert_ne!(diff_types, interns);

        // Rebuilding indices preserves equality and restores deduplicating interning.
        decoded.rebuild_indices();
        assert_eq!(decoded, interns);
        assert_eq!(decoded.intern_str("src/lib.rs"), file);
    }

    #[test]
    fn hash_index_handles_bucket_collisions_without_losing_entries() {
        let mut index = super::HashIndex::default();
        let values = ["alpha", "beta", "gamma"];
        // Force all three entries into the same hash bucket to exercise Bucket::One -> Bucket::Many.
        for (i, _) in values.iter().enumerate() {
            index.insert(42, i as u32);
        }
        assert_eq!(index.entries, 3);
        for (expected, needle) in values.iter().enumerate() {
            assert_eq!(
                index.find(42, |idx| values[idx as usize] == *needle),
                Some(expected as u32)
            );
        }
        assert_eq!(index.find(42, |idx| values[idx as usize] == "delta"), None);
        assert_eq!(index.find(99, |_| true), None);
    }

    #[test]
    fn rebuild_indices_dedups_bytes_sigs_and_source_facts_keeping_first() {
        let mut interns = Interns::new();
        let f0 = interns.intern_str("a.rs");
        let sig = SigDescriptor {
            inputs: vec![TypeId(1)],
            output: TypeId(2),
            abi: SigAbi::Rust,
            spread_arity: None,
            track_caller: false,
            unwind: true,
        };
        let fact = SourceFact {
            file: f0,
            line: 7,
            col: 1,
        };
        interns.bytes.push(vec![1, 2]);
        interns.bytes.push(vec![1, 2]);
        interns.sigs.descriptors.push(sig.clone());
        interns.sigs.descriptors.push(sig.clone());
        interns.source_facts.push(fact.clone());
        interns.source_facts.push(fact.clone());

        interns.rebuild_indices();
        assert_eq!(interns.intern_bytes(&[1, 2]), super::BytesId(0));
        assert_eq!(interns.intern_sig(sig), super::SigId(0));
        assert_eq!(
            interns.intern_source_fact(fact),
            crate::jir::origin::SourceFactId(0)
        );
    }
}
