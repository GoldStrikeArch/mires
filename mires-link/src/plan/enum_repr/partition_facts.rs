//! Partition-cacheable per-partition representation facts and whole-program solver for
//! [`EnumReprPlan`], `SmiFields`, and [`PodFlatPlan`].
//!
//! Each partition scans ONLY its own items and their `Interns` tables into a compact,
//! deterministic, postcard-serializable [`PartitionReprFacts`] blob without requiring a
//! whole-program `global_types` map or decoding sibling partitions. Merging all partitions' facts
//! in [`solve_repr_plans_from_partition_facts`] reproduces whole-program
//! [`super::specialize_table`] and [`PodFlatPlan::analyze`] decisions (failing closed if
//! any cross-partition fact is missing).

use std::borrow::{Borrow, Cow};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};

use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    AggregateKind, Body, BodySemantic, BorrowKind, Call, CallSemantic, Callee, CastKind, ConstTree,
    Constant, DropGlue, GlobalReference, HostPayload, ItemId, Local, Operand, OperandKind, Place,
    Rvalue, Statement, StatementKind, StaticRef, StaticStep, Terminator, TypeId,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldDescriptor, FieldKey, IntWidth, IteratorIdentity,
    NominalAbi, PinnedBoundary, RepresentationCandidate, SpecializedEnumRepr, TransparentField,
    TypeDescriptor, TypeKind, TypeTable, WireEnumRepr,
};
use mires_object::object::ItemKind;
use mires_object::opts::DiscoverChunks;

use crate::analysis::type_escape::{
    body_mentioned_types, descriptor_escape_flags, for_each_child_type, is_js_boundary_item,
    is_root_or_js_boundary_item, transparent_step, visit_reachable_types, ChildTypeMode,
    InternsKey, TypeCycleGuard, TypeEscapeAudit, TypeEscapeFlags,
};
use crate::item::{JsName, LinkItem};
use crate::opt::pass_config::PassConfig;
use crate::opts::Opts;
use crate::plan::names::find_suffixed;
use crate::plan::pod_flat::{
    check_local_universe_completeness, descriptors_structurally_agree, is_raw_alloc_symbol,
    is_synthesized_opaque, PodFlatElem, PodFlatFieldKind, PodFlatPlan, PodReinterpKind,
    POD_FLAT_LOWERING_READY,
};
use crate::plan::smi_fields::{
    is_bad_smi_cast_global, SmiEscapeSink, SmiFuncScanner, SmiScanState,
};

use super::analyze::single_non_zst_field_local;
use super::apply::rewrite_subset_interns;
use super::scan::{
    bits_to_flags, collect_interns_enum_key_shapes, collect_interns_map_entry_options,
    flags_to_bits, is_representation_opaque_runtime, reachable_mir_blocks,
    ENUM_SHAPE_V0_SINGLE_IS_0, ENUM_SHAPE_V1_SINGLE_IS_0,
};
use super::EnumReprPlan;

/// Wire schema version embedded in [`PartitionReprFacts::to_wire_bytes`].
pub const PARTITION_REPR_FACTS_SCHEMA: u32 = 3;

const FAST_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Clone, Copy, Default)]
struct FastBuildHasher;

struct FastHasher(u64);

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0)
    }
}

impl FastHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(FAST_HASH_K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix(tail);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.mix(i as u64);
        self.mix((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

/// Lookup-only deterministic hash map (never iterated for ordered output; materialized into sorted
/// `BTreeMap`/`Vec` before any ordered traversal).
type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;
/// Lookup-only deterministic hash set (never iterated for ordered output; materialized into sorted
/// `BTreeSet`/`Vec` before any ordered traversal).
type FastSet<K> = HashSet<K, FastBuildHasher>;

/// One step of a `ConstTree::StaticField` / `StaticSlice` path with crate-local `StrId`s resolved
/// to plain field names.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum StaticPathStep {
    Field(String),
    Index(u32),
}

/// Recorded static sub-pointer projection path from a partition's `ConstTree`s.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct StaticPathFact {
    pub target_static: JsName,
    pub steps: Vec<StaticPathStep>,
}

/// Compact per-item signature summary indexed by `Hash128(item.name)` so cross-partition host
/// helpers, opaque host closures, and non-offered vtable methods resolve without decoding sibling
/// partitions.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ItemSigFact {
    pub name_hash: Hash128,
    pub is_fn: bool,
    pub args: Vec<TypeId>,
    pub result: TypeId,
}

/// Deferred cross-partition signature closure when a target item's body was not decoded during
/// per-partition scanning.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct DeferredSigQuery {
    pub item_name_hash: Hash128,
    pub flags_bits: u32,
}

/// Deferred resolution of an opaque `mires.host.*` closure / async-driver / module-init marker
/// whose target closure or poll helper lived in an undecoded sibling partition.
///
/// Fails closed to marking all `fallback_types` (and `fallback_helper_hashes`) as `HOST_BOUNDARY`
/// if any target signature cannot be resolved at global solve time.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum DeferredOpaqueMarker {
    ModuleInitClosure {
        closure_name_hash: Option<Hash128>,
        fallback_types: Vec<TypeId>,
        fallback_helper_hashes: Vec<Hash128>,
    },
    ScopedTwoClosures {
        f_name_hash: Hash128,
        s_name_hash: Hash128,
        fallback_types: Vec<TypeId>,
        fallback_helper_hashes: Vec<Hash128>,
    },
    SingleTarget {
        target_name_hash: Hash128,
        direct_boundary_types: Vec<TypeId>,
        fallback_types: Vec<TypeId>,
        fallback_helper_hashes: Vec<Hash128>,
    },
}

/// Compact, deterministic, postcard-serializable per-partition facts for whole-program
/// [`EnumReprPlan`], `SmiFields`, and [`PodFlatPlan`] solving.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PartitionReprFacts {
    /// Sorted unique `TypeId`s transitively reachable from items in this partition (used for
    /// narrow cache-slice hashing in [`hash_partition_repr_slice`]).
    pub referenced_types: Vec<TypeId>,
    /// Deduplicated `TypeDescriptor`s observed in this partition's unique `Interns` tables,
    /// sorted by `TypeId`.
    pub descriptors: Vec<TypeDescriptor>,
    /// Direct `TypeEscapeFlags` bits stamped on exact `TypeId`s (`(ty, flags_bits)`).
    pub direct_flags: Vec<(TypeId, u32)>,
    /// Direct `TypeEscapeFlags` bits stamped on BOTH `ty` and `peel_global(ty, global_types)` at
    /// solve time (`(ty, flags_bits)`).
    pub peeled_direct_flags: Vec<(TypeId, u32)>,
    /// Transitive closure roots `(ty, flags_bits)` propagated across merged `global_types` +
    /// `fn_sig_edges` for [`EnumReprPlan`] and `SmiFields`.
    pub closure_seeds: Vec<(TypeId, u32)>,
    /// `(fn_ty, child_tys)` signature edges from `FnDef`/`FnPtr` descriptors resolved locally.
    pub fn_sig_edges: Vec<(TypeId, Vec<TypeId>)>,
    /// `(from_ty, to_ty)` cast pairs from `PointerCoercion` / `DynUpcast` / `Transmute` for
    /// lockstep newtype erasure.
    pub cast_pairs: Vec<(TypeId, TypeId)>,
    /// Struct `TypeId`s observed receiving a high-bit `u32` constant (`>= 0x8000_0000`).
    pub smi_high_bit_structs: Vec<TypeId>,
    /// `(struct_ty, field_idx)` pairs whose address was taken via ref/reborrow/raw-pointer.
    pub smi_bad_fields: Vec<(TypeId, u32)>,
    /// Deferred Smi cast checks `(is_transmute, from_ty, to_ty)` when a descriptor was absent from
    /// the local `Interns`.
    pub deferred_smi_casts: Vec<(bool, TypeId, TypeId)>,
    /// Deferred `ConstTree::Aggregate` newtype-shape checks `(ty, field_count)` when a field
    /// descriptor was absent from the local `Interns`.
    pub deferred_const_aggregates: Vec<(TypeId, u32)>,
    /// `(val_ty, option_ty)` pairs from `PinnedBoundary::Host` `MapEntry<V>` structs in this
    /// partition's `Interns`.
    pub map_entry_options: Vec<(TypeId, TypeId)>,
    /// Destination `TypeId`s of `mires.map.{try_get,try_get_mut}` (`is_values = false`) and
    /// `mires.map.values` (`is_values = true`) calls in this partition.
    pub map_stored_dest_tys: Vec<(bool, TypeId)>,
    /// Resolved `StaticField` / `StaticSlice` paths for cross-partition newtype pinning and
    /// `PodFlat` disqualification.
    pub static_path_refs: Vec<StaticPathFact>,
    /// `(static_name, static_ty)` for `Body::Static` items in this partition.
    pub static_defs: Vec<(JsName, TypeId)>,
    /// `(adt_ty, [(field_idx, field_name)])` for structs/unions/enums reachable from `static_defs`.
    pub static_field_names: Vec<(TypeId, Vec<(u32, String)>)>,
    /// Compact per-item signatures indexed by `Hash128(name)` for cross-partition queries.
    pub item_signatures: Vec<ItemSigFact>,
    /// Deferred cross-partition signature closures when a target item wasn't decoded locally.
    pub deferred_sig_queries: Vec<DeferredSigQuery>,
    /// Deferred opaque `mires.host.*` marker checks when a target closure/helper wasn't decoded
    /// locally.
    pub deferred_opaque_markers: Vec<DeferredOpaqueMarker>,
    /// Fail-closed flag for [`PodFlatPlan`]: set if any live non-synthesized item lacked decoded
    /// body/interns metadata.
    pub conservative_pod_flat: bool,
    /// `TypeId`s directly disqualified from `PodFlat` in this partition.
    pub pod_flat_disqualified: Vec<TypeId>,
    /// Transitive `BOUNDARY_WALK` closure seeds specifically for [`PodFlatPlan`].
    pub pod_flat_boundary_seeds: Vec<TypeId>,
    /// Cast / transmute / raw-pointer-aggregate pairs for `PodFlat` custom-DST unsizing
    /// disqualification and C1 reinterpretation profitability.
    pub pod_flat_reinterp_ops: Vec<(PodReinterpKind, TypeId, TypeId)>,
    /// True if any item in this partition carries an attribute-discovered chunk linkage.
    pub has_discovered_chunk: bool,
    /// Item names or `refs` in this partition colliding with `$sn` or `$er`.
    pub taken_sentinel_names: Vec<String>,
    /// `(enum_ty, shape_bits)` tuple-field JS key shapes for eligible enums in this partition.
    pub enum_key_shapes: Vec<(TypeId, u8)>,
}

// Tuple wire shapes serialized via `postcard` without requiring `serde` directly in `mires-link`.
// Every `TypeId` outside `descriptors` is interned into `descriptors[..].id` + `extra_type_ids`
// and encoded as a compact `u32` pool index.
type WireStaticStep = (u8, String, u32);
type WireStaticPath = (JsName, Vec<WireStaticStep>);
type WireItemSig = (Hash128, bool, Vec<u32>, u32);
type WireDeferredSig = (Hash128, u32);
type WireDeferredOpaque = (
    u8,
    Option<Hash128>,
    Option<Hash128>,
    Vec<u32>,
    Vec<u32>,
    Vec<Hash128>,
);

type WireTypesBlock = (Vec<TypeDescriptor>, Vec<TypeId>, Vec<u32>);
type WireEnumBlock = (
    Vec<(u32, u32)>,
    Vec<(u32, u32)>,
    Vec<(u32, u32)>,
    Vec<(u32, Vec<u32>)>,
    Vec<(u32, u32)>,
    Vec<(u32, u32)>,
);
type WireSmiBlock = (
    Vec<u32>,
    Vec<(u32, u32)>,
    Vec<(bool, u32, u32)>,
    Vec<(u32, u32)>,
    Vec<(bool, u32)>,
);
type WireCrossBlock = (
    Vec<WireStaticPath>,
    Vec<(JsName, u32)>,
    Vec<(u32, Vec<(u32, String)>)>,
    Vec<WireItemSig>,
    Vec<WireDeferredSig>,
    Vec<WireDeferredOpaque>,
);
type WirePodBlock = (bool, Vec<u32>, Vec<u32>, Vec<(u8, u32, u32)>);
type WireMetaBlock = (bool, Vec<String>, Vec<(u32, u8)>);
type WirePartitionReprFacts = (
    u32,
    WireTypesBlock,
    WireEnumBlock,
    WireSmiBlock,
    WireCrossBlock,
    WirePodBlock,
    WireMetaBlock,
);

type WireStaticStepRef<'a> = (u8, &'a str, u32);
type WireStaticPathRef<'a> = (&'a JsName, Vec<WireStaticStepRef<'a>>);
type WireDeferredOpaqueRef<'a> = (
    u8,
    Option<Hash128>,
    Option<Hash128>,
    Vec<u32>,
    Vec<u32>,
    &'a [Hash128],
);
type WireTypesBlockRef<'a> = (&'a [TypeDescriptor], Vec<TypeId>, Vec<u32>);
type WireCrossBlockRef<'a> = (
    Vec<WireStaticPathRef<'a>>,
    Vec<(&'a JsName, u32)>,
    Vec<(u32, &'a [(u32, String)])>,
    Vec<WireItemSig>,
    Vec<WireDeferredSig>,
    Vec<WireDeferredOpaqueRef<'a>>,
);
type WireMetaBlockRef<'a> = (bool, &'a [String], Vec<(u32, u8)>);
type WirePartitionReprFactsRef<'a> = (
    u32,
    WireTypesBlockRef<'a>,
    WireEnumBlock,
    WireSmiBlock,
    WireCrossBlockRef<'a>,
    WirePodBlock,
    WireMetaBlockRef<'a>,
);

#[inline]
fn try_map_vec<T, U>(src: Vec<T>, mut f: impl FnMut(T) -> Option<U>) -> Option<Vec<U>> {
    let mut out = Vec::with_capacity(src.len());
    for item in src {
        out.push(f(item)?);
    }
    Some(out)
}

struct WireTypePool {
    index_of: FastMap<TypeId, u32>,
    extra: Vec<TypeId>,
    base_len: u32,
}

impl WireTypePool {
    fn from_descriptors(descriptors: &[TypeDescriptor]) -> Self {
        let mut index_of = FastMap::with_capacity_and_hasher(descriptors.len(), FastBuildHasher);
        for (idx, desc) in descriptors.iter().enumerate() {
            index_of.insert(desc.id, idx as u32);
        }
        Self {
            index_of,
            extra: Vec::new(),
            base_len: descriptors.len() as u32,
        }
    }

    fn intern(&mut self, ty: TypeId) -> u32 {
        if let Some(&idx) = self.index_of.get(&ty) {
            return idx;
        }
        let idx = self.base_len + self.extra.len() as u32;
        self.extra.push(ty);
        self.index_of.insert(ty, idx);
        idx
    }
}

struct WireTypeResolver<'a> {
    descriptors: &'a [TypeDescriptor],
    extra: &'a [TypeId],
}

impl WireTypeResolver<'_> {
    fn resolve(&self, idx: u32) -> Option<TypeId> {
        let idx = idx as usize;
        if idx < self.descriptors.len() {
            Some(self.descriptors[idx].id)
        } else {
            self.extra.get(idx - self.descriptors.len()).copied()
        }
    }
}

impl PartitionReprFacts {
    /// Serializes these partition facts into a compact, deterministic postcard byte vector.
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut pool = WireTypePool::from_descriptors(&self.descriptors);
        let referenced: Vec<u32> = self
            .referenced_types
            .iter()
            .map(|&ty| pool.intern(ty))
            .collect();
        let direct_flags: Vec<(u32, u32)> = self
            .direct_flags
            .iter()
            .map(|&(ty, bits)| (pool.intern(ty), bits))
            .collect();
        let peeled_direct_flags: Vec<(u32, u32)> = self
            .peeled_direct_flags
            .iter()
            .map(|&(ty, bits)| (pool.intern(ty), bits))
            .collect();
        let closure_seeds: Vec<(u32, u32)> = self
            .closure_seeds
            .iter()
            .map(|&(ty, bits)| (pool.intern(ty), bits))
            .collect();
        let fn_sig_edges: Vec<(u32, Vec<u32>)> = self
            .fn_sig_edges
            .iter()
            .map(|(ty, children)| {
                (
                    pool.intern(*ty),
                    children.iter().map(|&c| pool.intern(c)).collect(),
                )
            })
            .collect();
        let cast_pairs: Vec<(u32, u32)> = self
            .cast_pairs
            .iter()
            .map(|&(a, b)| (pool.intern(a), pool.intern(b)))
            .collect();
        let map_entry_options: Vec<(u32, u32)> = self
            .map_entry_options
            .iter()
            .map(|&(v, o)| (pool.intern(v), pool.intern(o)))
            .collect();

        let smi_high_bit: Vec<u32> = self
            .smi_high_bit_structs
            .iter()
            .map(|&ty| pool.intern(ty))
            .collect();
        let smi_bad_fields: Vec<(u32, u32)> = self
            .smi_bad_fields
            .iter()
            .map(|&(ty, f)| (pool.intern(ty), f))
            .collect();
        let deferred_smi_casts: Vec<(bool, u32, u32)> = self
            .deferred_smi_casts
            .iter()
            .map(|&(is_t, a, b)| (is_t, pool.intern(a), pool.intern(b)))
            .collect();
        let deferred_const_aggs: Vec<(u32, u32)> = self
            .deferred_const_aggregates
            .iter()
            .map(|&(ty, count)| (pool.intern(ty), count))
            .collect();
        let map_stored_dest: Vec<(bool, u32)> = self
            .map_stored_dest_tys
            .iter()
            .map(|&(is_vals, ty)| (is_vals, pool.intern(ty)))
            .collect();

        let static_paths: Vec<WireStaticPathRef<'_>> = self
            .static_path_refs
            .iter()
            .map(|fact| {
                let steps = fact
                    .steps
                    .iter()
                    .map(|step| match step {
                        StaticPathStep::Field(name) => (0u8, name.as_str(), 0u32),
                        StaticPathStep::Index(idx) => (1u8, "", *idx),
                    })
                    .collect();
                (&fact.target_static, steps)
            })
            .collect();
        let static_defs: Vec<(&JsName, u32)> = self
            .static_defs
            .iter()
            .map(|(name, ty)| (name, pool.intern(*ty)))
            .collect();
        let static_field_names: Vec<(u32, &[(u32, String)])> = self
            .static_field_names
            .iter()
            .map(|(ty, fields)| (pool.intern(*ty), fields.as_slice()))
            .collect();
        let item_sigs: Vec<WireItemSig> = self
            .item_signatures
            .iter()
            .map(|sig| {
                (
                    sig.name_hash,
                    sig.is_fn,
                    sig.args.iter().map(|&t| pool.intern(t)).collect(),
                    pool.intern(sig.result),
                )
            })
            .collect();
        let deferred_sigs: Vec<WireDeferredSig> = self
            .deferred_sig_queries
            .iter()
            .map(|q| (q.item_name_hash, q.flags_bits))
            .collect();
        let deferred_opaque: Vec<WireDeferredOpaqueRef<'_>> = self
            .deferred_opaque_markers
            .iter()
            .map(|m| match m {
                DeferredOpaqueMarker::ModuleInitClosure {
                    closure_name_hash,
                    fallback_types,
                    fallback_helper_hashes,
                } => (
                    0u8,
                    *closure_name_hash,
                    None,
                    Vec::new(),
                    fallback_types.iter().map(|&t| pool.intern(t)).collect(),
                    fallback_helper_hashes.as_slice(),
                ),
                DeferredOpaqueMarker::ScopedTwoClosures {
                    f_name_hash,
                    s_name_hash,
                    fallback_types,
                    fallback_helper_hashes,
                } => (
                    1u8,
                    Some(*f_name_hash),
                    Some(*s_name_hash),
                    Vec::new(),
                    fallback_types.iter().map(|&t| pool.intern(t)).collect(),
                    fallback_helper_hashes.as_slice(),
                ),
                DeferredOpaqueMarker::SingleTarget {
                    target_name_hash,
                    direct_boundary_types,
                    fallback_types,
                    fallback_helper_hashes,
                } => (
                    2u8,
                    Some(*target_name_hash),
                    None,
                    direct_boundary_types
                        .iter()
                        .map(|&t| pool.intern(t))
                        .collect(),
                    fallback_types.iter().map(|&t| pool.intern(t)).collect(),
                    fallback_helper_hashes.as_slice(),
                ),
            })
            .collect();

        let pod_disq: Vec<u32> = self
            .pod_flat_disqualified
            .iter()
            .map(|&t| pool.intern(t))
            .collect();
        let pod_boundary: Vec<u32> = self
            .pod_flat_boundary_seeds
            .iter()
            .map(|&t| pool.intern(t))
            .collect();
        let pod_reinterp: Vec<(u8, u32, u32)> = self
            .pod_flat_reinterp_ops
            .iter()
            .map(|&(k, a, b)| (k.to_u8(), pool.intern(a), pool.intern(b)))
            .collect();

        let enum_key_shapes: Vec<(u32, u8)> = self
            .enum_key_shapes
            .iter()
            .map(|&(ty, bits)| (pool.intern(ty), bits))
            .collect();

        let wire: WirePartitionReprFactsRef<'_> = (
            PARTITION_REPR_FACTS_SCHEMA,
            (self.descriptors.as_slice(), pool.extra, referenced),
            (
                direct_flags,
                peeled_direct_flags,
                closure_seeds,
                fn_sig_edges,
                cast_pairs,
                map_entry_options,
            ),
            (
                smi_high_bit,
                smi_bad_fields,
                deferred_smi_casts,
                deferred_const_aggs,
                map_stored_dest,
            ),
            (
                static_paths,
                static_defs,
                static_field_names,
                item_sigs,
                deferred_sigs,
                deferred_opaque,
            ),
            (
                self.conservative_pod_flat,
                pod_disq,
                pod_boundary,
                pod_reinterp,
            ),
            (
                self.has_discovered_chunk,
                self.taken_sentinel_names.as_slice(),
                enum_key_shapes,
            ),
        );
        postcard::to_allocvec(&wire)
            .expect("invariant: PartitionReprFacts postcard serialization is infallible")
    }

    /// Decodes a [`PartitionReprFacts`] blob, failing closed (`None`) on any schema mismatch,
    /// trailing bytes, corrupt enum tag, or out-of-bounds type-pool index.
    pub fn from_wire_bytes(bytes: &[u8]) -> Option<Self> {
        crate::profile::time("repr_facts.decode", || Self::from_wire_bytes_inner(bytes))
    }

    fn from_wire_bytes_inner(bytes: &[u8]) -> Option<Self> {
        let (
            (
                schema,
                (descriptors, extra_types, referenced_raw),
                (direct_raw, peeled_direct_raw, closure_raw, fn_sig_raw, cast_raw, map_entry_raw),
                (smi_high_raw, smi_bad_raw, deferred_smi_raw, deferred_agg_raw, map_dest_raw),
                (
                    static_paths_raw,
                    static_defs_raw,
                    static_fields_raw,
                    item_sigs_raw,
                    deferred_sigs_raw,
                    deferred_opaque_raw,
                ),
                (conservative_pod_flat, pod_disq_raw, pod_boundary_raw, pod_reinterp_raw),
                (has_discovered_chunk, taken_sentinel_names, enum_key_shapes_raw),
            ),
            rest,
        ) = postcard::take_from_bytes::<WirePartitionReprFacts>(bytes).ok()?;
        if !rest.is_empty() || schema != PARTITION_REPR_FACTS_SCHEMA {
            return None;
        }
        let resolver = WireTypeResolver {
            descriptors: &descriptors,
            extra: &extra_types,
        };
        let referenced_types = try_map_vec(referenced_raw, |i| resolver.resolve(i))?;
        let direct_flags = try_map_vec(direct_raw, |(i, bits)| Some((resolver.resolve(i)?, bits)))?;
        let peeled_direct_flags = try_map_vec(peeled_direct_raw, |(i, bits)| {
            Some((resolver.resolve(i)?, bits))
        })?;
        let closure_seeds =
            try_map_vec(closure_raw, |(i, bits)| Some((resolver.resolve(i)?, bits)))?;
        let fn_sig_edges = try_map_vec(fn_sig_raw, |(i, cs)| {
            let ty = resolver.resolve(i)?;
            let children = try_map_vec(cs, |c| resolver.resolve(c))?;
            Some((ty, children))
        })?;
        let cast_pairs = try_map_vec(cast_raw, |(a, b)| {
            Some((resolver.resolve(a)?, resolver.resolve(b)?))
        })?;
        let map_entry_options = try_map_vec(map_entry_raw, |(v, o)| {
            Some((resolver.resolve(v)?, resolver.resolve(o)?))
        })?;

        let smi_high_bit_structs = try_map_vec(smi_high_raw, |i| resolver.resolve(i))?;
        let smi_bad_fields = try_map_vec(smi_bad_raw, |(i, f)| Some((resolver.resolve(i)?, f)))?;
        let deferred_smi_casts = try_map_vec(deferred_smi_raw, |(is_t, a, b)| {
            Some((is_t, resolver.resolve(a)?, resolver.resolve(b)?))
        })?;
        let deferred_const_aggregates = try_map_vec(deferred_agg_raw, |(i, count)| {
            Some((resolver.resolve(i)?, count))
        })?;
        let map_stored_dest_tys = try_map_vec(map_dest_raw, |(is_vals, i)| {
            Some((is_vals, resolver.resolve(i)?))
        })?;

        let static_path_refs = try_map_vec(static_paths_raw, |(target_static, steps_raw)| {
            let steps = try_map_vec(steps_raw, |(tag, name, idx)| match tag {
                0 => Some(StaticPathStep::Field(name)),
                1 => Some(StaticPathStep::Index(idx)),
                _ => None,
            })?;
            Some(StaticPathFact {
                target_static,
                steps,
            })
        })?;
        let static_defs = try_map_vec(static_defs_raw, |(name, i)| {
            Some((name, resolver.resolve(i)?))
        })?;
        let static_field_names = try_map_vec(static_fields_raw, |(i, fields)| {
            Some((resolver.resolve(i)?, fields))
        })?;
        let item_signatures =
            try_map_vec(item_sigs_raw, |(name_hash, is_fn, args_raw, res_raw)| {
                let args = try_map_vec(args_raw, |a| resolver.resolve(a))?;
                let result = resolver.resolve(res_raw)?;
                Some(ItemSigFact {
                    name_hash,
                    is_fn,
                    args,
                    result,
                })
            })?;
        let deferred_sig_queries = deferred_sigs_raw
            .into_iter()
            .map(|(item_name_hash, flags_bits)| DeferredSigQuery {
                item_name_hash,
                flags_bits,
            })
            .collect();
        let deferred_opaque_markers = decode_opaque_markers(deferred_opaque_raw, &resolver)?;

        let pod_flat_disqualified = try_map_vec(pod_disq_raw, |i| resolver.resolve(i))?;
        let pod_flat_boundary_seeds = try_map_vec(pod_boundary_raw, |i| resolver.resolve(i))?;
        let pod_flat_reinterp_ops = try_map_vec(pod_reinterp_raw, |(k, a, b)| {
            Some((
                PodReinterpKind::from_u8(k)?,
                resolver.resolve(a)?,
                resolver.resolve(b)?,
            ))
        })?;

        let enum_key_shapes = try_map_vec(enum_key_shapes_raw, |(i, bits)| {
            Some((resolver.resolve(i)?, bits))
        })?;

        Some(Self {
            referenced_types,
            descriptors,
            direct_flags,
            peeled_direct_flags,
            closure_seeds,
            fn_sig_edges,
            cast_pairs,
            smi_high_bit_structs,
            smi_bad_fields,
            deferred_smi_casts,
            deferred_const_aggregates,
            map_entry_options,
            map_stored_dest_tys,
            static_path_refs,
            static_defs,
            static_field_names,
            item_signatures,
            deferred_sig_queries,
            deferred_opaque_markers,
            conservative_pod_flat,
            pod_flat_disqualified,
            pod_flat_boundary_seeds,
            pod_flat_reinterp_ops,
            has_discovered_chunk,
            taken_sentinel_names,
            enum_key_shapes,
        })
    }
}

fn decode_opaque_markers(
    raw: Vec<WireDeferredOpaque>,
    resolver: &WireTypeResolver<'_>,
) -> Option<Vec<DeferredOpaqueMarker>> {
    try_map_vec(
        raw,
        |(tag, h1, h2, direct_raw, fallback_raw, helper_hashes)| {
            let fallback_types = try_map_vec(fallback_raw, |i| resolver.resolve(i))?;
            match tag {
                0 => Some(DeferredOpaqueMarker::ModuleInitClosure {
                    closure_name_hash: h1,
                    fallback_types,
                    fallback_helper_hashes: helper_hashes,
                }),
                1 => Some(DeferredOpaqueMarker::ScopedTwoClosures {
                    f_name_hash: h1?,
                    s_name_hash: h2?,
                    fallback_types,
                    fallback_helper_hashes: helper_hashes,
                }),
                2 => {
                    let direct_boundary_types = try_map_vec(direct_raw, |i| resolver.resolve(i))?;
                    Some(DeferredOpaqueMarker::SingleTarget {
                        target_name_hash: h1?,
                        direct_boundary_types,
                        fallback_types,
                        fallback_helper_hashes: helper_hashes,
                    })
                }
                _ => None,
            }
        },
    )
}

/// Builds `ItemId -> item name` from S2 `ItemSummary` metadata (falling back to decoded `Body`).
pub fn build_items_by_id(table: &BTreeMap<JsName, LinkItem>) -> BTreeMap<ItemId, &str> {
    super::scan::build_items_by_id(table)
}

/// Builds `dropped_ty -> drop_glue name` directly from S2 `ThinSummary::drop_glue_ty` (falling
/// back to decoded `BodySemantic::DropGlue`).
pub fn build_drop_glue_by_ty(table: &BTreeMap<JsName, LinkItem>) -> BTreeMap<TypeId, &str> {
    table
        .values()
        .filter_map(|item| {
            let ty = item
                .jir
                .summary()
                .and_then(|s| s.thin())
                .and_then(|t| t.drop_glue_ty)
                .or_else(|| match item.jir.body()?.semantic() {
                    Some(BodySemantic::DropGlue { ty, .. }) => Some(ty),
                    _ => None,
                })?;
            Some((ty, item.name.as_str()))
        })
        .collect()
}

fn name_hash(name: &str) -> Hash128 {
    Hash128::of(name.as_bytes())
}

fn is_sentinel_collision_name(name: &str) -> bool {
    for prefix in ["$sn", "$er"] {
        if name == prefix
            || name
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.starts_with('$'))
        {
            return true;
        }
    }
    false
}

fn peel_local_complete(mut ty: TypeId, local: &TypeTable) -> (TypeId, bool) {
    let Some(first) = local.get(ty) else {
        return (ty, false);
    };
    if first.js.peeled == ty {
        return (ty, true);
    }
    let start = ty;
    ty = first.js.peeled;
    let Some(second) = local.get(ty) else {
        return (ty, false);
    };
    if second.js.peeled == ty {
        return (ty, true);
    }
    let mut seen = TypeCycleGuard::default();
    seen.insert(start);
    while seen.insert(ty) {
        let Some(desc) = local.get(ty) else {
            return (ty, false);
        };
        if desc.js.peeled == ty {
            return (ty, true);
        }
        ty = desc.js.peeled;
    }
    (ty, true)
}

fn is_bare_non_ptr_scalar(local: &TypeTable, ty: TypeId) -> bool {
    let (peeled, complete) = peel_local_complete(ty, local);
    if !complete {
        return false;
    }
    matches!(
        local.get(peeled).map(|d| &d.kind),
        Some(
            TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
        )
    )
}

struct PartitionSmiSink<'a> {
    direct_flags: &'a mut BTreeMap<TypeId, TypeEscapeFlags>,
    closure_seeds: &'a mut BTreeMap<TypeId, TypeEscapeFlags>,
    deferred_smi_casts: &'a mut BTreeSet<(bool, TypeId, TypeId)>,
}

impl SmiEscapeSink for PartitionSmiSink<'_> {
    fn mark_direct_raw_ptr(&mut self, ty: TypeId) {
        self.direct_flags
            .entry(ty)
            .or_default()
            .insert(TypeEscapeFlags::RAW_PTR_TAKEN);
    }

    fn mark_transmuted_closure(
        &mut self,
        ty: TypeId,
        _interns: &Interns,
        _global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.closure_seeds
            .entry(ty)
            .or_default()
            .insert(TypeEscapeFlags::TRANSMUTED);
    }

    fn defer_smi_cast(&mut self, is_transmute: bool, from_ty: TypeId, to_ty: TypeId) {
        self.deferred_smi_casts
            .insert((is_transmute, from_ty, to_ty));
    }
}

enum LocalClosureLookup<'a> {
    Resolved(&'a mires_object::jir::semantic::FnBody, &'a Interns),
    Deferred(Hash128),
    Rejected,
}

struct PartitionScanner<'a, S, I, D> {
    table: &'a BTreeMap<JsName, LinkItem>,
    offered_set: &'a BTreeSet<S>,
    items_by_id: &'a BTreeMap<ItemId, I>,
    drop_glue_by_ty: &'a BTreeMap<TypeId, D>,
    opts: &'a Opts,
    empty_global: BTreeMap<TypeId, TypeDescriptor>,
    seen_interns: FastSet<InternsKey>,
    interns_list: Vec<&'a Interns>,
    seen_sig_interns: FastSet<InternsKey>,
    sig_interns_list: Vec<&'a Interns>,
    ref_visited_by_interns: FastMap<InternsKey, FastSet<TypeId>>,
    referenced_types: BTreeSet<TypeId>,
    descriptors: BTreeMap<TypeId, TypeDescriptor>,
    direct_flags: BTreeMap<TypeId, TypeEscapeFlags>,
    peeled_direct_flags: BTreeMap<TypeId, TypeEscapeFlags>,
    closure_seeds: BTreeMap<TypeId, TypeEscapeFlags>,
    fn_sig_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    cast_pairs: BTreeSet<(TypeId, TypeId)>,
    deferred_smi_casts: BTreeSet<(bool, TypeId, TypeId)>,
    deferred_const_aggregates: BTreeSet<(TypeId, u32)>,
    map_entry_options: BTreeSet<(TypeId, TypeId)>,
    map_stored_dest_tys: BTreeSet<(bool, TypeId)>,
    static_path_refs: BTreeSet<StaticPathFact>,
    static_defs: BTreeMap<JsName, TypeId>,
    static_field_names: BTreeMap<TypeId, BTreeMap<u32, String>>,
    item_signatures: BTreeMap<Hash128, ItemSigFact>,
    deferred_sig_queries: BTreeMap<Hash128, TypeEscapeFlags>,
    deferred_opaque_markers: BTreeSet<DeferredOpaqueMarker>,
    conservative_pod_flat: bool,
    pod_flat_disqualified: BTreeSet<TypeId>,
    pod_flat_boundary_seeds: BTreeSet<TypeId>,
    pod_flat_reinterp_ops: BTreeSet<(PodReinterpKind, TypeId, TypeId)>,
    has_discovered_chunk: bool,
    taken_sentinel_names: BTreeSet<String>,
}

impl<'a, S, I, D> PartitionScanner<'a, S, I, D>
where
    S: Borrow<str> + Ord,
    I: Borrow<str>,
    D: Borrow<str>,
{
    fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        offered_set: &'a BTreeSet<S>,
        items_by_id: &'a BTreeMap<ItemId, I>,
        drop_glue_by_ty: &'a BTreeMap<TypeId, D>,
        opts: &'a Opts,
    ) -> Self {
        Self {
            table,
            offered_set,
            items_by_id,
            drop_glue_by_ty,
            opts,
            empty_global: BTreeMap::new(),
            seen_interns: FastSet::default(),
            interns_list: Vec::new(),
            seen_sig_interns: FastSet::default(),
            sig_interns_list: Vec::new(),
            ref_visited_by_interns: FastMap::default(),
            referenced_types: BTreeSet::new(),
            descriptors: BTreeMap::new(),
            direct_flags: BTreeMap::new(),
            peeled_direct_flags: BTreeMap::new(),
            closure_seeds: BTreeMap::new(),
            fn_sig_edges: BTreeMap::new(),
            cast_pairs: BTreeSet::new(),
            deferred_smi_casts: BTreeSet::new(),
            deferred_const_aggregates: BTreeSet::new(),
            map_entry_options: BTreeSet::new(),
            map_stored_dest_tys: BTreeSet::new(),
            static_path_refs: BTreeSet::new(),
            static_defs: BTreeMap::new(),
            static_field_names: BTreeMap::new(),
            item_signatures: BTreeMap::new(),
            deferred_sig_queries: BTreeMap::new(),
            deferred_opaque_markers: BTreeSet::new(),
            conservative_pod_flat: false,
            pod_flat_disqualified: BTreeSet::new(),
            pod_flat_boundary_seeds: BTreeSet::new(),
            pod_flat_reinterp_ops: BTreeSet::new(),
            has_discovered_chunk: false,
            taken_sentinel_names: BTreeSet::new(),
        }
    }

    fn is_offered(&self, name: &str) -> bool {
        self.offered_set.contains(name)
    }

    fn item_name_by_id(&self, id: &ItemId) -> Option<&str> {
        self.items_by_id.get(id).map(Borrow::borrow)
    }

    fn drop_glue_name_for(&self, raw_ty: TypeId, peeled_ty: TypeId) -> Option<&str> {
        self.drop_glue_by_ty
            .get(&peeled_ty)
            .or_else(|| self.drop_glue_by_ty.get(&raw_ty))
            .map(Borrow::borrow)
    }

    fn record_sig_edges(&mut self, interns: &'a Interns) {
        if self.seen_sig_interns.insert(InternsKey::of(interns)) {
            self.sig_interns_list.push(interns);
        }
    }

    fn mark_peeled_direct(&mut self, ty: TypeId, flags: TypeEscapeFlags) {
        if !flags.is_empty() {
            self.peeled_direct_flags
                .entry(ty)
                .or_default()
                .insert(flags);
        }
    }

    fn seed_closure(&mut self, ty: TypeId, flags: TypeEscapeFlags, interns: &'a Interns) {
        self.record_sig_edges(interns);
        if !flags.is_empty() {
            self.closure_seeds.entry(ty).or_default().insert(flags);
        }
    }

    fn seed_signature_closure(
        &mut self,
        body: &Body,
        flags: TypeEscapeFlags,
        interns: &'a Interns,
    ) {
        self.record_sig_edges(interns);
        match body {
            Body::Function(fn_body) => {
                for &arg in &fn_body.signature.arguments {
                    self.closure_seeds.entry(arg).or_default().insert(flags);
                }
                self.closure_seeds
                    .entry(fn_body.signature.result)
                    .or_default()
                    .insert(flags);
            }
            Body::Static(static_body) => {
                self.closure_seeds
                    .entry(static_body.ty)
                    .or_default()
                    .insert(flags);
            }
            Body::Vtable(vtable) => {
                self.closure_seeds
                    .entry(vtable.concrete)
                    .or_default()
                    .insert(flags);
            }
        }
    }

    fn mark_place_mutated(&mut self, place: &Place, locals: &[Local], interns: &'a Interns) {
        if let Some(local_def) = locals.get(place.local.0 as usize) {
            self.seed_closure(local_def.ty, TypeEscapeFlags::MUTATED, interns);
        }
        self.seed_closure(place.ty, TypeEscapeFlags::MUTATED, interns);
    }

    fn record_static_field_names(&mut self, root_ty: TypeId, interns: &Interns) {
        let mut visited = BTreeSet::new();
        visit_reachable_types(
            [root_ty],
            |ty| interns.types.get(ty),
            Some(interns),
            ChildTypeMode::Full,
            &mut visited,
            |ty, desc| {
                let Some(desc) = desc else {
                    return false;
                };
                let fields = match &desc.kind {
                    TypeKind::Adt {
                        kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                        ..
                    } => fields.as_slice(),
                    TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    } => match variants.first() {
                        Some(v) => v.fields.as_slice(),
                        None => return true,
                    },
                    _ => return true,
                };
                let mut named = BTreeMap::new();
                for (idx, field) in fields.iter().enumerate() {
                    if let FieldKey::Name(id) = field.key {
                        if let Some(name) = interns.str(id) {
                            named.insert(idx as u32, name.to_owned());
                        }
                    }
                }
                if !named.is_empty() {
                    self.static_field_names.entry(ty).or_default().extend(named);
                }
                true
            },
        );
    }

    fn scan_interns_once(&mut self, interns: &'a Interns) {
        if self.seen_interns.insert(InternsKey::of(interns)) {
            self.interns_list.push(interns);
            self.record_sig_edges(interns);
        }
    }

    fn audit_pod_item_boundary(&mut self, item: &LinkItem, item_is_offered: bool) {
        match item.kind {
            ItemKind::Alloc | ItemKind::Import | ItemKind::Const => {
                if let (Some(body), Some(_interns)) = (item.jir.body(), item.jir.interns()) {
                    self.pod_flat_boundary_seeds
                        .extend(body_mentioned_types(body));
                }
            }
            ItemKind::Vtable => {
                if (item.jir.body().is_none() || item.jir.interns().is_none())
                    && !is_synthesized_opaque(item.name.as_str(), item)
                {
                    self.conservative_pod_flat = true;
                }
            }
            ItemKind::Static => {
                if let (Some(body), Some(_interns)) = (item.jir.body(), item.jir.interns()) {
                    if is_root_or_js_boundary_item(item, self.opts) {
                        self.pod_flat_boundary_seeds
                            .extend(body_mentioned_types(body));
                    }
                } else if !is_synthesized_opaque(item.name.as_str(), item) {
                    self.conservative_pod_flat = true;
                }
            }
            ItemKind::Fn => {
                if !item_is_offered {
                    if let (Some(body), Some(_interns)) = (item.jir.body(), item.jir.interns()) {
                        self.pod_flat_boundary_seeds
                            .extend(body_mentioned_types(body));
                    } else if !is_synthesized_opaque(item.name.as_str(), item) {
                        self.conservative_pod_flat = true;
                    }
                } else {
                    match (item.jir.body(), item.jir.interns()) {
                        (Some(Body::Function(fn_body)), Some(_interns)) => {
                            if is_root_or_js_boundary_item(item, self.opts) {
                                self.pod_flat_boundary_seeds
                                    .extend(fn_body.signature.arguments.iter().copied());
                                self.pod_flat_boundary_seeds
                                    .insert(fn_body.signature.result);
                            }
                        }
                        (Some(body), Some(_interns)) => {
                            if is_root_or_js_boundary_item(item, self.opts) {
                                self.pod_flat_boundary_seeds
                                    .extend(body_mentioned_types(body));
                            }
                        }
                        _ => {
                            if !is_synthesized_opaque(item.name.as_str(), item) {
                                self.conservative_pod_flat = true;
                            }
                        }
                    }
                }
            }
        }
    }

    fn scan_item(&mut self, item: &'a LinkItem, smi: &mut SmiScanState) {
        if item.linkage.chunk().is_some() {
            self.has_discovered_chunk = true;
        }
        if is_sentinel_collision_name(item.name.as_str()) {
            self.taken_sentinel_names
                .insert(item.name.as_str().to_owned());
        }
        for r in &item.refs {
            if is_sentinel_collision_name(r.as_str()) {
                self.taken_sentinel_names.insert(r.as_str().to_owned());
            }
        }

        let item_is_offered = self.is_offered(item.name.as_str());
        self.audit_pod_item_boundary(item, item_is_offered);

        let Some(interns) = item.jir.interns() else {
            return;
        };
        self.scan_interns_once(interns);
        let local = &interns.types;

        let Some(body) = item.jir.body() else {
            return;
        };

        // Record compact signature for cross-partition helper/closure/vtable queries.
        let h = name_hash(item.name.as_str());
        let sig_fact = match body {
            Body::Function(fn_body) => ItemSigFact {
                name_hash: h,
                is_fn: true,
                args: fn_body.signature.arguments.clone(),
                result: fn_body.signature.result,
            },
            Body::Static(static_body) => ItemSigFact {
                name_hash: h,
                is_fn: false,
                args: Vec::new(),
                result: static_body.ty,
            },
            Body::Vtable(vtable) => ItemSigFact {
                name_hash: h,
                is_fn: false,
                args: Vec::new(),
                result: vtable.concrete,
            },
        };
        self.item_signatures.entry(h).or_insert(sig_fact);

        let mut ref_roots = body_mentioned_types(body);

        match body {
            Body::Static(static_body) => {
                self.static_defs.insert(item.name.clone(), static_body.ty);
                self.record_static_field_names(static_body.ty, interns);
                self.scan_const_tree(
                    &static_body.init,
                    static_body.ty,
                    local,
                    interns,
                    0,
                    &mut ref_roots,
                );
                if static_body.mutable {
                    self.seed_closure(static_body.ty, TypeEscapeFlags::MUTATED, interns);
                }
                self.seed_closure(static_body.ty, TypeEscapeFlags::STATIC_INIT, interns);
            }
            Body::Vtable(vtable) => {
                self.mark_peeled_direct(
                    vtable.concrete,
                    TypeEscapeFlags::VTABLE_CONCRETE | TypeEscapeFlags::NEWTYPE_PINNED,
                );
            }
            Body::Function(_) => {}
        }

        if is_js_boundary_item(item) {
            self.seed_signature_closure(
                body,
                TypeEscapeFlags::EXPORTED | TypeEscapeFlags::HOST_BOUNDARY,
                interns,
            );
        } else if !item_is_offered {
            self.seed_signature_closure(body, TypeEscapeFlags::UNLOWERED_REF, interns);
        }

        let reachable_blocks = reachable_mir_blocks(
            body,
            item_is_offered && PassConfig::from_opts(self.opts).fold_runtime_checks(),
        );
        if let Some(fn_body) = body.as_fn() {
            let locals = &fn_body.locals;
            let blocks = &fn_body.blocks;
            let mut smi_fn = smi.for_function(local, locals.as_slice());
            for (block_id, block) in blocks.iter_enumerated() {
                if !reachable_blocks.contains(&block_id) {
                    continue;
                }
                for stmt in &block.statements {
                    self.scan_stmt(
                        stmt,
                        item_is_offered,
                        locals.as_slice(),
                        local,
                        interns,
                        &mut smi_fn,
                        &mut ref_roots,
                    );
                }
                self.scan_terminator(
                    &block.terminator,
                    item_is_offered,
                    locals.as_slice(),
                    local,
                    interns,
                    &mut smi_fn,
                    &mut ref_roots,
                );
            }
        }

        let visited = self
            .ref_visited_by_interns
            .entry(InternsKey::of(interns))
            .or_default();
        let mut stack: Vec<TypeId> = ref_roots.into_iter().collect();
        while let Some(ty) = stack.pop() {
            if !visited.insert(ty) {
                continue;
            }
            self.referenced_types.insert(ty);
            if let Some(desc) = local.get(ty) {
                for_each_child_type(desc, Some(interns), ChildTypeMode::Full, |child| {
                    if !visited.contains(&child) {
                        stack.push(child);
                    }
                });
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "MIR statement scanner threads local tables, SmiFuncScanner, and referenced-type roots"
    )]
    fn scan_stmt(
        &mut self,
        stmt: &Statement,
        item_is_offered: bool,
        locals: &[Local],
        local: &TypeTable,
        interns: &'a Interns,
        smi: &mut SmiFuncScanner<'_>,
        ref_roots: &mut BTreeSet<TypeId>,
    ) {
        match &stmt.kind {
            StatementKind::Assign {
                destination: place,
                value: rv,
            } => {
                if !place.projection.is_empty() {
                    self.mark_place_mutated(place, locals, interns);
                }
                match rv {
                    Rvalue::Cast {
                        kind,
                        value: op,
                        result,
                    } => {
                        self.scan_operand_consts(op, local, interns, ref_roots);
                        self.record_sig_edges(interns);
                        {
                            let mut sink = PartitionSmiSink {
                                direct_flags: &mut self.direct_flags,
                                closure_seeds: &mut self.closure_seeds,
                                deferred_smi_casts: &mut self.deferred_smi_casts,
                            };
                            smi.record_cast(
                                *kind,
                                op,
                                *result,
                                interns,
                                &self.empty_global,
                                &mut sink,
                            );
                        }
                        let may_bit31 =
                            smi.cast_may_set_bit31(*kind, op.ty, *result, &self.empty_global);
                        smi.record_bit31_assign(place, may_bit31, &self.empty_global);
                        if matches!(
                            kind,
                            CastKind::PointerCoercion
                                | CastKind::DynUpcast { .. }
                                | CastKind::Transmute
                        ) {
                            self.cast_pairs.insert((op.ty, *result));
                        }
                        if matches!(
                            kind,
                            CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion
                        ) {
                            self.seed_closure(op.ty, TypeEscapeFlags::MUTATED, interns);
                            self.seed_closure(*result, TypeEscapeFlags::MUTATED, interns);
                        }
                        if item_is_offered
                            && op.ty != *result
                            && !(is_bare_non_ptr_scalar(local, op.ty)
                                && is_bare_non_ptr_scalar(local, *result))
                        {
                            let pod_kind = match kind {
                                CastKind::PtrToPtr => PodReinterpKind::PtrToPtr,
                                CastKind::PointerCoercion => PodReinterpKind::PointerCoercion,
                                CastKind::Transmute => PodReinterpKind::Transmute,
                                _ => PodReinterpKind::CustomDstOnly,
                            };
                            self.pod_flat_reinterp_ops
                                .insert((pod_kind, op.ty, *result));
                        }
                    }
                    Rvalue::Use(op) => {
                        self.scan_operand_consts(op, local, interns, ref_roots);
                        smi.record_use_assign(place, op, &self.empty_global);
                    }
                    Rvalue::Repeat { value: op, .. } | Rvalue::WrapUnsafeBinder(op) => {
                        self.scan_operand_consts(op, local, interns, ref_roots);
                        smi.record_bit31_assign(place, false, &self.empty_global);
                    }
                    Rvalue::Unary { op: un, value: op } => {
                        self.scan_operand_consts(op, local, interns, ref_roots);
                        let may_bit31 = matches!(
                            un,
                            crate::jir::semantic::UnaryOp::Not | crate::jir::semantic::UnaryOp::Neg
                        );
                        smi.record_bit31_assign(place, may_bit31, &self.empty_global);
                    }
                    Rvalue::Binary {
                        op: bin,
                        left,
                        right,
                    } => {
                        self.scan_operand_consts(left, local, interns, ref_roots);
                        self.scan_operand_consts(right, local, interns, ref_roots);
                        let may_bit31 = matches!(
                            bin,
                            crate::jir::semantic::BinaryOp::Shl
                                | crate::jir::semantic::BinaryOp::ShlUnchecked
                                | crate::jir::semantic::BinaryOp::BitXor
                                | crate::jir::semantic::BinaryOp::BitOr
                                | crate::jir::semantic::BinaryOp::Mul
                                | crate::jir::semantic::BinaryOp::MulUnchecked
                        );
                        smi.record_bit31_assign(place, may_bit31, &self.empty_global);
                    }
                    Rvalue::Aggregate {
                        kind,
                        result,
                        operands,
                    } => {
                        for op in operands {
                            self.scan_operand_consts(op, local, interns, ref_roots);
                            smi.record_aggregate_operand(*result, op, &self.empty_global);
                        }
                        if item_is_offered {
                            if let AggregateKind::RawPointer { pointee, .. } = kind {
                                if let [data, _meta] = operands.as_slice() {
                                    let (p_peeled, _) = peel_local_complete(*pointee, local);
                                    let is_slice_view = local.get(p_peeled).is_none_or(|d| {
                                        matches!(
                                            d.kind,
                                            TypeKind::Slice(_)
                                                | TypeKind::Str
                                                | TypeKind::Dynamic { .. }
                                        ) || d.js.unsized_tail.is_some()
                                            || !d.layout.is_sized()
                                    });
                                    let pod_kind = if is_slice_view {
                                        PodReinterpKind::SliceView
                                    } else {
                                        PodReinterpKind::PtrToPtr
                                    };
                                    self.pod_flat_reinterp_ops
                                        .insert((pod_kind, data.ty, *result));
                                }
                            }
                        }
                    }
                    Rvalue::Reference {
                        place: ref_place,
                        kind,
                    } => {
                        if !matches!(
                            kind,
                            BorrowKind::Shared | BorrowKind::FakeShallow | BorrowKind::FakeDeep
                        ) {
                            self.mark_place_mutated(ref_place, locals, interns);
                        }
                        let mut sink = PartitionSmiSink {
                            direct_flags: &mut self.direct_flags,
                            closure_seeds: &mut self.closure_seeds,
                            deferred_smi_casts: &mut self.deferred_smi_casts,
                        };
                        smi.record_ref_place(ref_place, &self.empty_global, &mut sink);
                    }
                    Rvalue::Reborrow {
                        place: ref_place,
                        mutable,
                    } => {
                        if *mutable {
                            self.mark_place_mutated(ref_place, locals, interns);
                        }
                        let mut sink = PartitionSmiSink {
                            direct_flags: &mut self.direct_flags,
                            closure_seeds: &mut self.closure_seeds,
                            deferred_smi_casts: &mut self.deferred_smi_casts,
                        };
                        smi.record_ref_place(ref_place, &self.empty_global, &mut sink);
                    }
                    Rvalue::RawPointer {
                        place: ref_place, ..
                    } => {
                        self.mark_place_mutated(ref_place, locals, interns);
                        let mut sink = PartitionSmiSink {
                            direct_flags: &mut self.direct_flags,
                            closure_seeds: &mut self.closure_seeds,
                            deferred_smi_casts: &mut self.deferred_smi_casts,
                        };
                        smi.record_ref_place(ref_place, &self.empty_global, &mut sink);
                    }
                    Rvalue::Discriminant(_) | Rvalue::CopyForDeref(_) => {}
                }
            }
            StatementKind::Assume(op) => self.scan_operand_consts(op, local, interns, ref_roots),
            StatementKind::CopyNonOverlapping {
                source,
                destination,
                count,
            } => {
                self.seed_closure(destination.ty, TypeEscapeFlags::MUTATED, interns);
                for op in [source, destination, count] {
                    self.scan_operand_consts(op, local, interns, ref_roots);
                }
            }
            StatementKind::SetDiscriminant { place, .. } => {
                self.mark_place_mutated(place, locals, interns);
            }
            StatementKind::StorageLive(_) | StatementKind::StorageDead(_) | StatementKind::Nop => {}
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "MIR terminator scanner threads local tables, SmiFuncScanner, and referenced-type roots"
    )]
    fn scan_terminator(
        &mut self,
        term: &Terminator,
        item_is_offered: bool,
        locals: &[Local],
        local: &TypeTable,
        interns: &'a Interns,
        smi: &mut SmiFuncScanner<'_>,
        ref_roots: &mut BTreeSet<TypeId>,
    ) {
        match term {
            Terminator::Switch { discriminant, .. } => {
                self.scan_operand_consts(discriminant, local, interns, ref_roots);
            }
            Terminator::Assert { condition, .. } => {
                self.scan_operand_consts(condition, local, interns, ref_roots);
            }
            Terminator::Drop {
                place,
                glue: DropGlue::Direct(target),
                ..
            } => {
                let target_name = self
                    .item_name_by_id(&target.item)
                    .or_else(|| interns.str(target.link_name));
                if !target_name.is_some_and(|n| self.is_offered(n)) {
                    self.seed_closure(place.ty, TypeEscapeFlags::UNLOWERED_REF, interns);
                }
            }
            Terminator::Call(call) => {
                if !call.destination.projection.is_empty() {
                    self.mark_place_mutated(&call.destination, locals, interns);
                }
                self.scan_call(call, item_is_offered, local, interns, smi, ref_roots);
            }
            _ => {}
        }
    }

    fn scan_call(
        &mut self,
        call: &Call,
        item_is_offered: bool,
        local: &TypeTable,
        interns: &'a Interns,
        smi: &mut SmiFuncScanner<'_>,
        ref_roots: &mut BTreeSet<TypeId>,
    ) {
        if let Some(function) = call.callee.indirect_function() {
            self.scan_operand_consts(function, local, interns, ref_roots);
        }
        for arg in &call.arguments {
            self.scan_operand_consts(arg, local, interns, ref_roots);
        }

        // PodFlat call audit runs independently of `enum_repr` host/map exemptions.
        if item_is_offered {
            let pod_crosses_host = matches!(call.semantic, CallSemantic::Host(_))
                || matches!(call.callee, Callee::Runtime { .. })
                || matches!(
                    &call.callee,
                    Callee::Foreign { symbol, .. }
                        if !interns.str(*symbol).is_some_and(is_raw_alloc_symbol)
                );
            if pod_crosses_host {
                for arg in &call.arguments {
                    self.pod_flat_boundary_seeds.insert(arg.ty);
                }
                self.pod_flat_boundary_seeds.insert(call.destination.ty);
            }
            if let Callee::Intrinsic { name, types, .. } = &call.callee {
                if matches!(
                    interns.str(*name),
                    Some("transmute" | "transmute_unchecked")
                ) {
                    let pair = match types.as_slice() {
                        [from, to] => Some((*from, *to)),
                        _ if call.arguments.len() == 1 => {
                            Some((call.arguments[0].ty, call.destination.ty))
                        }
                        _ => None,
                    };
                    if let Some((from, to)) = pair {
                        if from != to
                            && !(is_bare_non_ptr_scalar(local, from)
                                && is_bare_non_ptr_scalar(local, to))
                        {
                            self.pod_flat_reinterp_ops.insert((
                                PodReinterpKind::Transmute,
                                from,
                                to,
                            ));
                        }
                    }
                }
            }
        }

        let host_payload = call.semantic.host_payload();
        let map_marker = match host_payload {
            Some(HostPayload::Map { marker }) => {
                interns.str(*marker).and_then(MapIntrinsic::from_marker)
            }
            Some(HostPayload::Marker { section, .. }) => {
                interns.str(*section).and_then(MapIntrinsic::from_section)
            }
            _ => None,
        };
        if let Some(marker) = map_marker {
            match marker {
                MapIntrinsic::TryGet | MapIntrinsic::TryGetMut => {
                    self.map_stored_dest_tys
                        .insert((false, call.destination.ty));
                }
                MapIntrinsic::Values => {
                    self.map_stored_dest_tys.insert((true, call.destination.ty));
                }
                MapIntrinsic::New
                | MapIntrinsic::Len
                | MapIntrinsic::Clear
                | MapIntrinsic::Has
                | MapIntrinsic::Set
                | MapIntrinsic::Del
                | MapIntrinsic::Keys => {}
            }
            return;
        }

        self.record_sig_edges(interns);
        {
            let mut sink = PartitionSmiSink {
                direct_flags: &mut self.direct_flags,
                closure_seeds: &mut self.closure_seeds,
                deferred_smi_casts: &mut self.deferred_smi_casts,
            };
            smi.record_call(call, interns, &self.empty_global, &mut sink);
        }

        if item_is_offered {
            if let Some(HostPayload::Marker { section, .. }) = host_payload {
                if let Some(intrinsic) = interns.str(*section).and_then(HostIntrinsic::from_section)
                {
                    if self.handle_opaque_host_marker(intrinsic, call, local, interns) {
                        return;
                    }
                }
            }
        }

        let is_internal_foreign = match &call.callee {
            Callee::Foreign { symbol, .. } => interns.str(*symbol).is_some_and(|sym| {
                self.table.get(sym).is_some_and(|target| {
                    target.kind == ItemKind::Alloc
                        || (target.kind == ItemKind::Fn
                            && self.is_offered(sym)
                            && !target.linkage.is_exported()
                            && target.dts.is_none())
                })
            }),
            _ => false,
        };

        let is_host_boundary = matches!(call.semantic, CallSemantic::Host(_))
            || (matches!(call.callee, Callee::Foreign { .. }) && !is_internal_foreign)
            || (matches!(call.callee, Callee::Runtime { .. })
                && !is_representation_opaque_runtime(&call.callee, interns));

        let is_non_offered_direct = match &call.callee {
            Callee::Direct(target) => {
                let target_name = self
                    .item_name_by_id(&target.item)
                    .or_else(|| interns.str(target.link_name));
                !target_name.is_some_and(|n| {
                    self.is_offered(n)
                        || self.table.get(n).is_some_and(|t| t.kind == ItemKind::Alloc)
                })
            }
            _ => false,
        };

        if is_host_boundary {
            for arg in &call.arguments {
                self.seed_closure(arg.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
            }
            self.seed_closure(call.destination.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
            if let Some(host) = host_payload {
                for (_, helper) in host.helpers() {
                    if let Some(helper_name) = self.item_name_by_id(&helper.item) {
                        if let Some(helper_item) = self.table.get(helper_name) {
                            if let (Some(h_body), Some(h_interns)) =
                                (helper_item.jir.body(), helper_item.jir.interns())
                            {
                                self.seed_signature_closure(
                                    h_body,
                                    TypeEscapeFlags::HOST_BOUNDARY,
                                    h_interns,
                                );
                            } else {
                                self.deferred_sig_queries
                                    .entry(name_hash(helper_name))
                                    .or_default()
                                    .insert(TypeEscapeFlags::HOST_BOUNDARY);
                            }
                        }
                    }
                }
            }
        } else if is_non_offered_direct {
            for arg in &call.arguments {
                self.seed_closure(arg.ty, TypeEscapeFlags::UNLOWERED_REF, interns);
            }
            self.seed_closure(call.destination.ty, TypeEscapeFlags::UNLOWERED_REF, interns);
        }
    }

    fn collect_host_helper_hashes(&self, call: &Call) -> Vec<Hash128> {
        let Some(host) = call.semantic.host_payload() else {
            return Vec::new();
        };
        let mut hashes = BTreeSet::new();
        for (_, helper) in host.helpers() {
            if let Some(helper_name) = self.item_name_by_id(&helper.item) {
                hashes.insert(name_hash(helper_name));
            }
        }
        hashes.into_iter().collect()
    }

    fn lookup_offered_closure(
        &self,
        ty: TypeId,
        local: &TypeTable,
        check_drop: bool,
    ) -> LocalClosureLookup<'a> {
        let (closure_peeled, complete) = peel_local_complete(ty, local);
        if !complete {
            return LocalClosureLookup::Rejected;
        }
        let Some(closure_desc) = local.get(closure_peeled) else {
            return LocalClosureLookup::Rejected;
        };
        let TypeKind::Closure { def, .. } = closure_desc.kind else {
            return LocalClosureLookup::Rejected;
        };
        let closure_item_id = ItemId {
            definition: def,
            instantiation: closure_peeled.0,
        };
        let Some(closure_name) = self.item_name_by_id(&closure_item_id) else {
            return LocalClosureLookup::Rejected;
        };
        if !self.is_offered(closure_name) {
            return LocalClosureLookup::Rejected;
        }
        if check_drop && closure_desc.layout.needs_drop() {
            let Some(glue_name) = self.drop_glue_name_for(ty, closure_peeled) else {
                return LocalClosureLookup::Rejected;
            };
            if !self.is_offered(glue_name) {
                return LocalClosureLookup::Rejected;
            }
        }
        let Some(closure_item) = self.table.get(closure_name) else {
            return LocalClosureLookup::Rejected;
        };
        if let (Some(c_body), Some(c_interns)) = (
            closure_item.jir.body().and_then(Body::as_fn),
            closure_item.jir.interns(),
        ) {
            return LocalClosureLookup::Resolved(c_body, c_interns);
        }
        // Body not decoded in `table` yet (lives in another partition): defer to global solve.
        if closure_item.kind == ItemKind::Fn {
            LocalClosureLookup::Deferred(name_hash(closure_name))
        } else {
            LocalClosureLookup::Rejected
        }
    }

    /// Handles representation-opaque `HostBox<T>` markers (`boxnew`, `boxref`, `boxmut`,
    /// `boxval`, `boxtake`, `boxdrop`, `boxalive`). Returns `Some(true)` if proven repr-opaque,
    /// `Some(false)` if a fail-closed check failed, or `None` for non-`HostBox` intrinsics.
    /// (`rawtojs` / `rawfromjs` pass raw Rust values directly as `JsValue` and MUST remain
    /// excluded.)
    fn handle_host_box_marker(
        &mut self,
        intrinsic: HostIntrinsic,
        call: &Call,
        local: &TypeTable,
        interns: &'a Interns,
    ) -> Option<bool> {
        match intrinsic {
            HostIntrinsic::BoxNew if matches!(call.arguments.len(), 1 | 2) => {
                let val_ty = call.arguments[0].ty;
                let (val_peeled, complete) = peel_local_complete(val_ty, local);
                if !complete {
                    return Some(false);
                }
                let Some(val_desc) = local.get(val_ty).or_else(|| local.get(val_peeled)) else {
                    return Some(false);
                };
                let peeled_needs_drop =
                    local.get(val_peeled).is_some_and(|d| d.layout.needs_drop());
                if val_desc.layout.needs_drop() || peeled_needs_drop {
                    let Some(glue_name) = self
                        .drop_glue_by_ty
                        .get(&val_ty)
                        .or_else(|| self.drop_glue_by_ty.get(&val_peeled))
                        .map(Borrow::borrow)
                    else {
                        return Some(false);
                    };
                    if !self.is_offered(glue_name) {
                        return Some(false);
                    }
                }
                Some(true)
            }
            HostIntrinsic::BoxRef | HostIntrinsic::BoxMut if call.arguments.len() == 2 => {
                let f_ty = call.arguments[1].ty;
                let (peeled, complete) = peel_local_complete(f_ty, local);
                if !complete {
                    return Some(false);
                }
                let Some(desc) = local.get(peeled) else {
                    return Some(false);
                };
                let ok = match &desc.kind {
                    TypeKind::Closure { .. } => {
                        match self.lookup_offered_closure(f_ty, local, false) {
                            LocalClosureLookup::Resolved(_, _) => true,
                            LocalClosureLookup::Deferred(h) => {
                                let mut fallback_types: Vec<TypeId> =
                                    call.arguments.iter().map(|a| a.ty).collect();
                                fallback_types.push(call.destination.ty);
                                self.deferred_opaque_markers.insert(
                                    DeferredOpaqueMarker::ModuleInitClosure {
                                        closure_name_hash: Some(h),
                                        fallback_types,
                                        fallback_helper_hashes: self
                                            .collect_host_helper_hashes(call),
                                    },
                                );
                                true
                            }
                            LocalClosureLookup::Rejected => false,
                        }
                    }
                    TypeKind::FnDef { def, instance, .. } => {
                        let item_id = instance.map(|direct| direct.item).unwrap_or(ItemId {
                            definition: *def,
                            instantiation: peeled.0,
                        });
                        let target_name = self.item_name_by_id(&item_id).or_else(|| {
                            let TypeKind::FnDef {
                                instance: Some(direct),
                                ..
                            } = &desc.kind
                            else {
                                return None;
                            };
                            interns.str(direct.link_name)
                        });
                        target_name.is_some_and(|name| self.is_offered(name))
                    }
                    _ => false,
                };
                Some(ok)
            }
            HostIntrinsic::BoxVal if call.arguments.len() == 1 => {
                if let Callee::Direct(target) = &call.callee {
                    let target_name = self
                        .item_name_by_id(&target.item)
                        .or_else(|| interns.str(target.link_name));
                    if target_name
                        .is_some_and(|name| self.table.contains_key(name) && !self.is_offered(name))
                    {
                        return Some(false);
                    }
                }
                Some(true)
            }
            HostIntrinsic::BoxTake | HostIntrinsic::BoxDrop | HostIntrinsic::BoxAlive
                if call.arguments.len() == 1 =>
            {
                Some(true)
            }
            _ => None,
        }
    }

    fn handle_opaque_host_marker(
        &mut self,
        intrinsic: HostIntrinsic,
        call: &Call,
        local: &TypeTable,
        interns: &'a Interns,
    ) -> bool {
        let fallback_types = || {
            let mut tys: Vec<TypeId> = call.arguments.iter().map(|a| a.ty).collect();
            tys.push(call.destination.ty);
            tys
        };

        // 0. Module-level constant hoisting (`init`, `once`) and dynamic chunk loading.
        if matches!(intrinsic, HostIntrinsic::Init | HostIntrinsic::Once)
            && call.arguments.len() == 1
        {
            let ty = call.arguments[0].ty;
            let (peeled, complete) = peel_local_complete(ty, local);
            if !complete {
                self.deferred_opaque_markers
                    .insert(DeferredOpaqueMarker::ModuleInitClosure {
                        closure_name_hash: None,
                        fallback_types: fallback_types(),
                        fallback_helper_hashes: self.collect_host_helper_hashes(call),
                    });
                return true;
            }
            let Some(desc) = local.get(peeled) else {
                return false;
            };
            return match &desc.kind {
                TypeKind::Closure { upvars, .. } => {
                    let all_zst = upvars
                        .iter()
                        .all(|&u| local.get(u).is_some_and(|d| d.layout.is_zst()));
                    if !all_zst {
                        return false;
                    }
                    match self.lookup_offered_closure(ty, local, false) {
                        LocalClosureLookup::Resolved(_, _) => true,
                        LocalClosureLookup::Deferred(h) => {
                            self.deferred_opaque_markers.insert(
                                DeferredOpaqueMarker::ModuleInitClosure {
                                    closure_name_hash: Some(h),
                                    fallback_types: fallback_types(),
                                    fallback_helper_hashes: self.collect_host_helper_hashes(call),
                                },
                            );
                            true
                        }
                        LocalClosureLookup::Rejected => false,
                    }
                }
                TypeKind::FnDef { def, instance, .. } => {
                    let item_id = instance.map(|direct| direct.item).unwrap_or(ItemId {
                        definition: *def,
                        instantiation: peeled.0,
                    });
                    let target_name = self.item_name_by_id(&item_id).or_else(|| {
                        let TypeKind::FnDef {
                            instance: Some(direct),
                            ..
                        } = &desc.kind
                        else {
                            return None;
                        };
                        interns.str(direct.link_name)
                    });
                    target_name.is_some_and(|name| self.is_offered(name))
                }
                _ => false,
            };
        }
        if intrinsic == HostIntrinsic::ImportChunk && call.arguments.len() == 1 {
            self.seed_closure(
                call.arguments[0].ty,
                TypeEscapeFlags::HOST_BOUNDARY,
                interns,
            );
            self.seed_closure(call.destination.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
            return true;
        }
        if let Some(handled) = self.handle_host_box_marker(intrinsic, call, local, interns) {
            return handled;
        }

        // 1a. Scoped two-closure markers.
        if matches!(
            intrinsic,
            HostIntrinsic::CallbackScoped
                | HostIntrinsic::CallbackScopedMut
                | HostIntrinsic::CallbackScopedOnce
        ) && call.arguments.len() == 2
        {
            return self.handle_scoped_two_closure_marker(call, local);
        }

        // 1b. Single-closure markers.
        let closure_idx = match intrinsic {
            HostIntrinsic::Callback0
            | HostIntrinsic::Callback1
            | HostIntrinsic::Callback2
            | HostIntrinsic::Callback3
            | HostIntrinsic::Callback4
            | HostIntrinsic::CallbackOnce
            | HostIntrinsic::CallbackMut
            | HostIntrinsic::CallbackDisposable
            | HostIntrinsic::Task
            | HostIntrinsic::Try
                if call.arguments.len() == 1 =>
            {
                Some(0usize)
            }
            HostIntrinsic::Settled if call.arguments.len() == 2 => Some(1usize),
            _ => None,
        };
        if let Some(c_idx) = closure_idx {
            let check_drop = matches!(
                intrinsic,
                HostIntrinsic::Try
                    | HostIntrinsic::Callback0
                    | HostIntrinsic::Callback1
                    | HostIntrinsic::Callback2
                    | HostIntrinsic::Callback3
                    | HostIntrinsic::Callback4
                    | HostIntrinsic::CallbackOnce
                    | HostIntrinsic::CallbackDisposable
            );
            return match self.lookup_offered_closure(call.arguments[c_idx].ty, local, check_drop) {
                LocalClosureLookup::Resolved(c_body, c_interns) => {
                    for (i, arg) in call.arguments.iter().enumerate() {
                        if i != c_idx {
                            self.seed_closure(arg.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
                        }
                    }
                    self.seed_closure(call.destination.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
                    for &inp in c_body.signature.arguments.iter().skip(1) {
                        self.seed_closure(inp, TypeEscapeFlags::HOST_BOUNDARY, c_interns);
                    }
                    self.seed_closure(
                        c_body.signature.result,
                        TypeEscapeFlags::HOST_BOUNDARY,
                        c_interns,
                    );
                    true
                }
                LocalClosureLookup::Deferred(target_name_hash) => {
                    let mut direct_boundary_types = Vec::new();
                    for (i, arg) in call.arguments.iter().enumerate() {
                        if i != c_idx {
                            direct_boundary_types.push(arg.ty);
                        }
                    }
                    direct_boundary_types.push(call.destination.ty);
                    self.deferred_opaque_markers
                        .insert(DeferredOpaqueMarker::SingleTarget {
                            target_name_hash,
                            direct_boundary_types,
                            fallback_types: fallback_types(),
                            fallback_helper_hashes: self.collect_host_helper_hashes(call),
                        });
                    true
                }
                LocalClosureLookup::Rejected => false,
            };
        }

        // 2. Async-driver markers.
        self.handle_async_driver_marker(intrinsic, call, local, interns)
    }

    fn handle_scoped_two_closure_marker(&mut self, call: &Call, local: &TypeTable) -> bool {
        let f_res = self.lookup_offered_closure(call.arguments[0].ty, local, false);
        let s_res = self.lookup_offered_closure(call.arguments[1].ty, local, false);
        match (f_res, s_res) {
            (
                LocalClosureLookup::Resolved(f_body, f_interns),
                LocalClosureLookup::Resolved(s_body, s_interns),
            ) => {
                for &inp in f_body.signature.arguments.iter().skip(1) {
                    self.seed_closure(inp, TypeEscapeFlags::HOST_BOUNDARY, f_interns);
                }
                self.seed_closure(
                    f_body.signature.result,
                    TypeEscapeFlags::HOST_BOUNDARY,
                    f_interns,
                );
                for &inp in s_body.signature.arguments.iter().skip(1) {
                    self.seed_closure(inp, TypeEscapeFlags::HOST_BOUNDARY, s_interns);
                }
                true
            }
            (LocalClosureLookup::Rejected, _) | (_, LocalClosureLookup::Rejected) => false,
            (f_l, s_l) => {
                let mut resolve_or_hash = |lookup: LocalClosureLookup<'a>| -> Option<Hash128> {
                    match lookup {
                        LocalClosureLookup::Deferred(h) => Some(h),
                        LocalClosureLookup::Resolved(b, _) => {
                            let name = self.item_name_by_id(&b.item)?;
                            let h = name_hash(name);
                            self.item_signatures
                                .entry(h)
                                .or_insert_with(|| ItemSigFact {
                                    name_hash: h,
                                    is_fn: true,
                                    args: b.signature.arguments.clone(),
                                    result: b.signature.result,
                                });
                            Some(h)
                        }
                        LocalClosureLookup::Rejected => None,
                    }
                };
                let (Some(f_name_hash), Some(s_name_hash)) =
                    (resolve_or_hash(f_l), resolve_or_hash(s_l))
                else {
                    return false;
                };
                let mut fallback_types: Vec<TypeId> = call.arguments.iter().map(|a| a.ty).collect();
                fallback_types.push(call.destination.ty);
                self.deferred_opaque_markers
                    .insert(DeferredOpaqueMarker::ScopedTwoClosures {
                        f_name_hash,
                        s_name_hash,
                        fallback_types,
                        fallback_helper_hashes: self.collect_host_helper_hashes(call),
                    });
                true
            }
        }
    }

    fn handle_async_driver_marker(
        &mut self,
        intrinsic: HostIntrinsic,
        call: &Call,
        local: &TypeTable,
        interns: &'a Interns,
    ) -> bool {
        let is_promise = match intrinsic {
            HostIntrinsic::FuturePromise => true,
            HostIntrinsic::Spawn => false,
            _ => return false,
        };
        if call.arguments.len() != 1 {
            return false;
        }
        let Some(host) = call.semantic.host_payload() else {
            return false;
        };
        let helper_key = if is_promise {
            "poll_result"
        } else {
            "poll_once"
        };
        let Some(helper_ref) = host.helper(interns, helper_key) else {
            return false;
        };
        let Some(helper_name) = self
            .item_name_by_id(&helper_ref.item)
            .or_else(|| interns.str(helper_ref.link_name))
        else {
            return false;
        };
        if !self.is_offered(helper_name) {
            return false;
        }
        let Some(helper_item) = self.table.get(helper_name) else {
            return false;
        };
        let (future_peeled, complete) = peel_local_complete(call.arguments[0].ty, local);
        if !complete {
            return false;
        }
        let Some(future_desc) = local.get(future_peeled) else {
            return false;
        };
        if future_desc.layout.needs_drop() {
            let Some(glue_name) = self.drop_glue_name_for(call.arguments[0].ty, future_peeled)
            else {
                return false;
            };
            if !self.is_offered(glue_name) {
                return false;
            }
        }

        if let (Some(h_body), Some(h_interns)) = (
            helper_item.jir.body().and_then(Body::as_fn),
            helper_item.jir.interns(),
        ) {
            for arg in call.arguments.iter().skip(1) {
                self.seed_closure(arg.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
            }
            self.seed_closure(call.destination.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
            for &inp in h_body.signature.arguments.iter().skip(1) {
                self.seed_closure(inp, TypeEscapeFlags::HOST_BOUNDARY, h_interns);
            }
            self.seed_closure(
                h_body.signature.result,
                TypeEscapeFlags::HOST_BOUNDARY,
                h_interns,
            );
            true
        } else if helper_item.kind == ItemKind::Fn {
            let mut direct_boundary_types: Vec<TypeId> =
                call.arguments.iter().skip(1).map(|a| a.ty).collect();
            direct_boundary_types.push(call.destination.ty);
            let mut fallback_types: Vec<TypeId> = call.arguments.iter().map(|a| a.ty).collect();
            fallback_types.push(call.destination.ty);
            self.deferred_opaque_markers
                .insert(DeferredOpaqueMarker::SingleTarget {
                    target_name_hash: name_hash(helper_name),
                    direct_boundary_types,
                    fallback_types,
                    fallback_helper_hashes: self.collect_host_helper_hashes(call),
                });
            true
        } else {
            false
        }
    }

    fn is_offered_internal_static(&self, target: &StaticRef, interns: &Interns) -> bool {
        let Some(name_str) = interns.str(target.link_name) else {
            return false;
        };
        self.is_offered(name_str)
            && self
                .table
                .get(name_str)
                .is_some_and(|item| !item.linkage.is_exported() && item.dts.is_none())
    }

    fn record_static_path<'p>(
        &mut self,
        target: &StaticRef,
        path: impl IntoIterator<Item = &'p StaticStep>,
        interns: &Interns,
    ) {
        let Some(static_name) = interns.str(target.link_name) else {
            return;
        };
        let mut steps = Vec::new();
        for step in path {
            match step {
                StaticStep::Field(field_id) => {
                    let field_name = interns.str(*field_id).unwrap_or("").to_owned();
                    steps.push(StaticPathStep::Field(field_name));
                }
                StaticStep::Index(idx) => {
                    steps.push(StaticPathStep::Index(*idx));
                }
            }
        }
        if !steps.is_empty() {
            self.static_path_refs.insert(StaticPathFact {
                target_static: JsName::new(static_name.to_owned()),
                steps,
            });
        }
    }

    fn scan_operand_consts(
        &mut self,
        op: &Operand,
        local: &TypeTable,
        interns: &'a Interns,
        ref_roots: &mut BTreeSet<TypeId>,
    ) {
        let OperandKind::Constant(constant) = &op.kind else {
            return;
        };
        match constant {
            Constant::Pointer {
                target: GlobalReference::Static(stat),
                ..
            } => {
                if !self.is_offered_internal_static(stat, interns) {
                    self.seed_closure(op.ty, TypeEscapeFlags::UNLOWERED_REF, interns);
                }
            }
            Constant::Pointer {
                target: GlobalReference::Function(target),
                ..
            } => {
                let offered = interns
                    .str(target.link_name)
                    .is_some_and(|s| self.is_offered(s));
                if !offered {
                    self.seed_closure(op.ty, TypeEscapeFlags::UNLOWERED_REF, interns);
                }
            }
            Constant::Memory(tree) => {
                self.scan_const_tree(tree, op.ty, local, interns, 0, ref_roots);
            }
            _ => {}
        }
    }

    fn scan_const_tree(
        &mut self,
        tree: &ConstTree,
        ty: TypeId,
        local: &TypeTable,
        interns: &'a Interns,
        depth: u32,
        ref_roots: &mut BTreeSet<TypeId>,
    ) {
        if depth > 64 {
            self.mark_peeled_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED);
            return;
        }
        match tree {
            ConstTree::Global {
                target: GlobalReference::Static(stat),
                ..
            } => {
                if !self.is_offered_internal_static(stat, interns) {
                    self.seed_closure(ty, TypeEscapeFlags::UNLOWERED_REF, interns);
                }
            }
            ConstTree::StaticField { target, path } => {
                if !self.is_offered_internal_static(target, interns) {
                    self.seed_closure(ty, TypeEscapeFlags::UNLOWERED_REF, interns);
                }
                self.record_static_path(target, path.iter(), interns);
            }
            ConstTree::StaticSlice { target, path, .. } => {
                if !self.is_offered_internal_static(target, interns) {
                    self.seed_closure(ty, TypeEscapeFlags::UNLOWERED_REF, interns);
                }
                self.record_static_path(target, path.iter(), interns);
            }
            ConstTree::Global {
                target: GlobalReference::Function(target),
                ..
            } => {
                let offered = interns
                    .str(target.link_name)
                    .is_some_and(|s| self.is_offered(s));
                if !offered {
                    self.seed_closure(ty, TypeEscapeFlags::UNLOWERED_REF, interns);
                }
            }
            ConstTree::Reference(inner) => {
                let (peeled, _) = peel_local_complete(ty, local);
                if let Some(desc) = local.get(peeled) {
                    if let TypeKind::Reference { pointee, .. }
                    | TypeKind::RawPointer { pointee, .. } = desc.kind
                    {
                        self.scan_const_tree(inner, pointee, local, interns, depth + 1, ref_roots);
                    }
                }
            }
            ConstTree::Slice(elems) => {
                let (peeled, _) = peel_local_complete(ty, local);
                if let Some(desc) = local.get(peeled) {
                    let elem_ty = match desc.kind {
                        TypeKind::Slice(e) | TypeKind::Array { element: e, .. } => Some(e),
                        TypeKind::Reference { pointee, .. }
                        | TypeKind::RawPointer { pointee, .. } => {
                            let (pp, _) = peel_local_complete(pointee, local);
                            match local.get(pp).map(|d| &d.kind) {
                                Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => {
                                    Some(*e)
                                }
                                _ => Some(pointee),
                            }
                        }
                        _ => None,
                    };
                    if let Some(e) = elem_ty {
                        for elem in elems {
                            self.scan_const_tree(elem, e, local, interns, depth + 1, ref_roots);
                        }
                    }
                }
            }
            ConstTree::Aggregate(fields) => {
                self.scan_const_aggregate(fields, ty, local, interns, depth, ref_roots);
            }
            ConstTree::ConstSlot { elements, .. } => {
                let (peeled, _) = peel_local_complete(ty, local);
                if let Some(desc) = local.get(peeled) {
                    if let TypeKind::Reference { pointee, .. }
                    | TypeKind::RawPointer { pointee, .. } = desc.kind
                    {
                        for elem in elements {
                            self.scan_const_tree(
                                elem,
                                pointee,
                                local,
                                interns,
                                depth + 1,
                                ref_roots,
                            );
                        }
                    }
                }
            }
            ConstTree::Variant { variant, fields } => {
                let (peeled, _) = peel_local_complete(ty, local);
                if let Some(desc) = local.get(peeled) {
                    if let TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    } = &desc.kind
                    {
                        if let Some(v) = variants.get(*variant as usize) {
                            for (f, fd) in fields.iter().zip(&v.fields) {
                                self.scan_const_tree(
                                    f,
                                    fd.ty,
                                    local,
                                    interns,
                                    depth + 1,
                                    ref_roots,
                                );
                            }
                        }
                    }
                }
            }
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => {
                ref_roots.insert(*concrete);
                self.mark_peeled_direct(*concrete, TypeEscapeFlags::VTABLE_CONCRETE);
                if let ConstTree::Reference(inner) = data.as_ref() {
                    self.scan_const_tree(inner, *concrete, local, interns, depth + 1, ref_roots);
                } else {
                    self.scan_const_tree(data, *concrete, local, interns, depth + 1, ref_roots);
                }
                if let Some(vt_name) = interns.str(*vtable) {
                    if let Some(vt_item) = self.table.get(vt_name) {
                        for r in &vt_item.refs {
                            if let Some(ref_item) = self.table.get(r) {
                                if ref_item.kind == ItemKind::Fn && !self.is_offered(r.as_str()) {
                                    self.seed_closure(
                                        *concrete,
                                        TypeEscapeFlags::UNLOWERED_REF,
                                        interns,
                                    );
                                    if let (Some(rb), Some(ri)) =
                                        (ref_item.jir.body(), ref_item.jir.interns())
                                    {
                                        self.seed_signature_closure(
                                            rb,
                                            TypeEscapeFlags::UNLOWERED_REF,
                                            ri,
                                        );
                                    } else {
                                        self.deferred_sig_queries
                                            .entry(name_hash(r.as_str()))
                                            .or_default()
                                            .insert(TypeEscapeFlags::UNLOWERED_REF);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::Global {
                target: GlobalReference::Type(_),
                ..
            } => {}
        }
    }

    fn scan_const_aggregate(
        &mut self,
        fields: &[ConstTree],
        ty: TypeId,
        local: &TypeTable,
        interns: &'a Interns,
        depth: u32,
        ref_roots: &mut BTreeSet<TypeId>,
    ) {
        let (peeled, complete) = peel_local_complete(ty, local);
        if !complete {
            self.deferred_const_aggregates
                .insert((ty, fields.len() as u32));
            return;
        }
        let Some(desc) = local.get(peeled) else {
            self.deferred_const_aggregates
                .insert((ty, fields.len() as u32));
            return;
        };
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct {
                    fields: sfields, ..
                },
                ..
            } if fields.len() == sfields.len() => {
                match single_non_zst_field_local(sfields, local) {
                    Some(Some(_)) => {}
                    Some(None) => self.mark_peeled_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED),
                    None => {
                        self.deferred_const_aggregates
                            .insert((ty, fields.len() as u32));
                    }
                }
            }
            _ => self.mark_peeled_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED),
        }
        match &desc.kind {
            TypeKind::Array { element, .. } => {
                let elem = *element;
                for f in fields {
                    self.scan_const_tree(f, elem, local, interns, depth + 1, ref_roots);
                }
            }
            TypeKind::Tuple(elems) => {
                for (f, &e_ty) in fields.iter().zip(elems) {
                    self.scan_const_tree(f, e_ty, local, interns, depth + 1, ref_roots);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields: af, .. } | AdtKind::Union { fields: af, .. },
                ..
            } => {
                for (f, fd) in fields.iter().zip(af) {
                    self.scan_const_tree(f, fd.ty, local, interns, depth + 1, ref_roots);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if let Some(v) = variants.first() {
                    for (f, fd) in fields.iter().zip(&v.fields) {
                        self.scan_const_tree(f, fd.ty, local, interns, depth + 1, ref_roots);
                    }
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for (f, &u_ty) in fields.iter().zip(upvars) {
                    self.scan_const_tree(f, u_ty, local, interns, depth + 1, ref_roots);
                }
            }
            _ => {}
        }
    }

    fn collect_needed_types(
        &mut self,
        smi_high_bit_structs: &BTreeSet<TypeId>,
        smi_bad_fields: &BTreeSet<(TypeId, u32)>,
        all_map_entry_options: &BTreeSet<(TypeId, TypeId)>,
    ) -> BTreeSet<TypeId> {
        let mut worklist: Vec<TypeId> = Vec::with_capacity(self.referenced_types.len());
        worklist.extend(self.referenced_types.iter().copied());
        for sig in self.item_signatures.values() {
            worklist.extend(sig.args.iter().copied());
            worklist.push(sig.result);
        }
        worklist.extend(self.static_defs.values().copied());
        worklist.extend(self.static_field_names.keys().copied());
        worklist.extend(smi_high_bit_structs.iter().copied());
        worklist.extend(smi_bad_fields.iter().map(|&(ty, _)| ty));
        for &(_, from_ty, to_ty) in &self.deferred_smi_casts {
            worklist.push(from_ty);
            worklist.push(to_ty);
        }
        worklist.extend(self.deferred_const_aggregates.iter().map(|&(ty, _)| ty));
        worklist.extend(self.map_stored_dest_tys.iter().map(|&(_, ty)| ty));
        for &(a, b) in &self.cast_pairs {
            worklist.push(a);
            worklist.push(b);
        }
        for marker in &self.deferred_opaque_markers {
            match marker {
                DeferredOpaqueMarker::ModuleInitClosure { fallback_types, .. }
                | DeferredOpaqueMarker::ScopedTwoClosures { fallback_types, .. } => {
                    worklist.extend(fallback_types.iter().copied());
                }
                DeferredOpaqueMarker::SingleTarget {
                    direct_boundary_types,
                    fallback_types,
                    ..
                } => {
                    worklist.extend(direct_boundary_types.iter().copied());
                    worklist.extend(fallback_types.iter().copied());
                }
            }
        }
        for &(_, a, b) in &self.pod_flat_reinterp_ops {
            worklist.push(a);
            worklist.push(b);
        }
        worklist.extend(self.direct_flags.keys().copied());
        worklist.extend(self.peeled_direct_flags.keys().copied());
        worklist.extend(self.closure_seeds.keys().copied());
        worklist.extend(self.pod_flat_disqualified.iter().copied());
        worklist.extend(self.pod_flat_boundary_seeds.iter().copied());

        let mut map_entry_by_val: FastMap<TypeId, Vec<TypeId>> = FastMap::default();
        for &(val_ty, opt_ty) in all_map_entry_options {
            map_entry_by_val.entry(val_ty).or_default().push(opt_ty);
        }

        let mut needed: BTreeSet<TypeId> = BTreeSet::new();
        while let Some(ty) = worklist.pop() {
            if !needed.insert(ty) {
                continue;
            }
            for &interns in &self.interns_list {
                if let Some(desc) = interns.types.get(ty) {
                    for_each_child_type(desc, Some(interns), ChildTypeMode::Full, |child| {
                        if !needed.contains(&child) {
                            worklist.push(child);
                        }
                    });
                    if let TypeKind::FnDef { sig, .. } | TypeKind::FnPtr { sig } = desc.kind {
                        if let Some(sig_desc) = interns.sig(sig) {
                            let entry = self.fn_sig_edges.entry(ty).or_default();
                            entry.extend(sig_desc.inputs.iter().copied());
                            entry.insert(sig_desc.output);
                        }
                    }
                }
            }
            if let Some(opts) = map_entry_by_val.get(&ty) {
                for &opt_ty in opts {
                    if !needed.contains(&opt_ty) {
                        worklist.push(opt_ty);
                    }
                }
            }
        }
        needed
    }

    fn extract_needed_descriptor_facts(&mut self, needed: &BTreeSet<TypeId>) {
        // Also collect `fn_sig_edges` reachable from cross-partition decoded helper signatures
        // whose `Interns` was not directly owned by items in this partition.
        let extra_sig_interns: Vec<&Interns> = self
            .sig_interns_list
            .iter()
            .copied()
            .filter(|interns| !self.seen_interns.contains(&InternsKey::of(interns)))
            .collect();
        if !extra_sig_interns.is_empty() {
            let mut visited_sig: FastSet<TypeId> = FastSet::default();
            let mut sig_stack: Vec<TypeId> = self.closure_seeds.keys().copied().collect();
            while let Some(ty) = sig_stack.pop() {
                if !visited_sig.insert(ty) {
                    continue;
                }
                for &interns in extra_sig_interns.iter().chain(&self.interns_list) {
                    if let Some(desc) = interns.types.get(ty) {
                        for_each_child_type(desc, Some(interns), ChildTypeMode::Full, |child| {
                            if !visited_sig.contains(&child) {
                                sig_stack.push(child);
                            }
                        });
                        if let TypeKind::FnDef { sig, .. } | TypeKind::FnPtr { sig } = desc.kind {
                            if let Some(sig_desc) = interns.sig(sig) {
                                let entry = self.fn_sig_edges.entry(ty).or_default();
                                entry.extend(sig_desc.inputs.iter().copied());
                                entry.insert(sig_desc.output);
                            }
                        }
                    }
                }
            }
        }

        for &interns in &self.interns_list {
            if needed.len().saturating_mul(4) >= interns.types.len() {
                let mut local_disq = BTreeSet::new();
                check_local_universe_completeness(interns, &mut local_disq);
                for ty in local_disq {
                    if needed.contains(&ty) {
                        self.pod_flat_disqualified.insert(ty);
                    }
                }
            } else {
                check_needed_universe_completeness(
                    interns,
                    needed,
                    &mut self.pod_flat_disqualified,
                );
            }

            for &ty in needed {
                let Some(desc) = interns.types.get(ty) else {
                    continue;
                };
                match self.descriptors.get(&ty) {
                    Some(existing) => {
                        if !descriptors_structurally_agree(existing, desc) {
                            self.pod_flat_disqualified.insert(ty);
                        }
                    }
                    None => {
                        self.descriptors.insert(ty, desc.clone());
                    }
                }
                let dflags = descriptor_escape_flags(desc, interns);
                if dflags.contains(TypeEscapeFlags::REPR_C) {
                    self.direct_flags
                        .entry(ty)
                        .or_default()
                        .insert(TypeEscapeFlags::REPR_C | TypeEscapeFlags::NEWTYPE_PINNED);
                }
                if dflags.contains(TypeEscapeFlags::HOST_BOUNDARY) {
                    self.direct_flags
                        .entry(ty)
                        .or_default()
                        .insert(TypeEscapeFlags::HOST_BOUNDARY);
                }
                if dflags.contains(TypeEscapeFlags::UNSAFE_CELL) {
                    self.direct_flags
                        .entry(ty)
                        .or_default()
                        .insert(TypeEscapeFlags::UNSAFE_CELL | TypeEscapeFlags::NEWTYPE_PINNED);
                    self.closure_seeds
                        .entry(ty)
                        .or_default()
                        .insert(TypeEscapeFlags::MUTATED);
                }
                if let TypeKind::Adt {
                    kind: AdtKind::Struct { name, .. },
                    ..
                } = &desc.kind
                {
                    if matches!(
                        interns.str(*name),
                        Some(
                            "RangeFrom"
                                | "RangeTo"
                                | "RangeToInclusive"
                                | "MapEntry"
                                | "RawVec"
                                | "RawVecInner"
                        )
                    ) {
                        self.direct_flags
                            .entry(ty)
                            .or_default()
                            .insert(TypeEscapeFlags::NEWTYPE_PINNED);
                    }
                }
                if interns.export_schema(ty).is_some() {
                    self.pod_flat_boundary_seeds.insert(ty);
                }
            }
        }
    }

    fn finish(mut self, smi: SmiScanState) -> PartitionReprFacts {
        let (smi_high_bit_structs, smi_bad_fields) = smi.into_parts();
        let mut all_map_entry_options: BTreeSet<(TypeId, TypeId)> = BTreeSet::new();
        let mut all_enum_key_shapes: BTreeMap<TypeId, u8> = BTreeMap::new();
        for &interns in &self.interns_list {
            collect_interns_map_entry_options(interns, &mut all_map_entry_options);
            collect_interns_enum_key_shapes(interns, &mut all_enum_key_shapes);
        }
        let needed_types = self.collect_needed_types(
            &smi_high_bit_structs,
            &smi_bad_fields,
            &all_map_entry_options,
        );
        for (val_ty, opt_ty) in all_map_entry_options {
            if needed_types.contains(&val_ty) || needed_types.contains(&opt_ty) {
                self.map_entry_options.insert((val_ty, opt_ty));
            }
        }
        all_enum_key_shapes.retain(|ty, v| *v != 0 && needed_types.contains(ty));
        self.extract_needed_descriptor_facts(&needed_types);

        PartitionReprFacts {
            referenced_types: self.referenced_types.into_iter().collect(),
            descriptors: self.descriptors.into_values().collect(),
            direct_flags: self
                .direct_flags
                .into_iter()
                .map(|(ty, f)| (ty, flags_to_bits(f)))
                .collect(),
            peeled_direct_flags: self
                .peeled_direct_flags
                .into_iter()
                .map(|(ty, f)| (ty, flags_to_bits(f)))
                .collect(),
            closure_seeds: self
                .closure_seeds
                .into_iter()
                .map(|(ty, f)| (ty, flags_to_bits(f)))
                .collect(),
            fn_sig_edges: self
                .fn_sig_edges
                .into_iter()
                .map(|(ty, cs)| (ty, cs.into_iter().collect()))
                .collect(),
            cast_pairs: self.cast_pairs.into_iter().collect(),
            smi_high_bit_structs: smi_high_bit_structs.into_iter().collect(),
            smi_bad_fields: smi_bad_fields.into_iter().collect(),
            deferred_smi_casts: self.deferred_smi_casts.into_iter().collect(),
            deferred_const_aggregates: self.deferred_const_aggregates.into_iter().collect(),
            map_entry_options: self.map_entry_options.into_iter().collect(),
            map_stored_dest_tys: self.map_stored_dest_tys.into_iter().collect(),
            static_path_refs: self.static_path_refs.into_iter().collect(),
            static_defs: self.static_defs.into_iter().collect(),
            static_field_names: self
                .static_field_names
                .into_iter()
                .map(|(ty, fields)| (ty, fields.into_iter().collect()))
                .collect(),
            item_signatures: self.item_signatures.into_values().collect(),
            deferred_sig_queries: self
                .deferred_sig_queries
                .into_iter()
                .map(|(item_name_hash, f)| DeferredSigQuery {
                    item_name_hash,
                    flags_bits: flags_to_bits(f),
                })
                .collect(),
            deferred_opaque_markers: self.deferred_opaque_markers.into_iter().collect(),
            conservative_pod_flat: self.conservative_pod_flat,
            pod_flat_disqualified: self.pod_flat_disqualified.into_iter().collect(),
            pod_flat_boundary_seeds: self.pod_flat_boundary_seeds.into_iter().collect(),
            pod_flat_reinterp_ops: self.pod_flat_reinterp_ops.into_iter().collect(),
            has_discovered_chunk: self.has_discovered_chunk,
            taken_sentinel_names: self.taken_sentinel_names.into_iter().collect(),
            enum_key_shapes: all_enum_key_shapes.into_iter().collect(),
        }
    }
}

/// Sparse counterpart of [`check_local_universe_completeness`] restricted to `needed` types (which
/// are already transitively closed under [`ChildTypeMode::Full`]), avoiding O(|CGU|) scans when a
/// partition only uses a small fraction of its backing CGU's `TypeTable`.
fn check_needed_universe_completeness(
    interns: &Interns,
    needed: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    enum Frame {
        Enter(TypeId),
        Finish(TypeId),
    }

    fn raw_fields_of(desc: &TypeDescriptor) -> Option<&[FieldDescriptor]> {
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => Some(fields.as_slice()),
            TypeKind::Tuple(elems) if !elems.is_empty() && desc.js.fields.len() == elems.len() => {
                Some(desc.js.fields.as_slice())
            }
            _ => None,
        }
    }

    let types = &interns.types;
    let peel_local_step = |mut ty: TypeId| -> Option<TypeId> {
        let mut guard = TypeCycleGuard::default();
        while guard.insert(ty) {
            let desc = types.get(ty)?;
            if let Some(next) = transparent_step(desc) {
                ty = next;
                continue;
            }
            return Some(ty);
        }
        Some(ty)
    };

    let mut complete: FastMap<TypeId, bool> =
        FastMap::with_capacity_and_hasher(needed.len(), FastBuildHasher);
    let mut visiting: FastSet<TypeId> = FastSet::default();
    let mut stack: Vec<Frame> = Vec::new();

    for &root in needed {
        let Some(desc) = types.get(root) else {
            continue;
        };
        if raw_fields_of(desc).is_none() || complete.contains_key(&root) {
            continue;
        }
        stack.push(Frame::Enter(root));
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(ty) => {
                    if complete.contains_key(&ty) {
                        continue;
                    }
                    let Some(d) = types.get(ty) else {
                        complete.insert(ty, false);
                        continue;
                    };
                    let Some(fields) = raw_fields_of(d) else {
                        complete.insert(ty, true);
                        continue;
                    };
                    if !visiting.insert(ty) {
                        continue;
                    }
                    stack.push(Frame::Finish(ty));
                    for field in fields {
                        let Some(f_desc) = types.get(field.ty) else {
                            continue;
                        };
                        if f_desc.layout.is_zst() {
                            continue;
                        }
                        if let Some(leaf) = peel_local_step(field.ty) {
                            if let Some(leaf_desc) = types.get(leaf) {
                                if raw_fields_of(leaf_desc).is_some()
                                    && !complete.contains_key(&leaf)
                                    && !visiting.contains(&leaf)
                                {
                                    stack.push(Frame::Enter(leaf));
                                }
                            }
                        }
                    }
                }
                Frame::Finish(ty) => {
                    visiting.remove(&ty);
                    let ok = types.get(ty).and_then(raw_fields_of).is_some_and(|fields| {
                        fields.iter().all(|field| {
                            let Some(f_desc) = types.get(field.ty) else {
                                return false;
                            };
                            if f_desc.layout.is_zst() {
                                return true;
                            }
                            let Some(leaf) = peel_local_step(field.ty) else {
                                return false;
                            };
                            let Some(leaf_desc) = types.get(leaf) else {
                                return false;
                            };
                            match &leaf_desc.kind {
                                TypeKind::Array { element, .. } => {
                                    peel_local_step(*element).is_some()
                                }
                                TypeKind::Adt {
                                    kind: AdtKind::Struct { .. },
                                    ..
                                }
                                | TypeKind::Tuple(_) => {
                                    complete.get(&leaf).copied().unwrap_or(true)
                                }
                                _ => true,
                            }
                        })
                    });
                    complete.insert(ty, ok);
                    if !ok && needed.contains(&ty) {
                        disqualified.insert(ty);
                    }
                }
            }
        }
    }
}

/// Scans ONLY `partition_items` using ONLY those items' local `Interns` tables (no whole-program
/// `global_types` map required) and returns compact, deterministic, cacheable
/// [`PartitionReprFacts`].
pub fn scan_partition_repr_facts<S, I, D>(
    table: &BTreeMap<JsName, LinkItem>,
    partition_items: &[JsName],
    offered_set: &BTreeSet<S>,
    items_by_id: &BTreeMap<ItemId, I>,
    drop_glue_by_ty: &BTreeMap<TypeId, D>,
    opts: &Opts,
) -> PartitionReprFacts
where
    S: Borrow<str> + Ord,
    I: Borrow<str>,
    D: Borrow<str>,
{
    let mut scanner = PartitionScanner::new(table, offered_set, items_by_id, drop_glue_by_ty, opts);
    let mut smi = SmiScanState::default();
    let mut seen_names: BTreeSet<&str> = BTreeSet::new();
    for name in partition_items {
        if !seen_names.insert(name.as_str()) {
            continue;
        }
        if let Some(item) = table.get(name) {
            scanner.scan_item(item, &mut smi);
        }
    }
    scanner.finish(smi)
}

// Stable wire bit positions matching `super::scan::FLAG_BITS` / `TypeEscapeFlags`.
const BIT_EXPORTED: u16 = 1 << 0;
const BIT_HOST_BOUNDARY: u16 = 1 << 1;
const BIT_REPR_C: u16 = 1 << 2;
const BIT_VTABLE_CONCRETE: u16 = 1 << 3;
const BIT_RAW_PTR_TAKEN: u16 = 1 << 4;
const BIT_TRANSMUTED: u16 = 1 << 5;
const BIT_UNSAFE_CELL: u16 = 1 << 6;
const BIT_STATIC_INIT: u16 = 1 << 7;
const BIT_UNLOWERED_REF: u16 = 1 << 8;
const BIT_MUTATED: u16 = 1 << 9;
const BIT_NEWTYPE_PINNED: u16 = 1 << 10;
const BITS_ALL_VALID: u16 = (1 << 11) - 1;
const BITS_ENUM_PINNED: u16 = BIT_EXPORTED | BIT_HOST_BOUNDARY | BIT_REPR_C | BIT_UNLOWERED_REF;
const BITS_BOUNDARY_WALK: u16 = BIT_EXPORTED | BIT_HOST_BOUNDARY | BIT_UNLOWERED_REF;
const BITS_SMI_DISQUALIFIED: u16 = BITS_ENUM_PINNED | BIT_STATIC_INIT | BIT_TRANSMUTED;

#[inline]
const fn wire_bits_to_u16(bits: u32) -> u16 {
    (bits as u16) & BITS_ALL_VALID
}

#[inline]
fn debug_assert_flag_bits_match() {
    debug_assert_eq!(
        u32::from(BIT_EXPORTED),
        flags_to_bits(TypeEscapeFlags::EXPORTED)
    );
    debug_assert_eq!(
        u32::from(BIT_HOST_BOUNDARY),
        flags_to_bits(TypeEscapeFlags::HOST_BOUNDARY)
    );
    debug_assert_eq!(
        u32::from(BIT_REPR_C),
        flags_to_bits(TypeEscapeFlags::REPR_C)
    );
    debug_assert_eq!(
        u32::from(BIT_VTABLE_CONCRETE),
        flags_to_bits(TypeEscapeFlags::VTABLE_CONCRETE)
    );
    debug_assert_eq!(
        u32::from(BIT_RAW_PTR_TAKEN),
        flags_to_bits(TypeEscapeFlags::RAW_PTR_TAKEN)
    );
    debug_assert_eq!(
        u32::from(BIT_TRANSMUTED),
        flags_to_bits(TypeEscapeFlags::TRANSMUTED)
    );
    debug_assert_eq!(
        u32::from(BIT_UNSAFE_CELL),
        flags_to_bits(TypeEscapeFlags::UNSAFE_CELL)
    );
    debug_assert_eq!(
        u32::from(BIT_STATIC_INIT),
        flags_to_bits(TypeEscapeFlags::STATIC_INIT)
    );
    debug_assert_eq!(
        u32::from(BIT_UNLOWERED_REF),
        flags_to_bits(TypeEscapeFlags::UNLOWERED_REF)
    );
    debug_assert_eq!(
        u32::from(BIT_MUTATED),
        flags_to_bits(TypeEscapeFlags::MUTATED)
    );
    debug_assert_eq!(
        u32::from(BIT_NEWTYPE_PINNED),
        flags_to_bits(TypeEscapeFlags::NEWTYPE_PINNED)
    );
}

/// Dense `u32`-indexed global type descriptor graph backed by `Cow<'a, TypeDescriptor>` so
/// non-mutated descriptors are never cloned and every type lookup is O(1) without B-tree hops.
struct DenseTypeGraph<'a> {
    ids: Vec<TypeId>,
    descs: Vec<Cow<'a, TypeDescriptor>>,
    id_to_idx: FastMap<TypeId, u32>,
}

impl<'a> DenseTypeGraph<'a> {
    fn from_merged(raw: FastMap<TypeId, &'a TypeDescriptor>) -> Self {
        let mut entries: Vec<(TypeId, &'a TypeDescriptor)> = raw.into_iter().collect();
        entries.sort_unstable_by_key(|&(id, _)| id);
        let n = entries.len();
        let mut ids = Vec::with_capacity(n);
        let mut descs = Vec::with_capacity(n);
        let mut id_to_idx = FastMap::with_capacity_and_hasher(n, FastBuildHasher);
        for (idx, (id, desc)) in entries.into_iter().enumerate() {
            ids.push(id);
            descs.push(Cow::Borrowed(desc));
            id_to_idx.insert(id, idx as u32);
        }
        Self {
            ids,
            descs,
            id_to_idx,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    #[inline]
    fn idx_of(&self, ty: TypeId) -> Option<u32> {
        self.id_to_idx.get(&ty).copied()
    }

    #[inline]
    fn get(&self, ty: TypeId) -> Option<&TypeDescriptor> {
        self.id_to_idx
            .get(&ty)
            .map(|&idx| self.descs[idx as usize].as_ref())
    }

    #[inline]
    fn desc(&self, idx: u32) -> &TypeDescriptor {
        self.descs[idx as usize].as_ref()
    }

    #[inline]
    fn is_zst(&self, ty: TypeId) -> bool {
        self.get(ty).is_some_and(|d| d.layout.is_zst())
    }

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

    fn single_non_zst_field(&self, fields: &[FieldDescriptor]) -> Option<(u32, TypeId)> {
        let mut found = None;
        for (idx, field) in fields.iter().enumerate() {
            if self.is_zst(field.ty) {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some((idx as u32, field.ty));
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

    /// Collects the `ChildTypeMode::Full` transitive closure of `roots` into a sorted `BTreeMap`
    /// subset for interoperating with `BTreeMap`-based planners without cloning all types.
    fn collect_subset_btree(
        &self,
        roots: impl IntoIterator<Item = TypeId>,
    ) -> BTreeMap<TypeId, TypeDescriptor> {
        let mut visited: Vec<bool> = vec![false; self.len()];
        let mut stack: Vec<u32> = Vec::new();
        for ty in roots {
            if let Some(idx) = self.idx_of(ty) {
                if !visited[idx as usize] {
                    visited[idx as usize] = true;
                    stack.push(idx);
                }
            }
        }
        let mut selected: Vec<u32> = Vec::with_capacity(stack.len());
        while let Some(idx) = stack.pop() {
            selected.push(idx);
            let desc = self.desc(idx);
            for_each_child_type(desc, None, ChildTypeMode::Full, |child| {
                if let Some(c_idx) = self.idx_of(child) {
                    if !visited[c_idx as usize] {
                        visited[c_idx as usize] = true;
                        stack.push(c_idx);
                    }
                }
            });
        }
        selected.sort_unstable();
        selected
            .into_iter()
            .map(|idx| {
                (
                    self.ids[idx as usize],
                    self.descs[idx as usize].as_ref().clone(),
                )
            })
            .collect()
    }
}

struct DenseAudit {
    flags: Vec<u16>,
    closure_done: Vec<u16>,
    extra_flags: FastMap<TypeId, u16>,
    extra_closure_done: FastMap<TypeId, u16>,
}

impl DenseAudit {
    fn new(n: usize) -> Self {
        Self {
            flags: vec![0; n],
            closure_done: vec![0; n],
            extra_flags: FastMap::default(),
            extra_closure_done: FastMap::default(),
        }
    }

    #[inline]
    fn mark_direct_idx(&mut self, idx: u32, bits: u16) {
        self.flags[idx as usize] |= bits;
    }

    #[inline]
    fn mark_direct(&mut self, graph: &DenseTypeGraph<'_>, ty: TypeId, bits: u16) {
        if bits == 0 {
            return;
        }
        if let Some(idx) = graph.idx_of(ty) {
            self.flags[idx as usize] |= bits;
        } else {
            *self.extra_flags.entry(ty).or_insert(0) |= bits;
        }
    }

    #[inline]
    fn flags_of(&self, graph: &DenseTypeGraph<'_>, ty: TypeId) -> u16 {
        if let Some(idx) = graph.idx_of(ty) {
            self.flags[idx as usize]
        } else {
            self.extra_flags.get(&ty).copied().unwrap_or(0)
        }
    }

    #[inline]
    fn has_idx(&self, idx: u32, bit: u16) -> bool {
        (self.flags[idx as usize] & bit) == bit
    }

    #[inline]
    fn intersects_idx(&self, idx: u32, mask: u16) -> bool {
        (self.flags[idx as usize] & mask) != 0
    }

    #[inline]
    fn has(&self, graph: &DenseTypeGraph<'_>, ty: TypeId, bit: u16) -> bool {
        (self.flags_of(graph, ty) & bit) == bit
    }
}

fn lookup_static_field_next_dense(
    peeled: TypeId,
    wanted: &str,
    graph: &DenseTypeGraph<'_>,
    static_field_names: &FastMap<TypeId, FastMap<u32, &str>>,
) -> Option<TypeId> {
    let desc = graph.get(peeled)?;
    let fields = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
            ..
        } => fields.as_slice(),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => variants.first()?.fields.as_slice(),
        _ => return None,
    };
    let named = static_field_names.get(&peeled);
    for (idx, field) in fields.iter().enumerate() {
        let matches = match field.key {
            FieldKey::Name(_) => named
                .and_then(|m| m.get(&(idx as u32)))
                .is_some_and(|&fname| fname == wanted),
            FieldKey::Index(i) => {
                wanted
                    .strip_prefix('_')
                    .and_then(|rest| rest.parse::<u32>().ok())
                    == Some(i)
            }
            FieldKey::Transparent => false,
        };
        if matches {
            return Some(field.ty);
        }
    }
    None
}

fn apply_static_path_for_enum_dense(
    fact: &StaticPathFact,
    static_defs: &FastMap<&str, TypeId>,
    static_field_names: &FastMap<TypeId, FastMap<u32, &str>>,
    graph: &DenseTypeGraph<'_>,
    audit: &mut DenseAudit,
    closure_seeds: &mut FastMap<TypeId, u16>,
) {
    let Some(&s_ty) = static_defs.get(fact.target_static.as_str()) else {
        return;
    };
    let mut cur = s_ty;
    for step in &fact.steps {
        let peeled = graph.peel(cur);
        match step {
            StaticPathStep::Field(wanted) => {
                audit.mark_direct(graph, cur, BIT_NEWTYPE_PINNED);
                audit.mark_direct(graph, peeled, BIT_NEWTYPE_PINNED);
                let Some(next_ty) =
                    lookup_static_field_next_dense(peeled, wanted, graph, static_field_names)
                else {
                    *closure_seeds.entry(s_ty).or_insert(0) |= BIT_NEWTYPE_PINNED;
                    return;
                };
                cur = next_ty;
            }
            StaticPathStep::Index(idx) => {
                let next = graph.get(peeled).and_then(|desc| match &desc.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => Some(*element),
                    TypeKind::Tuple(elems) => elems.get(*idx as usize).copied(),
                    _ => None,
                });
                let Some(next_ty) = next else {
                    *closure_seeds.entry(s_ty).or_insert(0) |= BIT_NEWTYPE_PINNED;
                    return;
                };
                cur = next_ty;
            }
        }
    }
}

fn apply_static_path_for_pod_dense(
    fact: &StaticPathFact,
    static_defs: &FastMap<&str, TypeId>,
    static_field_names: &FastMap<TypeId, FastMap<u32, &str>>,
    graph: &DenseTypeGraph<'_>,
    pod_disq: &mut [bool],
    pod_boundary_seeds: &mut Vec<TypeId>,
) {
    let Some(&s_ty) = static_defs.get(fact.target_static.as_str()) else {
        return;
    };
    let mut cur = s_ty;
    for step in &fact.steps {
        let peeled = graph.peel(cur);
        match step {
            StaticPathStep::Field(wanted) => {
                if let Some(i) = graph.idx_of(cur) {
                    pod_disq[i as usize] = true;
                }
                if let Some(i) = graph.idx_of(peeled) {
                    pod_disq[i as usize] = true;
                }
                let Some(next_ty) =
                    lookup_static_field_next_dense(peeled, wanted, graph, static_field_names)
                else {
                    pod_boundary_seeds.push(s_ty);
                    return;
                };
                cur = next_ty;
            }
            StaticPathStep::Index(idx) => {
                let Some(desc) = graph.get(peeled) else {
                    pod_boundary_seeds.push(s_ty);
                    return;
                };
                match &desc.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                        cur = *element;
                    }
                    TypeKind::Tuple(elems) => {
                        if let Some(i) = graph.idx_of(cur) {
                            pod_disq[i as usize] = true;
                        }
                        if let Some(i) = graph.idx_of(peeled) {
                            pod_disq[i as usize] = true;
                        }
                        let Some(&next_ty) = elems.get(*idx as usize) else {
                            pod_boundary_seeds.push(s_ty);
                            return;
                        };
                        cur = next_ty;
                    }
                    _ => {
                        pod_boundary_seeds.push(s_ty);
                        return;
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct MergedReprFacts<'a> {
    descriptors: FastMap<TypeId, &'a TypeDescriptor>,
    direct_flags: FastMap<TypeId, u32>,
    peeled_direct_flags: FastMap<TypeId, u32>,
    closure_seeds: FastMap<TypeId, u32>,
    fn_sig_edges: FastMap<TypeId, FastSet<TypeId>>,
    cast_pairs: FastSet<(TypeId, TypeId)>,
    smi_high_bit_structs: FastSet<TypeId>,
    smi_bad_fields: FastSet<(TypeId, u32)>,
    deferred_smi_casts: FastSet<(bool, TypeId, TypeId)>,
    deferred_const_aggregates: FastSet<(TypeId, u32)>,
    map_entry_options: FastSet<(TypeId, TypeId)>,
    map_stored_dest_tys: FastSet<(bool, TypeId)>,
    conservative_pod_flat: bool,
    pod_disqualified: FastSet<TypeId>,
    pod_boundary_seeds: FastSet<TypeId>,
    pod_reinterp_ops: FastSet<(u8, TypeId, TypeId)>,
    any_discovered_chunk: bool,
    taken_sentinel_names: BTreeSet<&'a str>,
    enum_key_shapes: FastMap<TypeId, u8>,
    any_deferred_sig: bool,
    any_static_paths: bool,
}

impl<'a> MergedReprFacts<'a> {
    fn with_chunk_capacity(chunk: &[&'a PartitionReprFacts], skip_pod_flat: bool) -> Self {
        let mut max_descs = 0usize;
        let mut sum_descs = 0usize;
        let mut sum_direct = 0usize;
        let mut sum_closure = 0usize;
        let mut sum_fn_sig = 0usize;
        for &p in chunk {
            max_descs = max_descs.max(p.descriptors.len());
            sum_descs += p.descriptors.len();
            sum_direct += p.direct_flags.len();
            sum_closure += p.closure_seeds.len();
            sum_fn_sig += p.fn_sig_edges.len();
        }
        let desc_cap = (max_descs * 2).min(sum_descs);
        let direct_cap = sum_direct.min(desc_cap);
        let closure_cap = sum_closure.min(desc_cap);
        let fn_sig_cap = sum_fn_sig.min(desc_cap);
        Self {
            descriptors: FastMap::with_capacity_and_hasher(desc_cap, FastBuildHasher),
            direct_flags: FastMap::with_capacity_and_hasher(direct_cap, FastBuildHasher),
            peeled_direct_flags: FastMap::default(),
            closure_seeds: FastMap::with_capacity_and_hasher(closure_cap, FastBuildHasher),
            fn_sig_edges: FastMap::with_capacity_and_hasher(fn_sig_cap, FastBuildHasher),
            cast_pairs: FastSet::default(),
            smi_high_bit_structs: FastSet::default(),
            smi_bad_fields: FastSet::default(),
            deferred_smi_casts: FastSet::default(),
            deferred_const_aggregates: FastSet::default(),
            map_entry_options: FastSet::default(),
            map_stored_dest_tys: FastSet::default(),
            conservative_pod_flat: skip_pod_flat,
            pod_disqualified: FastSet::default(),
            pod_boundary_seeds: FastSet::default(),
            pod_reinterp_ops: FastSet::default(),
            any_discovered_chunk: false,
            taken_sentinel_names: BTreeSet::new(),
            enum_key_shapes: FastMap::default(),
            any_deferred_sig: false,
            any_static_paths: false,
        }
    }

    fn absorb_partition(&mut self, part: &'a PartitionReprFacts, skip_pod_flat: bool) {
        for desc in &part.descriptors {
            match self.descriptors.entry(desc.id) {
                std::collections::hash_map::Entry::Occupied(entry) => {
                    if !skip_pod_flat {
                        let existing = *entry.get();
                        if !std::ptr::eq(existing, desc)
                            && !self.pod_disqualified.contains(&desc.id)
                            && !descriptors_structurally_agree(existing, desc)
                        {
                            self.pod_disqualified.insert(desc.id);
                        }
                    }
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(desc);
                }
            }
        }
        for &(ty, bits) in &part.direct_flags {
            if bits != 0 {
                *self.direct_flags.entry(ty).or_insert(0) |= bits;
            }
        }
        for &(ty, bits) in &part.peeled_direct_flags {
            if bits != 0 {
                *self.peeled_direct_flags.entry(ty).or_insert(0) |= bits;
            }
        }
        for &(ty, bits) in &part.closure_seeds {
            if bits != 0 {
                *self.closure_seeds.entry(ty).or_insert(0) |= bits;
            }
        }
        for (fn_ty, children) in &part.fn_sig_edges {
            self.fn_sig_edges
                .entry(*fn_ty)
                .or_default()
                .extend(children.iter().copied());
        }
        self.cast_pairs.extend(part.cast_pairs.iter().copied());
        self.smi_high_bit_structs
            .extend(part.smi_high_bit_structs.iter().copied());
        self.smi_bad_fields
            .extend(part.smi_bad_fields.iter().copied());
        self.deferred_smi_casts
            .extend(part.deferred_smi_casts.iter().copied());
        self.deferred_const_aggregates
            .extend(part.deferred_const_aggregates.iter().copied());
        self.map_entry_options
            .extend(part.map_entry_options.iter().copied());
        self.map_stored_dest_tys
            .extend(part.map_stored_dest_tys.iter().copied());

        self.conservative_pod_flat |= part.conservative_pod_flat;
        if !skip_pod_flat {
            self.pod_disqualified
                .extend(part.pod_flat_disqualified.iter().copied());
            self.pod_boundary_seeds
                .extend(part.pod_flat_boundary_seeds.iter().copied());
            self.pod_reinterp_ops.extend(
                part.pod_flat_reinterp_ops
                    .iter()
                    .map(|&(k, a, b)| (k.to_u8(), a, b)),
            );
        }

        self.any_discovered_chunk |= part.has_discovered_chunk;
        self.taken_sentinel_names
            .extend(part.taken_sentinel_names.iter().map(String::as_str));
        for &(ty, shape) in &part.enum_key_shapes {
            self.enum_key_shapes
                .entry(ty)
                .and_modify(|prev| {
                    if *prev != shape {
                        *prev = 0;
                    }
                })
                .or_insert(shape);
        }
        self.any_deferred_sig |=
            !part.deferred_sig_queries.is_empty() || !part.deferred_opaque_markers.is_empty();
        self.any_static_paths |= !part.static_path_refs.is_empty();
    }

    fn merge_from(&mut self, other: Self, skip_pod_flat: bool) {
        // Order-independent associative reduction: `self` precedes `other` in slice order so the
        // earliest descriptor wins on key collision, matching sequential `facts` order exactly.
        if !skip_pod_flat {
            self.pod_disqualified.extend(other.pod_disqualified);
        }
        for (id, desc) in other.descriptors {
            match self.descriptors.entry(id) {
                std::collections::hash_map::Entry::Occupied(entry) => {
                    if !skip_pod_flat {
                        let existing = *entry.get();
                        if !std::ptr::eq(existing, desc)
                            && !self.pod_disqualified.contains(&id)
                            && !descriptors_structurally_agree(existing, desc)
                        {
                            self.pod_disqualified.insert(id);
                        }
                    }
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(desc);
                }
            }
        }
        for (ty, bits) in other.direct_flags {
            *self.direct_flags.entry(ty).or_insert(0) |= bits;
        }
        for (ty, bits) in other.peeled_direct_flags {
            *self.peeled_direct_flags.entry(ty).or_insert(0) |= bits;
        }
        for (ty, bits) in other.closure_seeds {
            *self.closure_seeds.entry(ty).or_insert(0) |= bits;
        }
        for (fn_ty, children) in other.fn_sig_edges {
            match self.fn_sig_edges.entry(fn_ty) {
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    let dst = entry.get_mut();
                    if dst.len() < children.len() {
                        let old = std::mem::replace(dst, children);
                        dst.extend(old);
                    } else {
                        dst.extend(children);
                    }
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(children);
                }
            }
        }
        self.cast_pairs.extend(other.cast_pairs);
        self.smi_high_bit_structs.extend(other.smi_high_bit_structs);
        self.smi_bad_fields.extend(other.smi_bad_fields);
        self.deferred_smi_casts.extend(other.deferred_smi_casts);
        self.deferred_const_aggregates
            .extend(other.deferred_const_aggregates);
        self.map_entry_options.extend(other.map_entry_options);
        self.map_stored_dest_tys.extend(other.map_stored_dest_tys);
        self.conservative_pod_flat |= other.conservative_pod_flat;
        if !skip_pod_flat {
            self.pod_boundary_seeds.extend(other.pod_boundary_seeds);
            self.pod_reinterp_ops.extend(other.pod_reinterp_ops);
        }
        self.any_discovered_chunk |= other.any_discovered_chunk;
        self.taken_sentinel_names.extend(other.taken_sentinel_names);
        for (ty, shape) in other.enum_key_shapes {
            self.enum_key_shapes
                .entry(ty)
                .and_modify(|prev| {
                    if *prev != shape {
                        *prev = 0;
                    }
                })
                .or_insert(shape);
        }
        self.any_deferred_sig |= other.any_deferred_sig;
        self.any_static_paths |= other.any_static_paths;
    }
}

fn merge_partition_facts_chunk<'a>(
    chunk: &[&'a PartitionReprFacts],
    skip_pod_flat: bool,
) -> MergedReprFacts<'a> {
    let mut acc = MergedReprFacts::with_chunk_capacity(chunk, skip_pod_flat);
    for &part in chunk {
        acc.absorb_partition(part, skip_pod_flat);
    }
    acc
}

fn merge_all_partition_facts<'a>(
    facts: &[&'a PartitionReprFacts],
    skip_pod_flat: bool,
) -> MergedReprFacts<'a> {
    let workers = crate::par::num_threads();
    if facts.len() >= 16 && workers > 1 {
        let n_chunks = (workers * 2).clamp(2, facts.len());
        let chunk_size = facts.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<&[&'a PartitionReprFacts]> = facts.chunks(chunk_size).collect();
        let mut partials = crate::par::map(&chunks, |chunk| {
            merge_partition_facts_chunk(chunk, skip_pod_flat)
        });
        while partials.len() > 2 {
            let mut pairs: Vec<(MergedReprFacts<'a>, Option<MergedReprFacts<'a>>)> =
                Vec::with_capacity(partials.len().div_ceil(2));
            let mut iter = partials.into_iter();
            while let Some(left) = iter.next() {
                pairs.push((left, iter.next()));
            }
            partials = crate::par::map_owned(pairs, |(mut left, right)| {
                if let Some(r) = right {
                    left.merge_from(r, skip_pod_flat);
                }
                left
            });
        }
        let mut iter = partials.into_iter();
        let mut merged = iter.next().unwrap_or_default();
        if let Some(second) = iter.next() {
            merged.merge_from(second, skip_pod_flat);
        }
        merged
    } else {
        merge_partition_facts_chunk(facts, skip_pod_flat)
    }
}

fn option_ref_inner_pointee_dense(graph: &DenseTypeGraph<'_>, ty: TypeId) -> Option<TypeId> {
    let desc = graph.get(graph.peel(ty))?;
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    let some_field = variants.iter().find(|v| v.fields.len() == 1)?.fields[0].ty;
    let ref_desc = graph.get(graph.peel(some_field))?;
    match ref_desc.kind {
        TypeKind::Reference { pointee, .. } => Some(pointee),
        _ => None,
    }
}

fn slice_of_ref_pointee_dense(graph: &DenseTypeGraph<'_>, ty: TypeId) -> Option<TypeId> {
    let ref_desc = graph.get(graph.peel(ty))?;
    let TypeKind::Reference { pointee, .. } = ref_desc.kind else {
        return None;
    };
    let slice_desc = graph.get(graph.peel(pointee))?;
    let TypeKind::Slice(elem) = slice_desc.kind else {
        return None;
    };
    let elem_desc = graph.get(graph.peel(elem))?;
    match elem_desc.kind {
        TypeKind::Reference { pointee, .. } => Some(pointee),
        _ => None,
    }
}

fn apply_global_descriptor_pins_dense(graph: &DenseTypeGraph<'_>, audit: &mut DenseAudit) {
    for idx in 0..graph.len() {
        let desc = graph.desc(idx as u32);
        if desc.candidate().is_special_repr()
            || desc.boundary_kind() != BoundaryKind::None
            || desc.iterator() != IteratorIdentity::None
        {
            audit.mark_direct_idx(idx as u32, BIT_NEWTYPE_PINNED);
            if let TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } = &desc.kind
            {
                for field in &desc.js.fields {
                    audit.mark_direct(graph, field.ty, BIT_NEWTYPE_PINNED);
                    let peeled = graph.peel(field.ty);
                    audit.mark_direct(graph, peeled, BIT_NEWTYPE_PINNED);
                }
                for f in fields {
                    audit.mark_direct(graph, f.ty, BIT_NEWTYPE_PINNED);
                    let peeled = graph.peel(f.ty);
                    audit.mark_direct(graph, peeled, BIT_NEWTYPE_PINNED);
                }
            }
        }
    }
}

struct DenseFnSigEdges {
    dense: FastMap<u32, Vec<TypeId>>,
    extra: FastMap<TypeId, Vec<TypeId>>,
}

impl DenseFnSigEdges {
    fn from_merged(graph: &DenseTypeGraph<'_>, raw: FastMap<TypeId, FastSet<TypeId>>) -> Self {
        let mut dense: FastMap<u32, Vec<TypeId>> =
            FastMap::with_capacity_and_hasher(raw.len(), FastBuildHasher);
        let mut extra: FastMap<TypeId, Vec<TypeId>> = FastMap::default();
        for (fn_ty, children) in raw {
            let list: Vec<TypeId> = children.into_iter().collect();
            if let Some(idx) = graph.idx_of(fn_ty) {
                dense.insert(idx, list);
            } else {
                extra.insert(fn_ty, list);
            }
        }
        Self { dense, extra }
    }
}

/// Single-pass dense worklist propagation over `(ChildTypeMode::Full ∪ fn_sig_edges)*`, replacing
/// the two-pass `BTreeMap`-backed `propagate_closure_seeds`.
fn propagate_closure_seeds_dense(
    graph: &DenseTypeGraph<'_>,
    fn_sig_edges: &DenseFnSigEdges,
    seeds: &FastMap<TypeId, u16>,
    audit: &mut DenseAudit,
) {
    let mut stack: Vec<(u32, u16)> = Vec::with_capacity(seeds.len());
    let mut extra_stack: Vec<(TypeId, u16)> = Vec::new();
    for (&ty, &bits) in seeds {
        if bits == 0 {
            continue;
        }
        if let Some(idx) = graph.idx_of(ty) {
            stack.push((idx, bits));
        } else {
            extra_stack.push((ty, bits));
        }
    }

    let has_sig_edges = !fn_sig_edges.dense.is_empty() || !fn_sig_edges.extra.is_empty();

    loop {
        while let Some((idx, bits)) = stack.pop() {
            let done = &mut audit.closure_done[idx as usize];
            let new_bits = bits & !*done;
            if new_bits == 0 {
                continue;
            }
            *done |= new_bits;
            audit.flags[idx as usize] |= new_bits;
            let desc = graph.desc(idx);
            let child_bits = if desc.boundary_kind() == BoundaryKind::HostBox {
                new_bits & !(BIT_EXPORTED | BIT_HOST_BOUNDARY)
            } else {
                new_bits
            };
            if child_bits != 0 {
                for_each_child_type(desc, None, ChildTypeMode::Full, |child| {
                    if let Some(c_idx) = graph.idx_of(child) {
                        if (child_bits & !audit.closure_done[c_idx as usize]) != 0 {
                            stack.push((c_idx, child_bits));
                        }
                    } else {
                        let prev = audit.extra_closure_done.get(&child).copied().unwrap_or(0);
                        if (child_bits & !prev) != 0 {
                            extra_stack.push((child, child_bits));
                        }
                    }
                });
            }
            if has_sig_edges {
                if let Some(sig_children) = fn_sig_edges.dense.get(&idx) {
                    for &child in sig_children {
                        if let Some(c_idx) = graph.idx_of(child) {
                            if (new_bits & !audit.closure_done[c_idx as usize]) != 0 {
                                stack.push((c_idx, new_bits));
                            }
                        } else {
                            let prev = audit.extra_closure_done.get(&child).copied().unwrap_or(0);
                            if (new_bits & !prev) != 0 {
                                extra_stack.push((child, new_bits));
                            }
                        }
                    }
                }
            }
        }
        let Some((ty, bits)) = extra_stack.pop() else {
            break;
        };
        let done = audit.extra_closure_done.entry(ty).or_insert(0);
        let new_bits = bits & !*done;
        if new_bits == 0 {
            continue;
        }
        *done |= new_bits;
        *audit.extra_flags.entry(ty).or_insert(0) |= new_bits;
        if let Some(sig_children) = fn_sig_edges.extra.get(&ty) {
            for &child in sig_children {
                if let Some(c_idx) = graph.idx_of(child) {
                    if (new_bits & !audit.closure_done[c_idx as usize]) != 0 {
                        stack.push((c_idx, new_bits));
                    }
                } else {
                    let prev = audit.extra_closure_done.get(&child).copied().unwrap_or(0);
                    if (new_bits & !prev) != 0 {
                        extra_stack.push((child, new_bits));
                    }
                }
            }
        }
    }
}

fn exclude_boundary_host_hashmap_entry_options_dense(
    graph: &DenseTypeGraph<'_>,
    map_entry_options: &FastSet<(TypeId, TypeId)>,
    audit: &mut DenseAudit,
) {
    let mut val_tys: FastSet<TypeId> = FastSet::default();
    for (idx, &done) in audit.closure_done.iter().enumerate() {
        if (done & BITS_BOUNDARY_WALK) == 0 {
            continue;
        }
        let desc = graph.desc(idx as u32);
        if desc.boundary_kind() != BoundaryKind::HostHashMap {
            continue;
        }
        if let TypeKind::Adt { args, .. } = &desc.kind {
            if let Some(&val_ty) = args.get(1) {
                val_tys.insert(val_ty);
            }
        }
    }
    if val_tys.is_empty() {
        return;
    }

    for &(val_ty, opt_ty) in map_entry_options {
        if val_tys.contains(&val_ty) {
            let peeled = graph.peel(opt_ty);
            audit.mark_direct(graph, peeled, BIT_UNLOWERED_REF);
        }
    }

    for idx in 0..graph.len() {
        let desc = graph.desc(idx as u32);
        if desc.boundary_kind() != BoundaryKind::Option {
            continue;
        }
        let TypeKind::Adt {
            args,
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        let matches_val = args.first().is_some_and(|t| val_tys.contains(t))
            || variants
                .iter()
                .any(|v| v.fields.len() == 1 && val_tys.contains(&v.fields[0].ty));
        if matches_val {
            let peeled = graph.peel(graph.ids[idx]);
            audit.mark_direct(graph, peeled, BIT_UNLOWERED_REF);
        }
    }
}

fn select_smi_fields_via_subset(
    graph: &DenseTypeGraph<'_>,
    audit: &DenseAudit,
    high_bit_structs: FastSet<TypeId>,
    bad_fields: FastSet<(TypeId, u32)>,
) -> BTreeSet<(TypeId, u32)> {
    if high_bit_structs.is_empty() {
        return BTreeSet::new();
    }
    let subset_types = graph.collect_subset_btree(
        high_bit_structs
            .iter()
            .copied()
            .chain(bad_fields.iter().map(|&(ty, _)| ty)),
    );
    let mut subset_audit = TypeEscapeAudit::default();
    for &ty in subset_types.keys() {
        let bits = audit.flags_of(graph, ty);
        if bits != 0 {
            subset_audit.mark_direct(ty, bits_to_flags(u32::from(bits)));
        }
    }
    let smi = SmiScanState::from_parts_peeled(high_bit_structs, bad_fields, &subset_types);
    smi.select(&subset_types, &subset_audit)
}

fn select_split_i64_fields_dense(
    graph: &DenseTypeGraph<'_>,
    audit: &DenseAudit,
    bad_fields: &FastSet<(TypeId, u32)>,
) -> BTreeSet<(TypeId, u32)> {
    let peeled_bad: FastSet<(TypeId, u32)> = bad_fields
        .iter()
        .map(|&(ty, field)| (graph.peel(ty), field))
        .collect();
    let mut out = BTreeSet::new();
    for idx in 0..graph.len() {
        let id = graph.ids[idx];
        let desc = graph.desc(idx as u32);
        if desc.js.peeled != id
            || audit.intersects_idx(idx as u32, BITS_SMI_DISQUALIFIED)
            || desc.abi() == NominalAbi::C
            || desc.boundary() != PinnedBoundary::None
            || desc.boundary_kind() != BoundaryKind::None
            || desc.candidate().is_special_repr()
            || desc.js.transparent.is_some()
            || desc.js.crosses_transparent_union
            || desc.js.unsized_tail.is_some()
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
            let Some(fdesc) = graph.get(field.ty) else {
                continue;
            };
            if matches!(
                fdesc.kind,
                TypeKind::Integer {
                    width: mires_object::jir::types::IntWidth::W64,
                    ..
                }
            ) && !peeled_bad.contains(&(id, fi as u32))
            {
                candidates.push(fi as u32);
            }
        }
        if !candidates.is_empty()
            && fields.len() + candidates.len() <= crate::plan::smi_fields::SPLIT_I64_MAX_KEYS
        {
            for fi in candidates {
                out.insert((id, fi));
            }
        }
    }
    out
}

fn select_newtype_erasures_dense(
    graph: &DenseTypeGraph<'_>,
    audit: &DenseAudit,
    cast_pairs: &FastSet<(TypeId, TypeId)>,
) -> BTreeMap<TypeId, TransparentField> {
    let mut cands: FastMap<TypeId, TransparentField> = FastMap::default();
    let pinned_mask = BITS_ENUM_PINNED | BIT_NEWTYPE_PINNED;

    for idx in 0..graph.len() {
        let id = graph.ids[idx];
        let desc = graph.desc(idx as u32);
        if audit.intersects_idx(idx as u32, pinned_mask)
            || desc.abi() != NominalAbi::Rust
            || desc.boundary() != PinnedBoundary::None
            || desc.boundary_kind() != BoundaryKind::None
            || desc.candidate().is_special_repr()
            || desc.iterator() != IteratorIdentity::None
            || desc.tag_key().is_some()
            || !desc.layout.is_sized()
            || desc.layout.is_zst()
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
        let Some((field_idx, inner_ty)) = graph.single_non_zst_field(fields) else {
            continue;
        };
        let Some(field_desc) = fields.get(field_idx as usize) else {
            continue;
        };
        if field_desc.offset != 0 {
            continue;
        }
        let Some(inner_desc) = graph.get(inner_ty) else {
            continue;
        };
        if !inner_desc.layout.is_sized()
            || inner_desc.layout.is_zst()
            || desc.layout.size().is_none()
            || desc.layout.size() != inner_desc.layout.size()
            || matches!(
                inner_desc.kind,
                TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never
            )
            || graph.is_uninhabited(inner_ty)
            || inner_desc.js.unsized_tail.is_some()
            || inner_desc.js.crosses_transparent_union
        {
            continue;
        }
        cands.insert(
            id,
            TransparentField {
                field: field_idx,
                ty: inner_ty,
            },
        );
    }

    if cands.is_empty() {
        return BTreeMap::new();
    }

    let cyclic: Vec<TypeId> = cands
        .keys()
        .copied()
        .filter(|&start| {
            let mut cur = start;
            let mut seen = TypeCycleGuard::default();
            while seen.insert(cur) {
                let next = if let Some(tf) = cands.get(&cur) {
                    Some(tf.ty)
                } else {
                    graph.get(cur).and_then(transparent_step)
                };
                match next {
                    Some(n) => cur = n,
                    None => return false,
                }
            }
            true
        })
        .collect();
    for id in cyclic {
        cands.remove(&id);
    }

    if !cast_pairs.is_empty() && !cands.is_empty() {
        let mut expanded_pairs: FastSet<(TypeId, TypeId)> =
            FastSet::with_capacity_and_hasher(cast_pairs.len() * 2, FastBuildHasher);
        let mut pair_worklist: Vec<(TypeId, TypeId)> = Vec::with_capacity(cast_pairs.len());
        for &(a, b) in cast_pairs {
            if expanded_pairs.insert((a, b)) {
                pair_worklist.push((a, b));
            }
        }
        let single_non_zst_field_ty = |ty: TypeId| -> Option<TypeId> {
            let desc = graph.get(ty)?;
            let TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } = &desc.kind
            else {
                return None;
            };
            graph.single_non_zst_field(fields).map(|(_, inner)| inner)
        };
        while let Some((a, b)) = pair_worklist.pop() {
            let a_p = graph.peel(a);
            let b_p = graph.peel(b);
            if (a_p, b_p) != (a, b) && expanded_pairs.insert((a_p, b_p)) {
                pair_worklist.push((a_p, b_p));
            }
            let (Some(da), Some(db)) = (graph.get(a_p), graph.get(b_p)) else {
                continue;
            };
            match (&da.kind, &db.kind) {
                (
                    TypeKind::Reference { pointee: pa, .. }
                    | TypeKind::RawPointer { pointee: pa, .. },
                    TypeKind::Reference { pointee: pb, .. }
                    | TypeKind::RawPointer { pointee: pb, .. },
                ) => {
                    if expanded_pairs.insert((*pa, *pb)) {
                        pair_worklist.push((*pa, *pb));
                    }
                }
                (
                    TypeKind::Adt {
                        kind: AdtKind::Struct { fields: fa, .. },
                        ..
                    },
                    TypeKind::Adt {
                        kind: AdtKind::Struct { fields: fb, .. },
                        ..
                    },
                ) => {
                    if let Some(tail_tf) = db.js.unsized_tail {
                        let tail_idx = tail_tf.field as usize;
                        if let (Some(ta), Some(tb)) = (fa.get(tail_idx), fb.get(tail_idx)) {
                            if expanded_pairs.insert((ta.ty, tb.ty)) {
                                pair_worklist.push((ta.ty, tb.ty));
                            }
                        }
                    } else if let Some(tail_tf) = da.js.unsized_tail {
                        let tail_idx = tail_tf.field as usize;
                        if let (Some(ta), Some(tb)) = (fa.get(tail_idx), fb.get(tail_idx)) {
                            if expanded_pairs.insert((ta.ty, tb.ty)) {
                                pair_worklist.push((ta.ty, tb.ty));
                            }
                        }
                    }
                    if let (Some(ia), Some(ib)) =
                        (single_non_zst_field_ty(a_p), single_non_zst_field_ty(b_p))
                    {
                        if expanded_pairs.insert((ia, ib)) {
                            pair_worklist.push((ia, ib));
                        }
                    }
                }
                _ => {}
            }
        }
        let is_non_transparent_struct = |ty: TypeId| {
            graph.get(ty).is_some_and(|d| {
                d.js.transparent.is_none()
                    && matches!(
                        d.kind,
                        TypeKind::Adt {
                            kind: AdtKind::Struct { .. },
                            ..
                        }
                    )
            })
        };
        let active_pairs: Vec<(TypeId, TypeId)> = expanded_pairs
            .into_iter()
            .filter(|&(a, b)| cands.contains_key(&a) || cands.contains_key(&b))
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for &(a, b) in &active_pairs {
                let a_erased = cands.contains_key(&a);
                let b_erased = cands.contains_key(&b);
                if a_erased && !b_erased && is_non_transparent_struct(b) {
                    cands.remove(&a);
                    changed = true;
                } else if b_erased && !a_erased && is_non_transparent_struct(a) {
                    cands.remove(&b);
                    changed = true;
                }
            }
        }
    }

    let mut out: Vec<(TypeId, TransparentField)> = cands.into_iter().collect();
    out.sort_unstable_by_key(|&(id, _)| id);
    out.into_iter().collect()
}

#[derive(Clone, Copy)]
struct PeeledFactsCopy {
    peeled: TypeId,
    int: Option<mires_object::jir::types::IntFacts>,
    is_indirect: bool,
    needs_clone: bool,
    enum_repr: Option<WireEnumRepr>,
    pointer_form: Option<mires_object::jir::types::PointerForm>,
    byte_element: bool,
    unsized_tail: Option<TransparentField>,
    crosses_transparent_union: bool,
}

impl PeeledFactsCopy {
    fn from_desc(target: &TypeDescriptor) -> Self {
        Self {
            peeled: target.js.peeled,
            int: target.js.int,
            is_indirect: target.js.is_indirect,
            needs_clone: target.js.needs_clone,
            enum_repr: target.js.enum_repr,
            pointer_form: target.js.pointer_form,
            byte_element: target.js.byte_element,
            unsized_tail: target.js.unsized_tail,
            crosses_transparent_union: target.js.crosses_transparent_union,
        }
    }

    fn apply_to(self, desc: &mut TypeDescriptor) {
        let crosses_union = desc.js.crosses_transparent_union || self.crosses_transparent_union;
        desc.js.peeled = self.peeled;
        desc.js.int = self.int;
        desc.js.is_indirect = if crosses_union {
            false
        } else {
            self.is_indirect
        };
        desc.js.needs_clone = self.needs_clone;
        desc.js.enum_repr = self.enum_repr;
        desc.js.pointer_form = self.pointer_form;
        desc.js.byte_element = self.byte_element;
        desc.js.unsized_tail = self.unsized_tail;
        desc.js.crosses_transparent_union = crosses_union;
    }
}

fn apply_newtype_erasures_dense(
    graph: &mut DenseTypeGraph<'_>,
    erasures: &BTreeMap<TypeId, TransparentField>,
) {
    let mut ordered: Vec<(u32, TypeId, TransparentField)> = erasures
        .iter()
        .map(|(&id, &tf)| {
            let mut cur = id;
            let mut depth = 0u32;
            let mut seen = TypeCycleGuard::default();
            while seen.insert(cur) {
                let next = erasures
                    .get(&cur)
                    .map(|t| t.ty)
                    .or_else(|| graph.get(cur).and_then(transparent_step));
                match next {
                    Some(n) if n != cur => {
                        depth += 1;
                        cur = n;
                    }
                    _ => break,
                }
            }
            (depth, id, tf)
        })
        .collect();
    ordered.sort_by_key(|&(d, id, _)| (d, id));

    for (_, id, tf) in ordered {
        let target_peeled = graph.peel(tf.ty);
        let Some(target_facts) = graph.get(target_peeled).map(PeeledFactsCopy::from_desc) else {
            continue;
        };
        if let Some(idx) = graph.idx_of(id) {
            let desc = graph.descs[idx as usize].to_mut();
            desc.js.transparent = Some(tf);
            target_facts.apply_to(desc);
            if let Some(field) = desc.js.fields.get_mut(tf.field as usize) {
                field.key = FieldKey::Transparent;
            }
            if let TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                ..
            } = &mut desc.kind
            {
                if let Some(field) = fields.get_mut(tf.field as usize) {
                    field.key = FieldKey::Transparent;
                }
            }
        }
    }

    let wrapper_idxs: Vec<u32> = (0..graph.len())
        .filter_map(|i| {
            let d = graph.desc(i as u32);
            (d.js.peeled != d.id).then_some(i as u32)
        })
        .collect();
    for idx in wrapper_idxs {
        let id = graph.ids[idx as usize];
        let new_peeled = graph.peel(id);
        if graph.desc(idx).js.peeled != new_peeled {
            if let Some(target_facts) = graph.get(new_peeled).map(PeeledFactsCopy::from_desc) {
                target_facts.apply_to(graph.descs[idx as usize].to_mut());
            }
        }
    }
}

enum DensePassBCandidate {
    Niche {
        depth: u32,
        idx: u32,
        none_variant: u32,
        some_variant: u32,
        some_field: u32,
        payload_ty: TypeId,
        single_inhabited_untagged: bool,
    },
    ErrBox {
        depth: u32,
        idx: u32,
        ok_variant: u32,
        ok_field: u32,
        ok_ty: TypeId,
        err_variant: u32,
        err_field: u32,
    },
}

impl DensePassBCandidate {
    const fn sort_key(&self) -> (u32, u32) {
        match *self {
            Self::Niche { depth, idx, .. } | Self::ErrBox { depth, idx, .. } => (depth, idx),
        }
    }
}

fn transparent_enum_depth_dense(mut ty: TypeId, graph: &DenseTypeGraph<'_>) -> u32 {
    let mut depth = 0u32;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(desc) = graph.get(ty) else {
            break;
        };
        if let Some(next) = transparent_step(desc) {
            depth += 1;
            ty = next;
            continue;
        }
        if let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        {
            if variants.len() == 2 {
                let next = graph
                    .single_non_zst_field(&variants[0].fields)
                    .or_else(|| graph.single_non_zst_field(&variants[1].fields))
                    .map(|(_, inner)| inner);
                if let Some(inner) = next {
                    depth += 1;
                    ty = inner;
                    continue;
                }
            }
        }
        break;
    }
    depth
}

#[inline]
fn effective_repr_dense(
    idx: u32,
    desc: &TypeDescriptor,
    decisions: &[Option<SpecializedEnumRepr>],
) -> Option<EnumRepr> {
    decisions[idx as usize]
        .map(EnumRepr::from)
        .or_else(|| desc.js.enum_repr.map(EnumRepr::from))
}

fn may_inhabit_null_dense(
    mut ty: TypeId,
    graph: &DenseTypeGraph<'_>,
    audit: &DenseAudit,
    decisions: &[Option<SpecializedEnumRepr>],
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(idx) = graph.idx_of(ty) else {
            return true;
        };
        let desc = graph.desc(idx);
        if desc.boundary() != PinnedBoundary::None {
            return true;
        }
        if desc.js.transparent.is_some() && audit.has_idx(idx, BIT_HOST_BOUNDARY) {
            return true;
        }
        if matches!(
            desc.kind,
            TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never
        ) {
            return true;
        }
        match decisions[idx as usize] {
            Some(
                SpecializedEnumRepr::NullNiche { .. } | SpecializedEnumRepr::SentinelNiche { .. },
            ) => return true,
            Some(SpecializedEnumRepr::ErrBox {
                ok_variant,
                ok_field,
                ..
            }) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                else {
                    return true;
                };
                let Some(ok_ty) = variants
                    .get(ok_variant as usize)
                    .and_then(|v| v.fields.get(ok_field as usize))
                    .map(|f| f.ty)
                else {
                    return true;
                };
                ty = ok_ty;
                continue;
            }
            _ => {}
        }
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        return false;
    }
    true
}

fn payload_is_non_object_primitive_dense(
    mut ty: TypeId,
    graph: &DenseTypeGraph<'_>,
    decisions: &[Option<SpecializedEnumRepr>],
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(idx) = graph.idx_of(ty) else {
            return false;
        };
        let desc = graph.desc(idx);
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        if matches!(
            effective_repr_dense(idx, desc, decisions),
            Some(
                EnumRepr::Number { .. }
                    | EnumRepr::Tag { fieldless: true }
                    | EnumRepr::IntTag { fieldless: true }
            )
        ) {
            return true;
        }
        return !desc.js.is_indirect
            && matches!(
                desc.kind,
                TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Never
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
            );
    }
    false
}

fn may_inhabit_sentinel_none_dense(
    mut ty: TypeId,
    graph: &DenseTypeGraph<'_>,
    decisions: &[Option<SpecializedEnumRepr>],
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(idx) = graph.idx_of(ty) else {
            return true;
        };
        let desc = graph.desc(idx);
        if matches!(
            desc.kind,
            TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never
        ) {
            return true;
        }
        match effective_repr_dense(idx, desc, decisions) {
            Some(EnumRepr::SentinelNiche { .. }) => return true,
            Some(EnumRepr::NullNiche { some_variant, .. }) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                else {
                    return true;
                };
                let Some(payload_ty) = variants
                    .get(some_variant as usize)
                    .and_then(|v| v.fields.first())
                    .map(|f| f.ty)
                else {
                    return true;
                };
                ty = payload_ty;
                continue;
            }
            Some(EnumRepr::ErrBox {
                ok_variant,
                ok_field,
                ..
            }) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                else {
                    return true;
                };
                let Some(ok_ty) = variants
                    .get(ok_variant as usize)
                    .and_then(|v| v.fields.get(ok_field as usize))
                    .map(|f| f.ty)
                else {
                    return true;
                };
                ty = ok_ty;
                continue;
            }
            _ => {}
        }
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        return false;
    }
    true
}

fn may_inhabit_err_box_dense(
    mut ty: TypeId,
    graph: &DenseTypeGraph<'_>,
    audit: &DenseAudit,
    decisions: &[Option<SpecializedEnumRepr>],
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(idx) = graph.idx_of(ty) else {
            return true;
        };
        let desc = graph.desc(idx);
        if desc.boundary() != PinnedBoundary::None {
            return true;
        }
        if desc.js.transparent.is_some() && audit.has_idx(idx, BIT_HOST_BOUNDARY) {
            return true;
        }
        if desc.js.crosses_transparent_union
            || matches!(
                desc.kind,
                TypeKind::Opaque
                    | TypeKind::Foreign(_)
                    | TypeKind::Never
                    | TypeKind::Adt {
                        kind: AdtKind::Union { .. },
                        ..
                    }
            )
        {
            return true;
        }
        match effective_repr_dense(idx, desc, decisions) {
            Some(EnumRepr::ErrBox { .. }) => return true,
            Some(EnumRepr::NullNiche { some_variant, .. }) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                else {
                    return true;
                };
                let Some(payload_ty) = variants
                    .get(some_variant as usize)
                    .and_then(|v| v.fields.first())
                    .map(|f| f.ty)
                else {
                    return true;
                };
                ty = payload_ty;
                continue;
            }
            Some(EnumRepr::SentinelNiche {
                some_variant,
                some_field,
                ..
            }) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                else {
                    return true;
                };
                let Some(payload_ty) = variants
                    .get(some_variant as usize)
                    .and_then(|v| v.fields.get(some_field as usize))
                    .map(|f| f.ty)
                else {
                    return true;
                };
                ty = payload_ty;
                continue;
            }
            _ => {}
        }
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        return false;
    }
    true
}

fn ok_payload_is_monomorphic_for_err_box_dense(
    mut ty: TypeId,
    graph: &DenseTypeGraph<'_>,
    decisions: &[Option<SpecializedEnumRepr>],
) -> bool {
    const MAX_DEPTH: usize = 32;
    let mut seen = TypeCycleGuard::default();
    let mut depth = 0usize;
    while depth < MAX_DEPTH && seen.insert(ty) {
        depth += 1;
        let Some(idx) = graph.idx_of(ty) else {
            return false;
        };
        let desc = graph.desc(idx);
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        if desc.js.peeled != ty {
            ty = desc.js.peeled;
            continue;
        }
        match &desc.kind {
            TypeKind::Opaque
            | TypeKind::Foreign(_)
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            } => return false,
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Tuple(_)
            | TypeKind::Closure { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            } => return true,
            TypeKind::Pattern(base) => {
                ty = *base;
                continue;
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if desc.layout.is_zst() {
                    return true;
                }
                match effective_repr_dense(idx, desc, decisions) {
                    Some(
                        EnumRepr::Number { .. }
                        | EnumRepr::Tag { fieldless: true }
                        | EnumRepr::IntTag { fieldless: true },
                    ) => return true,
                    Some(EnumRepr::NullNiche { some_variant, .. }) => {
                        let Some(payload_ty) = variants
                            .get(some_variant as usize)
                            .and_then(|v| v.fields.first())
                            .map(|f| f.ty)
                        else {
                            return false;
                        };
                        ty = payload_ty;
                        continue;
                    }
                    Some(EnumRepr::SentinelNiche {
                        some_variant,
                        some_field,
                        ..
                    }) => {
                        let Some(payload_ty) = variants
                            .get(some_variant as usize)
                            .and_then(|v| v.fields.get(some_field as usize))
                            .map(|f| f.ty)
                        else {
                            return false;
                        };
                        ty = payload_ty;
                        continue;
                    }
                    Some(EnumRepr::ErrBox {
                        ok_variant,
                        ok_field,
                        ..
                    }) => {
                        let Some(ok_ty) = variants
                            .get(ok_variant as usize)
                            .and_then(|v| v.fields.get(ok_field as usize))
                            .map(|f| f.ty)
                        else {
                            return false;
                        };
                        ty = ok_ty;
                        continue;
                    }
                    Some(EnumRepr::State) => return false,
                    Some(
                        EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false },
                    )
                    | None => {
                        let inhabited_count = variants
                            .iter()
                            .filter(|v| !v.fields.iter().any(|f| graph.is_uninhabited(f.ty)))
                            .count();
                        return inhabited_count <= 1;
                    }
                }
            }
        }
    }
    false
}

fn effective_direct_immutable_dense(
    ty: TypeId,
    graph: &DenseTypeGraph<'_>,
    audit: &DenseAudit,
    decisions: &[Option<SpecializedEnumRepr>],
) -> bool {
    let mut cur = ty;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(cur) {
        if audit.has(graph, cur, BIT_UNSAFE_CELL) {
            return false;
        }
        let Some(idx) = graph.idx_of(cur) else {
            return false;
        };
        let d = graph.desc(idx);
        if d.layout.is_zst() {
            return true;
        }
        if let Some(next) = transparent_step(d) {
            cur = next;
            continue;
        }
        match effective_repr_dense(idx, d, decisions) {
            Some(EnumRepr::IntTag { fieldless: true }) => return true,
            Some(EnumRepr::NullNiche { some_variant, .. }) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &d.kind
                else {
                    return false;
                };
                let Some(f) = variants
                    .get(some_variant as usize)
                    .and_then(|v| v.fields.first())
                else {
                    return false;
                };
                cur = f.ty;
                continue;
            }
            Some(EnumRepr::SentinelNiche {
                some_variant,
                some_field,
                ..
            }) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &d.kind
                else {
                    return false;
                };
                let Some(f) = variants
                    .get(some_variant as usize)
                    .and_then(|v| v.fields.get(some_field as usize))
                else {
                    return false;
                };
                cur = f.ty;
                continue;
            }
            _ => {
                return !d.js.is_indirect
                    && !d.js.needs_clone
                    && matches!(
                        d.kind,
                        TypeKind::Bool
                            | TypeKind::Char
                            | TypeKind::Integer { .. }
                            | TypeKind::Float(_)
                            | TypeKind::Never
                            | TypeKind::Str
                            | TypeKind::FnDef { .. }
                            | TypeKind::FnPtr { .. }
                            | TypeKind::Reference { mutable: false, .. }
                    );
            }
        }
    }
    false
}

#[expect(
    clippy::too_many_lines,
    reason = "dense bottom-up Pass A/B enum selection mirrors select_enum_reprs_with_synthesized"
)]
fn select_enum_reprs_dense(
    sentinel_candidate: Option<JsName>,
    err_box_candidate: Option<JsName>,
    enum_key_shapes: &FastMap<TypeId, u8>,
    graph: &DenseTypeGraph<'_>,
    audit: &DenseAudit,
) -> EnumReprPlan {
    let n = graph.len();
    let mut decisions: Vec<Option<SpecializedEnumRepr>> = vec![None; n];
    let mut candidates: Vec<u32> = Vec::new();
    let mut pass_b_candidates: Vec<DensePassBCandidate> = Vec::new();

    for idx_usize in 0..n {
        let idx = idx_usize as u32;
        let desc = graph.desc(idx);
        if audit.intersects_idx(idx, BITS_ENUM_PINNED)
            || desc.abi() == NominalAbi::C
            || desc.boundary() != PinnedBoundary::None
            || desc.js.transparent.is_some()
        {
            continue;
        }
        let Some(WireEnumRepr::Tag { fieldless }) = desc.js.enum_repr else {
            continue;
        };
        let TypeKind::Adt {
            kind:
                AdtKind::Enum {
                    variants,
                    tag_layout,
                    ..
                },
            ..
        } = &desc.kind
        else {
            continue;
        };
        if variants.len() < 2 {
            continue;
        }
        let untagged = tag_layout.is_untagged();
        let mut inhabited_count = 0usize;
        let mut first_inhabited = 0usize;
        for (v_idx, v) in variants.iter().enumerate() {
            if !v.fields.iter().any(|f| graph.is_uninhabited(f.ty)) {
                if inhabited_count == 0 {
                    first_inhabited = v_idx;
                }
                inhabited_count += 1;
            }
        }
        if inhabited_count == 1 {
            if !fieldless && variants.len() == 2 {
                let some_idx = first_inhabited;
                let none_idx = 1 - some_idx;
                if let Some((some_field, payload_ty)) =
                    graph.single_non_zst_field(&variants[some_idx].fields)
                {
                    if !graph.is_zst(payload_ty) && !graph.is_uninhabited(payload_ty) {
                        pass_b_candidates.push(DensePassBCandidate::Niche {
                            depth: transparent_enum_depth_dense(payload_ty, graph),
                            idx,
                            none_variant: none_idx as u32,
                            some_variant: some_idx as u32,
                            some_field,
                            payload_ty,
                            single_inhabited_untagged: untagged,
                        });
                    }
                }
            }
            continue;
        }
        if untagged || inhabited_count < 2 {
            continue;
        }
        candidates.push(idx);
    }

    let mut remaining_tag_enums: Vec<(u32, bool)> = Vec::new();
    for idx in candidates {
        let desc = graph.desc(idx);
        let Some(WireEnumRepr::Tag { fieldless }) = desc.js.enum_repr else {
            continue;
        };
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
            continue;
        };
        if !fieldless
            && variants
                .iter()
                .all(|v| v.fields.iter().all(|f| graph.is_zst(f.ty)))
        {
            decisions[idx as usize] = Some(SpecializedEnumRepr::IntTag { fieldless: true });
            continue;
        }
        if !fieldless && variants.len() == 2 {
            let v0_zst = variants[0].fields.iter().all(|f| graph.is_zst(f.ty));
            let v1_zst = variants[1].fields.iter().all(|f| graph.is_zst(f.ty));
            let niche = if v0_zst {
                graph
                    .single_non_zst_field(&variants[1].fields)
                    .map(|(some_field, payload_ty)| DensePassBCandidate::Niche {
                        depth: transparent_enum_depth_dense(payload_ty, graph),
                        idx,
                        none_variant: 0,
                        some_variant: 1,
                        some_field,
                        payload_ty,
                        single_inhabited_untagged: false,
                    })
            } else if v1_zst {
                graph
                    .single_non_zst_field(&variants[0].fields)
                    .map(|(some_field, payload_ty)| DensePassBCandidate::Niche {
                        depth: transparent_enum_depth_dense(payload_ty, graph),
                        idx,
                        none_variant: 1,
                        some_variant: 0,
                        some_field,
                        payload_ty,
                        single_inhabited_untagged: false,
                    })
            } else {
                None
            };
            if let Some(cand @ DensePassBCandidate::Niche { payload_ty, .. }) = niche {
                if !graph.is_zst(payload_ty) && !graph.is_uninhabited(payload_ty) {
                    pass_b_candidates.push(cand);
                    continue;
                }
            }
            if !v0_zst && !v1_zst && desc.tag_key().is_none() {
                if let Some(ok_idx) = result_ok_variant.filter(|&v| v < 2) {
                    let ok_i = ok_idx as usize;
                    let err_i = 1 - ok_i;
                    let err_key_bit = if err_i == 0 {
                        ENUM_SHAPE_V0_SINGLE_IS_0
                    } else {
                        ENUM_SHAPE_V1_SINGLE_IS_0
                    };
                    let shape = enum_key_shapes
                        .get(&graph.ids[idx as usize])
                        .copied()
                        .unwrap_or(0);
                    if (shape & err_key_bit) != 0 {
                        if let (Some((ok_field, ok_ty)), Some((err_field, err_ty))) = (
                            graph.single_non_zst_field(&variants[ok_i].fields),
                            graph.single_non_zst_field(&variants[err_i].fields),
                        ) {
                            if !graph.is_zst(ok_ty)
                                && !graph.is_uninhabited(ok_ty)
                                && !graph.is_zst(err_ty)
                                && !graph.is_uninhabited(err_ty)
                            {
                                pass_b_candidates.push(DensePassBCandidate::ErrBox {
                                    depth: transparent_enum_depth_dense(ok_ty, graph),
                                    idx,
                                    ok_variant: ok_idx,
                                    ok_field,
                                    ok_ty,
                                    err_variant: err_i as u32,
                                    err_field,
                                });
                                continue;
                            }
                        }
                    }
                }
            }
        }
        remaining_tag_enums.push((idx, fieldless));
    }

    // `idx` is monotonic with `TypeId`, so `(depth, idx)` matches `(depth, id)` identically.
    pass_b_candidates.sort_by_key(DensePassBCandidate::sort_key);
    let mut sentinel_count = 0usize;
    let mut err_box_count = 0usize;
    for cand in pass_b_candidates {
        match cand {
            DensePassBCandidate::Niche {
                idx,
                none_variant,
                some_variant,
                some_field,
                payload_ty,
                single_inhabited_untagged,
                ..
            } => {
                let is_vtable_concrete = audit.has_idx(idx, BIT_VTABLE_CONCRETE);
                if some_field == 0
                    && !may_inhabit_null_dense(payload_ty, graph, audit, &decisions)
                    && (!is_vtable_concrete
                        || payload_is_non_object_primitive_dense(payload_ty, graph, &decisions))
                {
                    decisions[idx as usize] = Some(SpecializedEnumRepr::NullNiche {
                        none_variant,
                        some_variant,
                    });
                } else if !is_vtable_concrete
                    && sentinel_candidate.is_some()
                    && !may_inhabit_sentinel_none_dense(payload_ty, graph, &decisions)
                {
                    decisions[idx as usize] = Some(SpecializedEnumRepr::SentinelNiche {
                        none_variant,
                        some_variant,
                        some_field,
                    });
                    sentinel_count += 1;
                } else if !single_inhabited_untagged {
                    remaining_tag_enums.push((idx, false));
                }
            }
            DensePassBCandidate::ErrBox {
                idx,
                ok_variant,
                ok_field,
                ok_ty,
                err_variant,
                err_field,
                ..
            } => {
                let is_vtable_concrete = audit.has_idx(idx, BIT_VTABLE_CONCRETE);
                if !is_vtable_concrete
                    && err_box_candidate.is_some()
                    && !may_inhabit_err_box_dense(ok_ty, graph, audit, &decisions)
                    && ok_payload_is_monomorphic_for_err_box_dense(ok_ty, graph, &decisions)
                {
                    decisions[idx as usize] = Some(SpecializedEnumRepr::ErrBox {
                        ok_variant,
                        ok_field,
                        err_variant,
                        err_field,
                    });
                    err_box_count += 1;
                } else {
                    remaining_tag_enums.push((idx, false));
                }
            }
        }
    }

    for (idx, fieldless) in remaining_tag_enums {
        decisions[idx as usize] = Some(SpecializedEnumRepr::IntTag { fieldless });
    }

    let mut plan = EnumReprPlan::default();
    if sentinel_count > 0 {
        plan.sentinel_none = sentinel_candidate;
    }
    if err_box_count > 0 {
        plan.err_box_ctor = err_box_candidate;
    }
    for (idx_usize, &repr_opt) in decisions.iter().enumerate() {
        let Some(repr) = repr_opt else {
            continue;
        };
        let id = graph.ids[idx_usize];
        plan.decisions.insert(id, repr);
        if matches!(
            repr,
            SpecializedEnumRepr::IntTag { fieldless: false } | SpecializedEnumRepr::ErrBox { .. }
        ) && !audit.has_idx(idx_usize as u32, BIT_MUTATED)
        {
            let desc = graph.desc(idx_usize as u32);
            if !desc.layout.needs_drop() && desc.tag_key().is_none() {
                if let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                {
                    if variants.len() >= 2
                        && variants.iter().all(|v| {
                            v.fields.iter().all(|f| {
                                graph.is_zst(f.ty)
                                    || effective_direct_immutable_dense(
                                        f.ty, graph, audit, &decisions,
                                    )
                            })
                        })
                    {
                        plan.immutable_int_tag_enums.insert(id);
                    }
                }
            }
        }
    }
    plan
}

/// Merges per-partition [`PartitionReprFacts`] deterministically and solves the whole-program
/// [`EnumReprPlan`] (including `newtype_erasures`, `immutable_int_tag_enums`, `sentinel_none`,
/// and `smi_u32_fields`) and [`PodFlatPlan`].
pub fn solve_repr_plans_from_partition_facts(
    facts: &[&PartitionReprFacts],
    extra_excluded: &BTreeSet<TypeId>,
    opts: &Opts,
) -> (EnumReprPlan, PodFlatPlan) {
    debug_assert_flag_bits_match();
    if !opts.is_optimized() {
        return (EnumReprPlan::default(), PodFlatPlan::default());
    }

    let skip_pod_flat = !POD_FLAT_LOWERING_READY
        || !PassConfig::from_opts(opts).pod_flat()
        || facts.iter().any(|p| p.conservative_pod_flat);

    let (
        mut graph,
        merged_direct_flags,
        merged_peeled_direct_flags,
        merged_closure_seeds,
        fn_sig_edges,
        cast_pairs,
        smi_high_bit_structs,
        smi_bad_fields,
        deferred_smi_casts,
        deferred_const_aggregates,
        map_entry_options,
        map_stored_dest_tys,
        conservative_pod_flat,
        pod_disqualified,
        pod_boundary_seeds,
        pod_reinterp_ops,
        any_discovered_chunk,
        taken_sentinel_names,
        enum_key_shapes,
        any_deferred_sig,
        any_static_paths,
    ) = crate::profile::time("repr_solve.merge", || {
        let merged = merge_all_partition_facts(facts, skip_pod_flat);
        let graph = DenseTypeGraph::from_merged(merged.descriptors);
        let fn_sig_edges = DenseFnSigEdges::from_merged(&graph, merged.fn_sig_edges);
        let taken_sentinel_names: BTreeSet<String> = merged
            .taken_sentinel_names
            .into_iter()
            .map(str::to_owned)
            .collect();
        (
            graph,
            merged.direct_flags,
            merged.peeled_direct_flags,
            merged.closure_seeds,
            fn_sig_edges,
            merged.cast_pairs,
            merged.smi_high_bit_structs,
            merged.smi_bad_fields,
            merged.deferred_smi_casts,
            merged.deferred_const_aggregates,
            merged.map_entry_options,
            merged.map_stored_dest_tys,
            merged.conservative_pod_flat,
            merged.pod_disqualified,
            merged.pod_boundary_seeds,
            merged.pod_reinterp_ops,
            merged.any_discovered_chunk,
            taken_sentinel_names,
            merged.enum_key_shapes,
            merged.any_deferred_sig,
            merged.any_static_paths,
        )
    });

    let (audit, static_defs, static_field_names) = crate::profile::time("repr_solve.audit", || {
        let mut audit = DenseAudit::new(graph.len());
        let mut closure_seeds: FastMap<TypeId, u16> =
            FastMap::with_capacity_and_hasher(merged_closure_seeds.len(), FastBuildHasher);
        for (ty, bits) in merged_closure_seeds {
            let b = wire_bits_to_u16(bits);
            if b != 0 {
                *closure_seeds.entry(ty).or_insert(0) |= b;
            }
        }
        for (ty, bits) in merged_direct_flags {
            audit.mark_direct(&graph, ty, wire_bits_to_u16(bits));
        }

        // Resolve deferred `mires.map.{try_get,try_get_mut,values}` stored-enum exclusions.
        for (is_values, dest_ty) in map_stored_dest_tys {
            let stored_ty = if is_values {
                slice_of_ref_pointee_dense(&graph, dest_ty)
            } else {
                option_ref_inner_pointee_dense(&graph, dest_ty)
            };
            if let Some(stored_ty) = stored_ty {
                let peeled = graph.peel(stored_ty);
                if graph.get(peeled).is_some_and(|d| d.js.enum_repr.is_some()) {
                    audit.mark_direct(&graph, peeled, BIT_UNLOWERED_REF);
                }
            }
        }

        // Resolve deferred Smi casts that missed a descriptor locally (via minimal subset map).
        if !deferred_smi_casts.is_empty() {
            let smi_cast_types = graph.collect_subset_btree(
                deferred_smi_casts
                    .iter()
                    .flat_map(|&(_, from_ty, to_ty)| [from_ty, to_ty]),
            );
            for (is_transmute, from_ty, to_ty) in deferred_smi_casts {
                if is_bad_smi_cast_global(is_transmute, from_ty, to_ty, &smi_cast_types) {
                    *closure_seeds.entry(from_ty).or_insert(0) |= BIT_TRANSMUTED;
                    *closure_seeds.entry(to_ty).or_insert(0) |= BIT_TRANSMUTED;
                }
            }
        }

        // Resolve deferred `ConstTree::Aggregate` newtype-shape checks.
        let mut peeled_direct_flags: FastMap<TypeId, u16> =
            FastMap::with_capacity_and_hasher(merged_peeled_direct_flags.len(), FastBuildHasher);
        for (ty, bits) in merged_peeled_direct_flags {
            let b = wire_bits_to_u16(bits);
            if b != 0 {
                *peeled_direct_flags.entry(ty).or_insert(0) |= b;
            }
        }
        for (ty, field_count) in deferred_const_aggregates {
            let peeled = graph.peel(ty);
            let valid_erased_newtype = graph.get(peeled).is_some_and(|desc| {
                matches!(
                    &desc.kind,
                    TypeKind::Adt {
                        kind: AdtKind::Struct { fields: sfields, .. },
                        ..
                    } if sfields.len() == field_count as usize
                        && graph.single_non_zst_field(sfields).is_some()
                )
            });
            if !valid_erased_newtype {
                *peeled_direct_flags.entry(ty).or_insert(0) |= BIT_NEWTYPE_PINNED;
            }
        }

        // Resolve deferred cross-partition signature queries and opaque host markers.
        if any_deferred_sig {
            resolve_deferred_sig_and_opaque_markers_dense(facts, &mut closure_seeds);
        }

        // Build static-path lookup maps once if any partition observed a `StaticField`/`StaticSlice`.
        let (static_defs, static_field_names) = if any_static_paths {
            let mut defs: FastMap<&str, TypeId> = FastMap::default();
            let mut fnames: FastMap<TypeId, FastMap<u32, &str>> = FastMap::default();
            for &part in facts {
                for (name, ty) in &part.static_defs {
                    defs.entry(name.as_str()).or_insert(*ty);
                }
                for (ty, fields) in &part.static_field_names {
                    let entry = fnames.entry(*ty).or_default();
                    for (idx, fname) in fields {
                        entry.entry(*idx).or_insert(fname.as_str());
                    }
                }
            }
            for &part in facts {
                for path_fact in &part.static_path_refs {
                    apply_static_path_for_enum_dense(
                        path_fact,
                        &defs,
                        &fnames,
                        &graph,
                        &mut audit,
                        &mut closure_seeds,
                    );
                }
            }
            (defs, fnames)
        } else {
            (FastMap::default(), FastMap::default())
        };

        for &ty in extra_excluded {
            *closure_seeds.entry(ty).or_insert(0) |= BIT_UNLOWERED_REF;
        }
        apply_global_descriptor_pins_dense(&graph, &mut audit);
        for (ty, bits) in peeled_direct_flags {
            audit.mark_direct(&graph, ty, bits);
            let peeled = graph.peel(ty);
            audit.mark_direct(&graph, peeled, bits);
        }
        propagate_closure_seeds_dense(&graph, &fn_sig_edges, &closure_seeds, &mut audit);
        exclude_boundary_host_hashmap_entry_options_dense(&graph, &map_entry_options, &mut audit);
        (audit, static_defs, static_field_names)
    });

    // Phase ordering matches monolithic `specialize_table` verbatim.
    let enum_plan = crate::profile::time("repr_solve.select", || {
        // 1. Smi & split-i64 field selection (pre-newtype-erasure).
        let mut split_i64_fields = if crate::opt::pass_config::PassConfig::from_opts(opts)
            .group_enabled(crate::opt::pass_config::PassGroup::I64Pair)
        {
            select_split_i64_fields_dense(&graph, &audit, &smi_bad_fields)
        } else {
            BTreeSet::new()
        };
        let mut smi_u32_fields =
            select_smi_fields_via_subset(&graph, &audit, smi_high_bit_structs, smi_bad_fields);

        // 2. Newtype erasure selection and global descriptor update.
        let newtype_erasures = select_newtype_erasures_dense(&graph, &audit, &cast_pairs);
        if !newtype_erasures.is_empty() {
            apply_newtype_erasures_dense(&mut graph, &newtype_erasures);
            smi_u32_fields.retain(|(ty, _)| !newtype_erasures.contains_key(ty));
            split_i64_fields.retain(|(ty, _)| !newtype_erasures.contains_key(ty));
        }

        // 3. Bottom-up enum representation selection with deterministic sentinel/ctor allocation.
        let is_chunked = !opts.chunks().is_empty()
            || (!matches!(opts.module.discover_chunks, DiscoverChunks::Off)
                && any_discovered_chunk);
        let sentinel_candidate = (!is_chunked)
            .then(|| find_suffixed("$sn", &taken_sentinel_names))
            .flatten();
        let err_box_candidate = (!is_chunked)
            .then(|| find_suffixed("$er", &taken_sentinel_names))
            .flatten();
        let mut enum_plan = select_enum_reprs_dense(
            sentinel_candidate,
            err_box_candidate,
            &enum_key_shapes,
            &graph,
            &audit,
        );
        enum_plan.newtype_erasures = newtype_erasures;
        enum_plan.smi_u32_fields = smi_u32_fields;
        enum_plan.split_i64_fields = split_i64_fields;
        enum_plan
    });

    // 4. `PodFlatPlan` selection (post-newtype-erasure, matching monolithic Phase B1 timing).
    let pod_plan = if skip_pod_flat || conservative_pod_flat || graph.is_empty() {
        PodFlatPlan::default()
    } else {
        crate::profile::time("repr_solve.pod_flat", || {
            solve_pod_flat_from_merged_dense(
                facts,
                &graph,
                &audit,
                &fn_sig_edges,
                any_static_paths.then_some(StaticLookup {
                    defs: &static_defs,
                    field_names: &static_field_names,
                }),
                pod_disqualified,
                pod_boundary_seeds,
                extra_excluded,
                pod_reinterp_ops,
            )
        })
    };

    (enum_plan, pod_plan)
}

struct StaticLookup<'a> {
    defs: &'a FastMap<&'a str, TypeId>,
    field_names: &'a FastMap<TypeId, FastMap<u32, &'a str>>,
}

/// Conservative structural superset pre-filter mirroring `pod_flat::classify_all_structural` over
/// `DenseTypeGraph` so non-POD programs (and 99%+ of non-POD descriptors) never allocate a full
/// `BTreeMap<TypeId, TypeDescriptor>`.
fn classify_pod_flat_superset_dense(graph: &DenseTypeGraph<'_>, audit: &DenseAudit) -> Vec<bool> {
    const MAX_POD_FLAT_BYTES: u64 = 65_536;
    let n = graph.len();
    // 0 = unknown, 1 = visiting, 2 = not candidate, 3 = superset candidate
    let mut state: Vec<u8> = vec![0; n];

    fn raw_fields_of(desc: &TypeDescriptor, is_unsafe_cell: bool) -> Option<&[FieldDescriptor]> {
        if desc.js.peeled != desc.id
            || desc.js.transparent.is_some()
            || desc.js.crosses_transparent_union
            || desc.js.unsized_tail.is_some()
            || !desc.js.is_indirect
            || !desc.layout.is_sized()
            || desc.layout.is_zst()
            || desc.layout.needs_drop()
            || desc.layout.has_own_drop()
            || desc.candidate() != RepresentationCandidate::None
            || desc.boundary() != PinnedBoundary::None
            || desc.boundary_kind() != BoundaryKind::None
            || desc.iterator() != IteratorIdentity::None
            || is_unsafe_cell
        {
            return None;
        }
        let total_size = desc.layout.size()?;
        if total_size == 0 || total_size > MAX_POD_FLAT_BYTES {
            return None;
        }
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => Some(fields.as_slice()),
            TypeKind::Tuple(elems) => {
                if elems.is_empty() || desc.js.fields.len() != elems.len() {
                    return None;
                }
                Some(desc.js.fields.as_slice())
            }
            _ => None,
        }
    }

    let peel_non_cell = |mut ty: TypeId| -> Option<u32> {
        let mut guard = TypeCycleGuard::default();
        while guard.insert(ty) {
            let idx = graph.idx_of(ty)?;
            if audit.has_idx(idx, BIT_UNSAFE_CELL) {
                return None;
            }
            let desc = graph.desc(idx);
            if desc.js.crosses_transparent_union
                || desc.layout.needs_drop()
                || desc.layout.has_own_drop()
                || desc.candidate() != RepresentationCandidate::None
                || desc.boundary() != PinnedBoundary::None
                || desc.boundary_kind() != BoundaryKind::None
                || desc.iterator() != IteratorIdentity::None
            {
                return None;
            }
            if let Some(next) = transparent_step(desc) {
                ty = next;
                continue;
            }
            if desc.js.transparent.is_some() || matches!(desc.kind, TypeKind::Pattern(_)) {
                return None;
            }
            return Some(idx);
        }
        None
    };

    enum Frame {
        Enter(u32),
        Finish(u32),
    }
    let mut stack: Vec<Frame> = Vec::new();
    for root in 0..n {
        if state[root] != 0 {
            continue;
        }
        stack.push(Frame::Enter(root as u32));
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(idx) => {
                    if state[idx as usize] != 0 {
                        continue;
                    }
                    let desc = graph.desc(idx);
                    let Some(raw_fields) = raw_fields_of(desc, audit.has_idx(idx, BIT_UNSAFE_CELL))
                    else {
                        state[idx as usize] = 2;
                        continue;
                    };
                    state[idx as usize] = 1;
                    stack.push(Frame::Finish(idx));
                    for field in raw_fields {
                        let Some(f_idx) = graph.idx_of(field.ty) else {
                            continue;
                        };
                        if graph.desc(f_idx).layout.is_zst() {
                            continue;
                        }
                        if let Some(leaf_idx) = peel_non_cell(field.ty) {
                            let leaf_desc = graph.desc(leaf_idx);
                            if matches!(
                                leaf_desc.kind,
                                TypeKind::Adt {
                                    kind: AdtKind::Struct { .. },
                                    ..
                                } | TypeKind::Tuple(_)
                            ) && state[leaf_idx as usize] == 0
                            {
                                stack.push(Frame::Enter(leaf_idx));
                            }
                        }
                    }
                }
                Frame::Finish(idx) => {
                    let desc = graph.desc(idx);
                    let ok = raw_fields_of(desc, audit.has_idx(idx, BIT_UNSAFE_CELL)).is_some_and(
                        |fields| {
                            let mut any_non_zst = false;
                            for field in fields {
                                let Some(f_idx) = graph.idx_of(field.ty) else {
                                    return false;
                                };
                                if audit.has_idx(f_idx, BIT_UNSAFE_CELL) {
                                    return false;
                                }
                                let f_desc = graph.desc(f_idx);
                                if !f_desc.layout.is_sized()
                                    || f_desc.layout.needs_drop()
                                    || f_desc.layout.has_own_drop()
                                {
                                    return false;
                                }
                                if f_desc.layout.is_zst() {
                                    continue;
                                }
                                any_non_zst = true;
                                let Some(leaf_idx) = peel_non_cell(field.ty) else {
                                    return false;
                                };
                                let leaf_desc = graph.desc(leaf_idx);
                                match &leaf_desc.kind {
                                    TypeKind::Integer {
                                        width: IntWidth::W8,
                                        ..
                                    } => {}
                                    TypeKind::Array { element, length } if *length > 0 => {
                                        let Some(el_idx) = peel_non_cell(*element) else {
                                            return false;
                                        };
                                        if !matches!(
                                            graph.desc(el_idx).kind,
                                            TypeKind::Integer {
                                                width: IntWidth::W8,
                                                ..
                                            }
                                        ) {
                                            return false;
                                        }
                                    }
                                    TypeKind::Adt {
                                        kind: AdtKind::Struct { .. },
                                        ..
                                    }
                                    | TypeKind::Tuple(_) => {
                                        if state[leaf_idx as usize] != 3 {
                                            return false;
                                        }
                                    }
                                    _ => return false,
                                }
                            }
                            any_non_zst
                        },
                    );
                    state[idx as usize] = if ok { 3 } else { 2 };
                }
            }
        }
    }

    state.into_iter().map(|s| s == 3).collect()
}

#[expect(
    clippy::too_many_arguments,
    reason = "post-newtype PodFlat solver threads merged dense graph, audit, and static path lookups"
)]
fn solve_pod_flat_from_merged_dense(
    facts: &[&PartitionReprFacts],
    graph: &DenseTypeGraph<'_>,
    enum_audit: &DenseAudit,
    fn_sig_edges: &DenseFnSigEdges,
    static_lookup: Option<StaticLookup<'_>>,
    pod_disqualified_raw: FastSet<TypeId>,
    pod_boundary_seeds_raw: FastSet<TypeId>,
    extra_excluded: &BTreeSet<TypeId>,
    pod_reinterp_ops_raw: FastSet<(u8, TypeId, TypeId)>,
) -> PodFlatPlan {
    let n = graph.len();
    let is_superset_cand = classify_pod_flat_superset_dense(graph, enum_audit);
    let any_superset = is_superset_cand.iter().any(|&b| b);
    if !any_superset {
        return PodFlatPlan::default();
    }

    let mut pod_disq: Vec<bool> = vec![false; n];
    for ty in pod_disqualified_raw {
        if let Some(idx) = graph.idx_of(ty) {
            pod_disq[idx as usize] = true;
        }
    }
    let mut boundary_seeds: Vec<TypeId> =
        Vec::with_capacity(pod_boundary_seeds_raw.len() + extra_excluded.len());
    boundary_seeds.extend(pod_boundary_seeds_raw);
    boundary_seeds.extend(extra_excluded.iter().copied());

    if let Some(lookup) = static_lookup {
        for &part in facts {
            for path_fact in &part.static_path_refs {
                apply_static_path_for_pod_dense(
                    path_fact,
                    lookup.defs,
                    lookup.field_names,
                    graph,
                    &mut pod_disq,
                    &mut boundary_seeds,
                );
            }
        }
    }

    // Single-pass dense `BOUNDARY_WALK` closure over `graph` + `fn_sig_edges`.
    let mut pod_boundary_reached: Vec<bool> = vec![false; n];
    let mut extra_boundary_reached: FastSet<TypeId> = FastSet::default();
    let mut stack: Vec<u32> = Vec::with_capacity(boundary_seeds.len());
    let mut extra_stack: Vec<TypeId> = Vec::new();
    for ty in boundary_seeds {
        if let Some(idx) = graph.idx_of(ty) {
            if !pod_boundary_reached[idx as usize] {
                pod_boundary_reached[idx as usize] = true;
                stack.push(idx);
            }
        } else if extra_boundary_reached.insert(ty) {
            extra_stack.push(ty);
        }
    }
    let has_sig_edges = !fn_sig_edges.dense.is_empty() || !fn_sig_edges.extra.is_empty();
    loop {
        while let Some(idx) = stack.pop() {
            let desc = graph.desc(idx);
            for_each_child_type(desc, None, ChildTypeMode::Full, |child| {
                if let Some(c_idx) = graph.idx_of(child) {
                    if !pod_boundary_reached[c_idx as usize] {
                        pod_boundary_reached[c_idx as usize] = true;
                        stack.push(c_idx);
                    }
                } else if extra_boundary_reached.insert(child) {
                    extra_stack.push(child);
                }
            });
            if has_sig_edges {
                if let Some(sig_children) = fn_sig_edges.dense.get(&idx) {
                    for &child in sig_children {
                        if let Some(c_idx) = graph.idx_of(child) {
                            if !pod_boundary_reached[c_idx as usize] {
                                pod_boundary_reached[c_idx as usize] = true;
                                stack.push(c_idx);
                            }
                        } else if extra_boundary_reached.insert(child) {
                            extra_stack.push(child);
                        }
                    }
                }
            }
        }
        let Some(ty) = extra_stack.pop() else {
            break;
        };
        if let Some(sig_children) = fn_sig_edges.extra.get(&ty) {
            for &child in sig_children {
                if let Some(c_idx) = graph.idx_of(child) {
                    if !pod_boundary_reached[c_idx as usize] {
                        pod_boundary_reached[c_idx as usize] = true;
                        stack.push(c_idx);
                    }
                } else if extra_boundary_reached.insert(child) {
                    extra_stack.push(child);
                }
            }
        }
    }

    let any_surviving =
        (0..n).any(|i| is_superset_cand[i] && !pod_disq[i] && !pod_boundary_reached[i]);
    if !any_surviving {
        return PodFlatPlan::default();
    }

    // Filter `pod_reinterp_ops` to pairs whose `from` or `to` transitively mentions any superset
    // candidate (cycle-safe via forward subgraph discovery + reverse BFS), so `pod_global` clones
    // only candidate-relevant descriptors.
    let mut relevant_reinterp: Vec<(PodReinterpKind, TypeId, TypeId)> = Vec::new();
    if !pod_reinterp_ops_raw.is_empty() {
        let mut visited: Vec<bool> = vec![false; n];
        let mut fstack: Vec<u32> = Vec::new();
        for &(_, a, b) in &pod_reinterp_ops_raw {
            for ty in [a, b] {
                if let Some(idx) = graph.idx_of(ty) {
                    if !visited[idx as usize] {
                        visited[idx as usize] = true;
                        fstack.push(idx);
                    }
                }
            }
        }
        let mut rev_edges: FastMap<u32, Vec<u32>> = FastMap::default();
        let mut rqueue: Vec<u32> = Vec::new();
        let mut reaches_cand: Vec<bool> = vec![false; n];
        while let Some(idx) = fstack.pop() {
            if is_superset_cand[idx as usize] && !reaches_cand[idx as usize] {
                reaches_cand[idx as usize] = true;
                rqueue.push(idx);
            }
            for_each_child_type(graph.desc(idx), None, ChildTypeMode::Full, |child| {
                if let Some(c_idx) = graph.idx_of(child) {
                    rev_edges.entry(c_idx).or_default().push(idx);
                    if !visited[c_idx as usize] {
                        visited[c_idx as usize] = true;
                        fstack.push(c_idx);
                    }
                }
            });
        }
        while let Some(idx) = rqueue.pop() {
            if let Some(parents) = rev_edges.get(&idx) {
                for &p in parents {
                    if !reaches_cand[p as usize] {
                        reaches_cand[p as usize] = true;
                        rqueue.push(p);
                    }
                }
            }
        }
        let touches_cand = |ty: TypeId| {
            graph
                .idx_of(ty)
                .is_some_and(|idx| reaches_cand[idx as usize])
        };
        for (k, a, b) in pod_reinterp_ops_raw {
            if touches_cand(a) || touches_cand(b) {
                relevant_reinterp.push((
                    PodReinterpKind::from_u8(k)
                        .expect("invariant: PodReinterpKind tag round-trips through u8"),
                    a,
                    b,
                ));
            }
        }
        relevant_reinterp.sort_unstable();
    }

    let subset_roots = (0..n)
        .filter(|&i| is_superset_cand[i])
        .map(|i| graph.ids[i])
        .chain(relevant_reinterp.iter().flat_map(|&(_, a, b)| [a, b]));
    let pod_global = graph.collect_subset_btree(subset_roots);

    let mut unsafe_cells = BTreeSet::new();
    let mut pod_disqualified = BTreeSet::new();
    let mut pod_audit = TypeEscapeAudit::default();
    for &ty in pod_global.keys() {
        if let Some(idx) = graph.idx_of(ty) {
            if enum_audit.has_idx(idx, BIT_UNSAFE_CELL) {
                unsafe_cells.insert(ty);
            }
            if pod_disq[idx as usize] {
                pod_disqualified.insert(ty);
            }
            if pod_boundary_reached[idx as usize] {
                pod_audit.mark_direct(ty, TypeEscapeFlags::UNLOWERED_REF);
            }
        }
    }

    PodFlatPlan::solve_from_global(
        &pod_global,
        &unsafe_cells,
        &pod_audit,
        pod_disqualified,
        &relevant_reinterp,
    )
}

fn resolve_deferred_sig_and_opaque_markers_dense(
    facts: &[&PartitionReprFacts],
    closure_seeds: &mut FastMap<TypeId, u16>,
) {
    let mut item_sigs: FastMap<Hash128, &ItemSigFact> = FastMap::default();
    for &part in facts {
        for sig in &part.item_signatures {
            item_sigs.entry(sig.name_hash).or_insert(sig);
        }
    }
    let seed_sig = |sig: &ItemSigFact, bits: u16, seeds: &mut FastMap<TypeId, u16>| {
        for &arg in &sig.args {
            *seeds.entry(arg).or_insert(0) |= bits;
        }
        *seeds.entry(sig.result).or_insert(0) |= bits;
    };
    let fail_closed_marker = |fallback_types: &[TypeId],
                              fallback_helpers: &[Hash128],
                              item_sigs: &FastMap<Hash128, &ItemSigFact>,
                              seeds: &mut FastMap<TypeId, u16>| {
        for &ty in fallback_types {
            *seeds.entry(ty).or_insert(0) |= BIT_HOST_BOUNDARY;
        }
        for h in fallback_helpers {
            if let Some(sig) = item_sigs.get(h) {
                seed_sig(sig, BIT_HOST_BOUNDARY, seeds);
            }
        }
    };

    for &part in facts {
        for q in &part.deferred_sig_queries {
            let bits = wire_bits_to_u16(q.flags_bits);
            if bits != 0 {
                if let Some(sig) = item_sigs.get(&q.item_name_hash) {
                    seed_sig(sig, bits, closure_seeds);
                }
            }
        }
        for marker in &part.deferred_opaque_markers {
            match marker {
                DeferredOpaqueMarker::ModuleInitClosure {
                    closure_name_hash,
                    fallback_types,
                    fallback_helper_hashes,
                } => {
                    let ok = closure_name_hash
                        .and_then(|h| item_sigs.get(&h))
                        .is_some_and(|sig| sig.is_fn);
                    if !ok {
                        fail_closed_marker(
                            fallback_types,
                            fallback_helper_hashes,
                            &item_sigs,
                            closure_seeds,
                        );
                    }
                }
                DeferredOpaqueMarker::ScopedTwoClosures {
                    f_name_hash,
                    s_name_hash,
                    fallback_types,
                    fallback_helper_hashes,
                } => {
                    let f_sig = item_sigs.get(f_name_hash).filter(|s| s.is_fn);
                    let s_sig = item_sigs.get(s_name_hash).filter(|s| s.is_fn);
                    if let (Some(f_sig), Some(s_sig)) = (f_sig, s_sig) {
                        for &inp in f_sig.args.iter().skip(1) {
                            *closure_seeds.entry(inp).or_insert(0) |= BIT_HOST_BOUNDARY;
                        }
                        *closure_seeds.entry(f_sig.result).or_insert(0) |= BIT_HOST_BOUNDARY;
                        for &inp in s_sig.args.iter().skip(1) {
                            *closure_seeds.entry(inp).or_insert(0) |= BIT_HOST_BOUNDARY;
                        }
                    } else {
                        fail_closed_marker(
                            fallback_types,
                            fallback_helper_hashes,
                            &item_sigs,
                            closure_seeds,
                        );
                    }
                }
                DeferredOpaqueMarker::SingleTarget {
                    target_name_hash,
                    direct_boundary_types,
                    fallback_types,
                    fallback_helper_hashes,
                } => {
                    if let Some(sig) = item_sigs.get(target_name_hash).filter(|s| s.is_fn) {
                        for &ty in direct_boundary_types {
                            *closure_seeds.entry(ty).or_insert(0) |= BIT_HOST_BOUNDARY;
                        }
                        for &inp in sig.args.iter().skip(1) {
                            *closure_seeds.entry(inp).or_insert(0) |= BIT_HOST_BOUNDARY;
                        }
                        *closure_seeds.entry(sig.result).or_insert(0) |= BIT_HOST_BOUNDARY;
                    } else {
                        fail_closed_marker(
                            fallback_types,
                            fallback_helper_hashes,
                            &item_sigs,
                            closure_seeds,
                        );
                    }
                }
            }
        }
    }
}

/// Hashes ONLY the [`EnumReprPlan`] and [`PodFlatPlan`] decisions whose [`TypeId`] appears in
/// `facts.referenced_types`, plus `enum_plan.sentinel_none` iff at least one referenced type in
/// `facts` was specialized to [`SpecializedEnumRepr::SentinelNiche`].
pub fn hash_partition_repr_slice(
    hasher: &mut Hasher128,
    facts: &PartitionReprFacts,
    enum_plan: &EnumReprPlan,
    pod_plan: &PodFlatPlan,
) {
    hasher.write(b"mires.repr_slice.v1\0");

    let pod_layouts = pod_plan.layouts();
    let dec_bounds = enum_plan
        .decisions
        .first_key_value()
        .zip(enum_plan.decisions.last_key_value())
        .map(|((&lo, _), (&hi, _))| (lo, hi));
    let nt_bounds = enum_plan
        .newtype_erasures
        .first_key_value()
        .zip(enum_plan.newtype_erasures.last_key_value())
        .map(|((&lo, _), (&hi, _))| (lo, hi));
    let imm_bounds = enum_plan
        .immutable_int_tag_enums
        .first()
        .zip(enum_plan.immutable_int_tag_enums.last())
        .map(|(&lo, &hi)| (lo, hi));
    let smi_bounds = enum_plan
        .smi_u32_fields
        .first()
        .zip(enum_plan.smi_u32_fields.last())
        .map(|(&(lo, _), &(hi, _))| (lo, hi));
    let split_i64_bounds = enum_plan
        .split_i64_fields
        .first()
        .zip(enum_plan.split_i64_fields.last())
        .map(|(&(lo, _), &(hi, _))| (lo, hi));
    let pod_bounds = pod_layouts
        .first_key_value()
        .zip(pod_layouts.last_key_value())
        .map(|((&lo, _), (&hi, _))| (lo, hi));

    if dec_bounds.is_none()
        && nt_bounds.is_none()
        && imm_bounds.is_none()
        && smi_bounds.is_none()
        && split_i64_bounds.is_none()
        && pod_bounds.is_none()
    {
        hasher.write(&[6, 0, 8, 0, 9, 0]);
        return;
    }

    let is_strictly_sorted = facts.referenced_types.windows(2).all(|w| w[0] < w[1]);
    let dedup_buf: Vec<TypeId>;
    let ref_types: &[TypeId] = if is_strictly_sorted {
        &facts.referenced_types
    } else {
        let mut sorted = facts.referenced_types.clone();
        sorted.sort_unstable();
        sorted.dedup();
        dedup_buf = sorted;
        &dedup_buf
    };

    let mut uses_sentinel = false;
    let mut uses_err_box = false;

    for &ty in ref_types {
        if let Some((lo, hi)) = dec_bounds {
            if ty >= lo && ty <= hi {
                if let Some(&repr) = enum_plan.decisions.get(&ty) {
                    hasher.write(&[1]);
                    hasher.write(&ty.0.to_le_bytes());
                    match repr {
                        SpecializedEnumRepr::IntTag { fieldless } => {
                            hasher.write(&[1, u8::from(fieldless)]);
                        }
                        SpecializedEnumRepr::NullNiche {
                            none_variant,
                            some_variant,
                        } => {
                            hasher.write(&[2]);
                            hasher.write(&none_variant.to_le_bytes());
                            hasher.write(&some_variant.to_le_bytes());
                        }
                        SpecializedEnumRepr::SentinelNiche {
                            none_variant,
                            some_variant,
                            some_field,
                        } => {
                            uses_sentinel = true;
                            hasher.write(&[3]);
                            hasher.write(&none_variant.to_le_bytes());
                            hasher.write(&some_variant.to_le_bytes());
                            hasher.write(&some_field.to_le_bytes());
                        }
                        SpecializedEnumRepr::ErrBox {
                            ok_variant,
                            ok_field,
                            err_variant,
                            err_field,
                        } => {
                            uses_err_box = true;
                            hasher.write(&[4]);
                            hasher.write(&ok_variant.to_le_bytes());
                            hasher.write(&ok_field.to_le_bytes());
                            hasher.write(&err_variant.to_le_bytes());
                            hasher.write(&err_field.to_le_bytes());
                        }
                    }
                }
            }
        }

        if let Some((lo, hi)) = nt_bounds {
            if ty >= lo && ty <= hi {
                if let Some(&tf) = enum_plan.newtype_erasures.get(&ty) {
                    hasher.write(&[2]);
                    hasher.write(&ty.0.to_le_bytes());
                    hasher.write(&tf.field.to_le_bytes());
                    hasher.write(&tf.ty.0.to_le_bytes());
                }
            }
        }

        if let Some((lo, hi)) = imm_bounds {
            if ty >= lo && ty <= hi && enum_plan.immutable_int_tag_enums.contains(&ty) {
                hasher.write(&[3]);
                hasher.write(&ty.0.to_le_bytes());
            }
        }

        if let Some((lo, hi)) = smi_bounds {
            if ty >= lo && ty <= hi {
                for &(_, field_idx) in enum_plan.smi_u32_fields.range((ty, 0)..=(ty, u32::MAX)) {
                    hasher.write(&[4]);
                    hasher.write(&ty.0.to_le_bytes());
                    hasher.write(&field_idx.to_le_bytes());
                }
            }
        }

        if let Some((lo, hi)) = split_i64_bounds {
            if ty >= lo && ty <= hi {
                for &(_, field_idx) in enum_plan.split_i64_fields.range((ty, 0)..=(ty, u32::MAX)) {
                    hasher.write(&[7]);
                    hasher.write(&ty.0.to_le_bytes());
                    hasher.write(&field_idx.to_le_bytes());
                }
            }
        }

        if let Some((lo, hi)) = pod_bounds {
            if ty >= lo && ty <= hi {
                if let Some(layout) = pod_layouts.get(&ty) {
                    hasher.write(&[5]);
                    hasher.write(&ty.0.to_le_bytes());
                    let elem_tag = match layout.elem {
                        PodFlatElem::U8 => 0u8,
                        PodFlatElem::I8 => 1u8,
                    };
                    hasher.write(&[elem_tag, layout.depth]);
                    hasher.write(&layout.len.to_le_bytes());
                    hasher.write(&(layout.fields.len() as u32).to_le_bytes());
                    for field in &layout.fields {
                        match field {
                            PodFlatFieldKind::Zst => hasher.write(&[0]),
                            PodFlatFieldKind::ByteLeaf { offset } => {
                                hasher.write(&[1]);
                                hasher.write(&offset.to_le_bytes());
                            }
                            PodFlatFieldKind::SubBytes { offset, len, ty } => {
                                hasher.write(&[2]);
                                hasher.write(&offset.to_le_bytes());
                                hasher.write(&len.to_le_bytes());
                                hasher.write(&ty.0.to_le_bytes());
                            }
                        }
                    }
                    hasher.write(&(layout.nested_pod_flat.len() as u32).to_le_bytes());
                    for &child in &layout.nested_pod_flat {
                        hasher.write(&child.0.to_le_bytes());
                    }
                }
            }
        }
    }

    hasher.write(&[6]);
    if uses_sentinel {
        match &enum_plan.sentinel_none {
            Some(name) => {
                hasher.write(&[1]);
                let bytes = name.as_str().as_bytes();
                hasher.write(&(bytes.len() as u32).to_le_bytes());
                hasher.write(bytes);
            }
            None => hasher.write(&[0]),
        }
    } else {
        hasher.write(&[0]);
    }

    hasher.write(&[8]);
    if uses_err_box {
        match &enum_plan.err_box_ctor {
            Some(name) => {
                hasher.write(&[1]);
                let bytes = name.as_str().as_bytes();
                hasher.write(&(bytes.len() as u32).to_le_bytes());
                hasher.write(bytes);
            }
            None => hasher.write(&[0]),
        }
    } else {
        hasher.write(&[0]);
    }
}

/// Applies `plan` (`newtype_erasures`, `decisions`, and `immutable_int_tag_enums`) strictly to
/// `subset` without scanning or modifying any untouched item in `table`.
pub fn apply_enum_plan_to_subset(
    table: &mut BTreeMap<JsName, LinkItem>,
    subset: &[JsName],
    plan: &EnumReprPlan,
) {
    rewrite_subset_interns(table, subset, plan);
}

#[cfg(test)]
#[expect(
    clippy::too_many_lines,
    reason = "unit tests build multi-partition JIR fixtures inline"
)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, ValueDef, ValueId,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::StrId;
    use mires_object::jir::origin::{OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, AggregateKind, BasicBlock, BlockId, Body, BodySemantic, BorrowKind, Call,
        CallSemantic, Callee, CastKind, ConstTree, Constant, DefinitionId, DirectItemRef, FnBody,
        HostPayload, ItemId, Local, LocalId, LocalRole, Operand, OperandKind, Place, Projection,
        Rvalue, Signature, Statement, StatementKind, StaticBody, StaticPath, StaticRef, StaticStep,
        Terminator, TypeId,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, AdtMeta, BoundaryKind, EnumRepr, EnumTagLayout, FieldDescriptor, FieldKey,
        IntFacts, IntWidth, JsFacts, LayoutFacts, PinnedBoundary, PointerForm, SigAbi,
        SigDescriptor, SpecializedEnumRepr, TransparentField, TypeDescriptor, TypeKind,
        VariantDescriptor, WireEnumRepr,
    };

    use super::*;
    use crate::item::{ItemMap, LinkJir, Linkage};
    use crate::opts::{OptimizerConfig, Profile};
    use crate::plan::enum_repr::specialize_table;

    fn speed_opts() -> Opts {
        Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        }
    }

    fn base_js(id: TypeId, is_indirect: bool) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn unit_desc(id: TypeId) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(id, false),
        }
    }

    fn int_desc(id: TypeId, signed: bool, width: IntWidth) -> TypeDescriptor {
        let mut js = base_js(id, false);
        js.int = Some(IntFacts { signed, width });
        let bytes = u64::from(width.bits() / 8);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(bytes, NonZeroU64::new(bytes).expect("non-zero width")),
            js,
        }
    }

    fn ref_desc(id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm) -> TypeDescriptor {
        let mut js = base_js(id, false);
        js.pointer_form = Some(form);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn raw_ptr_desc(id: TypeId, pointee: TypeId) -> TypeDescriptor {
        let mut js = base_js(id, false);
        js.pointer_form = Some(PointerForm::Thin);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn array_desc(id: TypeId, element: TypeId, length: u64, size: u64) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Array { element, length },
            layout: LayoutFacts::sized(size, NonZeroU64::new(1).unwrap()),
            js: base_js(id, true),
        }
    }

    fn option_desc(
        id: TypeId,
        def_hash: u64,
        payload_ty: TypeId,
        none_name: StrId,
        some_name: StrId,
        f0_name: StrId,
        boundary_kind: BoundaryKind,
    ) -> TypeDescriptor {
        let mut js = base_js(id, true);
        js.needs_clone = true;
        js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: vec![payload_ty],
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: none_name,
                            fields: Vec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: payload_ty,
                                offset: 4,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta {
                    boundary_kind,
                    ..AdtMeta::default()
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn two_payload_enum_desc(
        id: TypeId,
        def_hash: u64,
        v0_name: StrId,
        v1_name: StrId,
        f0_name: StrId,
        payload_ty: TypeId,
    ) -> TypeDescriptor {
        let mut js = base_js(id, true);
        js.needs_clone = true;
        js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: v0_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: payload_ty,
                                offset: 4,
                            }],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v1_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: payload_ty,
                                offset: 4,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn struct_desc(
        id: TypeId,
        def_hash: u64,
        name: StrId,
        args: Vec<TypeId>,
        fields: Vec<FieldDescriptor>,
        size: u64,
        meta: AdtMeta,
    ) -> TypeDescriptor {
        let mut js = base_js(id, true);
        js.fields = fields.clone();
        TypeDescriptor {
            id,
            name: Some(name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args,
                kind: AdtKind::Struct { name, fields },
                meta,
            },
            layout: LayoutFacts::sized(size, NonZeroU64::new(1).unwrap()),
            js,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "unit-test LinkItem fixture builder"
    )]
    fn make_fn_item(
        name: &str,
        item_hash: u64,
        interns: Arc<Interns>,
        args: Vec<TypeId>,
        result: TypeId,
        locals: Vec<Local>,
        blocks: Vec<BasicBlock>,
        exported: bool,
    ) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: item_hash,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: item_id,
            signature: Signature {
                arguments: args,
                result,
                abi: AbiSignature::default(),
            },
            locals: IndexVec::from(locals),
            blocks: IndexVec::from(blocks),
            semantic: BodySemantic::Ordinary,
        });
        let linkage = if exported {
            Linkage::exported(js_name.clone())
        } else {
            Linkage::internal()
        };
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(summary, body, OriginTable::empty(StrId(0)), interns);
        LinkItem {
            name: js_name,
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage,
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        }
    }

    fn make_static_item(
        name: &str,
        item_hash: u64,
        interns: Arc<Interns>,
        ty: TypeId,
        init: ConstTree,
    ) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: item_hash,
            },
            instantiation: 0,
        };
        let body = Body::Static(StaticBody {
            item: item_id,
            ty,
            mutable: false,
            init,
        });
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
            .with_kind(ItemKind::Static);
        let jir = LinkJir::from_decoded(summary, body, OriginTable::empty(StrId(0)), interns);
        LinkItem {
            name: js_name,
            kind: ItemKind::Static,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        }
    }

    /// Strips decoded JIR bodies and `Interns` from every item NOT in `keep` (simulating ThinLTO
    /// Stage 1/2 where sibling cached partitions are not decoded while scanning a miss partition).
    fn table_with_only_decoded(
        table: &BTreeMap<JsName, LinkItem>,
        keep: &[JsName],
    ) -> BTreeMap<JsName, LinkItem> {
        let keep_set: BTreeSet<&str> = keep.iter().map(JsName::as_str).collect();
        let mut out = BTreeMap::new();
        for (name, item) in table {
            if keep_set.contains(name.as_str()) {
                out.insert(name.clone(), item.clone());
            } else {
                let mut stripped = item.clone();
                if let Some(summary) = item.jir.summary().cloned() {
                    stripped.jir = LinkJir::from_summary(summary);
                }
                out.insert(name.clone(), stripped);
            }
        }
        out
    }

    #[test]
    fn flag_bits_round_trip_covers_every_flag_and_composite_mask() {
        let all_flags = [
            TypeEscapeFlags::NONE,
            TypeEscapeFlags::EXPORTED,
            TypeEscapeFlags::HOST_BOUNDARY,
            TypeEscapeFlags::REPR_C,
            TypeEscapeFlags::VTABLE_CONCRETE,
            TypeEscapeFlags::RAW_PTR_TAKEN,
            TypeEscapeFlags::TRANSMUTED,
            TypeEscapeFlags::UNSAFE_CELL,
            TypeEscapeFlags::STATIC_INIT,
            TypeEscapeFlags::UNLOWERED_REF,
            TypeEscapeFlags::MUTATED,
            TypeEscapeFlags::NEWTYPE_PINNED,
            TypeEscapeFlags::ENUM_PINNED,
            TypeEscapeFlags::BOUNDARY_WALK,
            TypeEscapeFlags::SMI_DISQUALIFIED,
            TypeEscapeFlags::SOA_BOUNDARY_DISQUALIFIED,
        ];
        for flag in all_flags {
            let bits = flags_to_bits(flag);
            assert_eq!(bits_to_flags(bits), flag);
        }
    }

    #[test]
    fn multi_partition_parity_matches_whole_program_specialize_table() {
        // Shared primitive & domain TypeIds across 3 distinct CGU Interns (Partitions A, B, C).
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_opt_u32 = TypeId(3);
        let t_opt_opt_u32 = TypeId(4);
        let t_opt_unit = TypeId(5);
        let t_imm_enum = TypeId(6);
        let t_mut_enum = TypeId(7);
        let t_ref_mut_enum = TypeId(8);
        let t_newtype_ok = TypeId(9);
        let t_newtype_cast = TypeId(10);
        let t_non_transparent = TypeId(11);
        let t_smi_node = TypeId(12);
        let t_ref_smi_node = TypeId(13);
        let t_exported_enum = TypeId(14);
        let t_fn_ptr_export = TypeId(15);
        let t_map_val_exp = TypeId(16);
        let t_opt_map_val_exp = TypeId(17);
        let t_host_map_exp = TypeId(18);
        let t_map_entry_exp = TypeId(19);
        let t_map_val_int = TypeId(20);
        let t_opt_map_val_int = TypeId(21);
        let t_host_map_int = TypeId(22);
        let t_static_wrap = TypeId(23);
        let t_static_holder = TypeId(24);
        let t_ref_static_wrap = TypeId(25);

        let build_base_interns = || {
            let mut interns = Interns::new();
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_f0 = interns.intern_str("_0");
            let s_a = interns.intern_str("a");
            let s_b = interns.intern_str("b");
            let s_value = interns.intern_str("value");
            let s_wrap = interns.intern_str("Wrap");
            let s_cast_wrap = interns.intern_str("CastWrap");
            let s_pair = interns.intern_str("Pair");
            let s_node = interns.intern_str("SmiNode");
            let s_hmap = interns.intern_str("HostMap");
            let s_mentry = interns.intern_str("MapEntry");
            let s_swrap = interns.intern_str("StaticWrap");
            let s_sholder = interns.intern_str("StaticHolder");
            let s_inner = interns.intern_str("inner");
            let s_v0 = interns.intern_str("A");
            let s_v1 = interns.intern_str("B");

            let sig_exp = interns.intern_sig(SigDescriptor {
                inputs: vec![t_exported_enum],
                output: t_unit,
                abi: SigAbi::Rust,
                track_caller: false,
                unwind: false,
            });
            let fn_ptr_desc = TypeDescriptor {
                id: t_fn_ptr_export,
                name: None,
                kind: TypeKind::FnPtr { sig: sig_exp },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: base_js(t_fn_ptr_export, false),
            };

            for d in [
                unit_desc(t_unit),
                int_desc(t_u32, false, IntWidth::W32),
                option_desc(
                    t_opt_u32,
                    101,
                    t_u32,
                    s_none,
                    s_some,
                    s_f0,
                    BoundaryKind::Option,
                ),
                option_desc(
                    t_opt_opt_u32,
                    102,
                    t_opt_u32,
                    s_none,
                    s_some,
                    s_f0,
                    BoundaryKind::Option,
                ),
                option_desc(
                    t_opt_unit,
                    103,
                    t_unit,
                    s_none,
                    s_some,
                    s_f0,
                    BoundaryKind::Option,
                ),
                two_payload_enum_desc(t_imm_enum, 104, s_v0, s_v1, s_f0, t_u32),
                two_payload_enum_desc(t_mut_enum, 105, s_v0, s_v1, s_f0, t_u32),
                ref_desc(t_ref_mut_enum, t_mut_enum, true, PointerForm::Thin),
                struct_desc(
                    t_newtype_ok,
                    106,
                    s_wrap,
                    Vec::new(),
                    vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u32,
                        offset: 0,
                    }],
                    4,
                    AdtMeta::default(),
                ),
                struct_desc(
                    t_newtype_cast,
                    107,
                    s_cast_wrap,
                    Vec::new(),
                    vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u32,
                        offset: 0,
                    }],
                    4,
                    AdtMeta::default(),
                ),
                struct_desc(
                    t_non_transparent,
                    108,
                    s_pair,
                    Vec::new(),
                    vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_a),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_b),
                            ty: t_u32,
                            offset: 4,
                        },
                    ],
                    8,
                    AdtMeta::default(),
                ),
                struct_desc(
                    t_smi_node,
                    109,
                    s_node,
                    Vec::new(),
                    vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_a),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_b),
                            ty: t_u32,
                            offset: 4,
                        },
                    ],
                    8,
                    AdtMeta::default(),
                ),
                ref_desc(t_ref_smi_node, t_smi_node, false, PointerForm::Thin),
                option_desc(
                    t_exported_enum,
                    110,
                    t_u32,
                    s_none,
                    s_some,
                    s_f0,
                    BoundaryKind::Option,
                ),
                fn_ptr_desc,
                int_desc(t_map_val_exp, true, IntWidth::W32),
                option_desc(
                    t_opt_map_val_exp,
                    111,
                    t_map_val_exp,
                    s_none,
                    s_some,
                    s_f0,
                    BoundaryKind::Option,
                ),
                struct_desc(
                    t_host_map_exp,
                    112,
                    s_hmap,
                    vec![t_u32, t_map_val_exp],
                    vec![FieldDescriptor {
                        key: FieldKey::Name(s_value),
                        ty: t_u32,
                        offset: 0,
                    }],
                    4,
                    AdtMeta {
                        boundary_kind: BoundaryKind::HostHashMap,
                        ..AdtMeta::default()
                    },
                ),
                struct_desc(
                    t_map_entry_exp,
                    113,
                    s_mentry,
                    vec![t_map_val_exp],
                    vec![FieldDescriptor {
                        key: FieldKey::Name(s_value),
                        ty: t_opt_map_val_exp,
                        offset: 0,
                    }],
                    8,
                    AdtMeta {
                        boundary: PinnedBoundary::Host,
                        ..AdtMeta::default()
                    },
                ),
                int_desc(t_map_val_int, false, IntWidth::W16),
                option_desc(
                    t_opt_map_val_int,
                    114,
                    t_map_val_int,
                    s_none,
                    s_some,
                    s_f0,
                    BoundaryKind::Option,
                ),
                struct_desc(
                    t_host_map_int,
                    115,
                    s_hmap,
                    vec![t_u32, t_map_val_int],
                    vec![FieldDescriptor {
                        key: FieldKey::Name(s_value),
                        ty: t_u32,
                        offset: 0,
                    }],
                    4,
                    AdtMeta {
                        boundary_kind: BoundaryKind::HostHashMap,
                        ..AdtMeta::default()
                    },
                ),
                struct_desc(
                    t_static_wrap,
                    116,
                    s_swrap,
                    Vec::new(),
                    vec![FieldDescriptor {
                        key: FieldKey::Name(s_inner),
                        ty: t_u32,
                        offset: 0,
                    }],
                    4,
                    AdtMeta::default(),
                ),
                struct_desc(
                    t_static_holder,
                    117,
                    s_sholder,
                    Vec::new(),
                    vec![FieldDescriptor {
                        key: FieldKey::Name(s_a),
                        ty: t_static_wrap,
                        offset: 0,
                    }],
                    4,
                    AdtMeta::default(),
                ),
                ref_desc(t_ref_static_wrap, t_static_wrap, false, PointerForm::Thin),
            ] {
                interns.types.insert(d);
            }
            (interns, s_a)
        };

        // Partition A: builds SmiNode with u32::MAX, holds StaticHolder static, uses NullNiche/
        // SentinelNiche/IntTag/Newtype/internal HostMap.
        let (interns_a, _) = build_base_interns();
        let interns_a = Arc::new(interns_a);
        let f_a = JsName::new("part_a_fn".to_owned());
        let s_a_name = JsName::new("part_a_static".to_owned());
        let item_a = make_fn_item(
            "part_a_fn",
            201,
            interns_a.clone(),
            vec![
                t_opt_opt_u32,
                t_opt_unit,
                t_imm_enum,
                t_newtype_ok,
                t_host_map_int,
                t_opt_map_val_int,
            ],
            t_smi_node,
            vec![
                Local {
                    role: LocalRole::Return,
                    ty: t_smi_node,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: t_opt_opt_u32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: t_u32,
                },
            ],
            vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: t_u32,
                            },
                            value: Rvalue::Use(Operand {
                                ty: t_u32,
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: u128::from(u32::MAX),
                                    bytes: 4,
                                }),
                            }),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: t_smi_node,
                            },
                            value: Rvalue::Aggregate {
                                kind: AggregateKind::Adt {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 109,
                                    },
                                    variant: 0,
                                    active_field: None,
                                },
                                result: t_smi_node,
                                operands: vec![
                                    Operand {
                                        ty: t_u32,
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(2),
                                            projection: Vec::new(),
                                            ty: t_u32,
                                        }),
                                    },
                                    Operand {
                                        ty: t_u32,
                                        kind: OperandKind::Constant(Constant::Scalar {
                                            bits: 0,
                                            bytes: 4,
                                        }),
                                    },
                                ],
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            }],
            false,
        );
        let item_static = make_static_item(
            "part_a_static",
            202,
            interns_a,
            t_static_holder,
            ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![ConstTree::Scalar {
                bits: 7,
                bytes: 4,
            }])]),
        );

        // Partition B: takes `&mut t_mut_enum`, takes `&node.b` (disqualifying Smi field 1),
        // casts `t_newtype_cast -> t_non_transparent`, and reads `StaticField(part_a_static, .a)`.
        let (mut interns_b, s_field_a) = build_base_interns();
        let s_stat_link = interns_b.intern_str("part_a_static");
        let interns_b = Arc::new(interns_b);
        let f_b = JsName::new("part_b_fn".to_owned());
        let item_b = make_fn_item(
            "part_b_fn",
            203,
            interns_b,
            vec![t_mut_enum, t_smi_node, t_newtype_cast],
            t_ref_static_wrap,
            vec![
                Local {
                    role: LocalRole::Return,
                    ty: t_ref_static_wrap,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: t_mut_enum,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: t_smi_node,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: t_newtype_cast,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: t_ref_mut_enum,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: t_ref_smi_node,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: t_non_transparent,
                },
            ],
            vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(4),
                                projection: Vec::new(),
                                ty: t_ref_mut_enum,
                            },
                            value: Rvalue::Reference {
                                place: Place {
                                    local: LocalId(1),
                                    projection: Vec::new(),
                                    ty: t_mut_enum,
                                },
                                kind: BorrowKind::Mutable,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(5),
                                projection: Vec::new(),
                                ty: t_ref_smi_node,
                            },
                            value: Rvalue::Reference {
                                place: Place {
                                    local: LocalId(2),
                                    projection: vec![Projection::Field {
                                        field: 1,
                                        ty: t_u32,
                                    }],
                                    ty: t_u32,
                                },
                                kind: BorrowKind::Shared,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(6),
                                projection: Vec::new(),
                                ty: t_non_transparent,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::Transmute,
                                value: Operand {
                                    ty: t_newtype_cast,
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(3),
                                        projection: Vec::new(),
                                        ty: t_newtype_cast,
                                    }),
                                },
                                result: t_non_transparent,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: t_ref_static_wrap,
                            },
                            value: Rvalue::Use(Operand {
                                ty: t_ref_static_wrap,
                                kind: OperandKind::Constant(Constant::Memory(
                                    ConstTree::StaticField {
                                        target: StaticRef {
                                            definition: DefinitionId {
                                                crate_id: 1,
                                                local_hash: 202,
                                            },
                                            link_name: s_stat_link,
                                        },
                                        path: StaticPath::single(StaticStep::Field(s_field_a)),
                                    },
                                )),
                            }),
                        },
                    },
                ],
                terminator: Terminator::Return,
            }],
            false,
        );

        // Partition C: exported boundary item exposing `FnPtr(t_exported_enum -> ())` and
        // `HostHashMap<u32, t_map_val_exp>`.
        let (interns_c, _) = build_base_interns();
        let interns_c = Arc::new(interns_c);
        let f_c = JsName::new("part_c_export".to_owned());
        let item_c = make_fn_item(
            "part_c_export",
            204,
            interns_c,
            vec![t_fn_ptr_export, t_host_map_exp],
            t_unit,
            vec![Local {
                role: LocalRole::Return,
                ty: t_unit,
            }],
            vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }],
            true,
        );

        let mut table = BTreeMap::new();
        table.insert(f_a.clone(), item_a);
        table.insert(s_a_name.clone(), item_static);
        table.insert(f_b.clone(), item_b);
        table.insert(f_c.clone(), item_c);

        let reachable = vec![f_a.clone(), s_a_name.clone(), f_b.clone(), f_c.clone()];
        let opts = speed_opts();
        let extra_excluded = BTreeSet::new();

        // Whole-program reference plan.
        let whole_plan = specialize_table(
            &mut table.clone(),
            &reachable,
            &reachable,
            &extra_excluded,
            &opts,
        );

        // Partitioned scan (with sibling partitions stripped of decoded bodies!) + wire round-trip.
        let offered_set: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
        let items_by_id = build_items_by_id(&table);
        let drop_glue_by_ty = build_drop_glue_by_ty(&table);

        let part_a_items = vec![f_a, s_a_name];
        let part_b_items = vec![f_b];
        let part_c_items = vec![f_c];

        let table_a = table_with_only_decoded(&table, &part_a_items);
        let table_b = table_with_only_decoded(&table, &part_b_items);
        let table_c = table_with_only_decoded(&table, &part_c_items);

        let facts_a = scan_partition_repr_facts(
            &table_a,
            &part_a_items,
            &offered_set,
            &items_by_id,
            &drop_glue_by_ty,
            &opts,
        );
        let facts_b = scan_partition_repr_facts(
            &table_b,
            &part_b_items,
            &offered_set,
            &items_by_id,
            &drop_glue_by_ty,
            &opts,
        );
        let facts_c = scan_partition_repr_facts(
            &table_c,
            &part_c_items,
            &offered_set,
            &items_by_id,
            &drop_glue_by_ty,
            &opts,
        );

        let rt_a = PartitionReprFacts::from_wire_bytes(&facts_a.to_wire_bytes())
            .expect("round-trip facts_a");
        let rt_b = PartitionReprFacts::from_wire_bytes(&facts_b.to_wire_bytes())
            .expect("round-trip facts_b");
        let rt_c = PartitionReprFacts::from_wire_bytes(&facts_c.to_wire_bytes())
            .expect("round-trip facts_c");
        assert_eq!(rt_a, facts_a);
        assert_eq!(rt_b, facts_b);
        assert_eq!(rt_c, facts_c);

        let (part_plan, _pod_plan) =
            solve_repr_plans_from_partition_facts(&[&rt_a, &rt_b, &rt_c], &extra_excluded, &opts);

        assert_eq!(
            part_plan, whole_plan,
            "partition-facts EnumReprPlan must be 100% identical to whole-program specialize_table"
        );

        // Sanity-check every single optimization feature exercised by this fixture.
        assert_eq!(
            part_plan.decisions.get(&t_opt_u32),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1
            })
        );
        assert_eq!(
            part_plan.decisions.get(&t_opt_opt_u32),
            Some(&SpecializedEnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 1,
                some_field: 0,
            })
        );
        assert_eq!(
            part_plan.sentinel_none.as_ref().map(JsName::as_str),
            Some("$sn")
        );
        assert_eq!(
            part_plan.decisions.get(&t_opt_unit),
            Some(&SpecializedEnumRepr::IntTag { fieldless: true })
        );
        assert!(part_plan.immutable_int_tag_enums.contains(&t_imm_enum));
        assert!(
            !part_plan.immutable_int_tag_enums.contains(&t_mut_enum),
            "cross-partition &mut borrow in Partition B must disqualify deep immutability"
        );
        assert_eq!(
            part_plan.newtype_erasures.get(&t_newtype_ok),
            Some(&TransparentField {
                field: 0,
                ty: t_u32
            })
        );
        assert!(
            !part_plan.newtype_erasures.contains_key(&t_newtype_cast),
            "cross-partition Transmute against non-transparent struct must block newtype erasure"
        );
        assert!(
            !part_plan.newtype_erasures.contains_key(&t_static_holder),
            "cross-partition StaticField path must pin StaticHolder against newtype erasure"
        );
        assert!(
            !part_plan.decisions.contains_key(&t_exported_enum),
            "FnPtr signature edge under exported fn must protect t_exported_enum"
        );
        assert!(
            !part_plan.decisions.contains_key(&t_opt_map_val_exp),
            "exported HostHashMap in Partition C must exclude MapEntry's Option<V> in Partition A"
        );
        assert_eq!(
            part_plan.decisions.get(&t_opt_map_val_int),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1
            }),
            "internal non-exported HostHashMap must keep full niche specialization"
        );
        assert_eq!(
            part_plan.smi_u32_fields,
            BTreeSet::from([(t_smi_node, 0)]),
            "cross-partition &node.b must exclude field 1 while keeping field 0 as Smi"
        );
    }

    #[test]
    fn pod_flat_partition_facts_matches_pod_flat_analyze() {
        let t_unit = TypeId(1);
        let t_u8 = TypeId(2);
        let t_arr2 = TypeId(3);
        let t_inner2 = TypeId(4);
        let t_outer4 = TypeId(5);
        let t_bytes8 = TypeId(6);
        let t_small4_reinterp = TypeId(7);
        let t_small4_plain = TypeId(8);
        let t_exported8 = TypeId(9);
        let t_host8 = TypeId(10);
        let t_ptr_small4 = TypeId(11);
        let t_ptr_u8 = TypeId(12);

        let build_interns = || {
            let mut interns = Interns::new();
            let s_f0 = interns.intern_str("f0");
            let s_f1 = interns.intern_str("f1");
            let s_f2 = interns.intern_str("f2");
            let s_f3 = interns.intern_str("f3");
            let s_f4 = interns.intern_str("f4");
            let s_f5 = interns.intern_str("f5");
            let s_f6 = interns.intern_str("f6");
            let s_f7 = interns.intern_str("f7");
            let s_inner = interns.intern_str("Inner2");
            let s_outer = interns.intern_str("Outer4");
            let s_b8 = interns.intern_str("Bytes8");
            let s_s4r = interns.intern_str("Small4Reinterp");
            let s_s4p = interns.intern_str("Small4Plain");
            let s_e8 = interns.intern_str("Exported8");
            let s_h8 = interns.intern_str("Host8");
            let s_rt = interns.intern_str("some_rt");

            let eight_u8 = vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_u8,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_f1),
                    ty: t_u8,
                    offset: 1,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_f2),
                    ty: t_u8,
                    offset: 2,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_f3),
                    ty: t_u8,
                    offset: 3,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_f4),
                    ty: t_u8,
                    offset: 4,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_f5),
                    ty: t_u8,
                    offset: 5,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_f6),
                    ty: t_u8,
                    offset: 6,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_f7),
                    ty: t_u8,
                    offset: 7,
                },
            ];
            let four_u8 = eight_u8[..4].to_vec();
            let two_u8 = eight_u8[..2].to_vec();

            for d in [
                unit_desc(t_unit),
                int_desc(t_u8, false, IntWidth::W8),
                array_desc(t_arr2, t_u8, 2, 2),
                struct_desc(
                    t_inner2,
                    301,
                    s_inner,
                    Vec::new(),
                    two_u8,
                    2,
                    AdtMeta::default(),
                ),
                struct_desc(
                    t_outer4,
                    302,
                    s_outer,
                    Vec::new(),
                    vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_inner2,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_arr2,
                            offset: 2,
                        },
                    ],
                    4,
                    AdtMeta::default(),
                ),
                struct_desc(
                    t_bytes8,
                    303,
                    s_b8,
                    Vec::new(),
                    eight_u8.clone(),
                    8,
                    AdtMeta::default(),
                ),
                struct_desc(
                    t_small4_reinterp,
                    304,
                    s_s4r,
                    Vec::new(),
                    four_u8.clone(),
                    4,
                    AdtMeta::default(),
                ),
                struct_desc(
                    t_small4_plain,
                    305,
                    s_s4p,
                    Vec::new(),
                    four_u8,
                    4,
                    AdtMeta::default(),
                ),
                struct_desc(
                    t_exported8,
                    306,
                    s_e8,
                    Vec::new(),
                    eight_u8.clone(),
                    8,
                    AdtMeta::default(),
                ),
                struct_desc(
                    t_host8,
                    307,
                    s_h8,
                    Vec::new(),
                    eight_u8,
                    8,
                    AdtMeta::default(),
                ),
                raw_ptr_desc(t_ptr_small4, t_small4_reinterp),
                raw_ptr_desc(t_ptr_u8, t_u8),
            ] {
                interns.types.insert(d);
            }
            (Arc::new(interns), s_rt)
        };

        let (interns_a, _) = build_interns();
        let (interns_b, s_rt_b) = build_interns();

        let f_a = JsName::new("pod_a".to_owned());
        let item_a = make_fn_item(
            "pod_a",
            310,
            interns_a,
            vec![t_outer4, t_bytes8, t_small4_plain],
            t_unit,
            vec![Local {
                role: LocalRole::Return,
                ty: t_unit,
            }],
            vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }],
            false,
        );

        let f_b = JsName::new("pod_b".to_owned());
        let item_b = make_fn_item(
            "pod_b",
            311,
            interns_b.clone(),
            vec![t_ptr_small4, t_host8],
            t_unit,
            vec![
                Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: t_ptr_small4,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: t_host8,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: t_ptr_u8,
                },
            ],
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: t_ptr_u8,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PtrToPtr,
                                value: Operand {
                                    ty: t_ptr_small4,
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(1),
                                        projection: Vec::new(),
                                        ty: t_ptr_small4,
                                    }),
                                },
                                result: t_ptr_u8,
                            },
                        },
                    }],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Runtime {
                            member: s_rt_b,
                            sysroot: true,
                        },
                        arguments: vec![Operand {
                            ty: t_host8,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: t_host8,
                            }),
                        }],
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: t_unit,
                        },
                        target: Some(BlockId(1)),
                        unwind: mires_object::jir::semantic::Unwind::Continue,
                        semantic: CallSemantic::Ordinary,
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
            false,
        );

        let f_exp = JsName::new("pod_exp".to_owned());
        let item_exp = make_fn_item(
            "pod_exp",
            312,
            interns_b,
            vec![t_exported8],
            t_unit,
            vec![Local {
                role: LocalRole::Return,
                ty: t_unit,
            }],
            vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }],
            true,
        );

        // Equivalent post-SSA Funcs for whole-program `PodFlatPlan::analyze`.
        let mk_func =
            |item_hash: u64, args: Vec<TypeId>, values: Vec<TypeId>, ops: Vec<Op>| -> Func {
                let mut fvals = IndexVec::new();
                for ty in values {
                    fvals.push(ValueDef {
                        ty,
                        origin: OriginId(0),
                        carrier: Carrier::Baseline,
                    });
                }
                let params: Vec<ValueId> = (0..args.len() as u32).map(ValueId).collect();
                let mut blocks = IndexVec::new();
                blocks.push(RBlock {
                    params,
                    plain_ops: ops,
                    term: RTerm::Return(None),
                });
                Func {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: item_hash,
                        },
                        instantiation: 0,
                    },
                    sig: Signature {
                        arguments: args,
                        result: t_unit,
                        abi: AbiSignature::default(),
                    },
                    values: fvals,
                    cells: IndexVec::new(),
                    blocks,
                }
            };

        let func_a = mk_func(
            310,
            vec![t_outer4, t_bytes8, t_small4_plain],
            vec![t_outer4, t_bytes8, t_small4_plain],
            Vec::new(),
        );
        let func_b = mk_func(
            311,
            vec![t_ptr_small4, t_host8],
            vec![t_ptr_small4, t_host8, t_ptr_u8, t_unit],
            vec![
                Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_small4,
                        to: t_ptr_u8,
                    },
                },
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Runtime {
                            member: s_rt_b,
                            sysroot: true,
                        },
                        args: vec![ValueId(1)],
                        semantic: CallSemantic::Ordinary,
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                    },
                },
            ],
        );
        let func_exp = mk_func(312, vec![t_exported8], vec![t_exported8], Vec::new());

        let mut table = BTreeMap::new();
        table.insert(f_a.clone(), item_a);
        table.insert(f_b.clone(), item_b);
        table.insert(f_exp.clone(), item_exp);

        let mut funcs: BTreeMap<JsName, Result<Func, crate::jir::decline::Decline>> =
            BTreeMap::new();
        funcs.insert(f_a.clone(), Ok(func_a));
        funcs.insert(f_b.clone(), Ok(func_b));
        funcs.insert(f_exp.clone(), Ok(func_exp));

        let live: BTreeSet<JsName> = [f_a.clone(), f_b.clone(), f_exp.clone()]
            .into_iter()
            .collect();
        let opts = speed_opts();
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        let whole_pod = PodFlatPlan::analyze(&table, &funcs, &repr_bodies, &live, &opts);

        let offered_set: BTreeSet<&str> = live.iter().map(JsName::as_str).collect();
        let items_by_id = build_items_by_id(&table);
        let drop_glue_by_ty = build_drop_glue_by_ty(&table);

        let fa = scan_partition_repr_facts(
            &table_with_only_decoded(&table, std::slice::from_ref(&f_a)),
            &[f_a],
            &offered_set,
            &items_by_id,
            &drop_glue_by_ty,
            &opts,
        );
        let fb = scan_partition_repr_facts(
            &table_with_only_decoded(&table, &[f_b.clone(), f_exp.clone()]),
            &[f_b, f_exp],
            &offered_set,
            &items_by_id,
            &drop_glue_by_ty,
            &opts,
        );

        let (_, part_pod) =
            solve_repr_plans_from_partition_facts(&[&fa, &fb], &BTreeSet::new(), &opts);
        assert_eq!(
            part_pod, whole_pod,
            "partition-facts PodFlatPlan must match whole-program PodFlatPlan::analyze"
        );
        let selected: BTreeSet<TypeId> = part_pod.types().collect();
        assert_eq!(
            selected,
            BTreeSet::from([t_inner2, t_outer4, t_bytes8, t_small4_reinterp])
        );

        // Fail-closed check: any opaque item sets `conservative_pod_flat` and clears PodFlatPlan.
        let mut fb_opaque = fb;
        fb_opaque.conservative_pod_flat = true;
        let (_, empty_pod) =
            solve_repr_plans_from_partition_facts(&[&fa, &fb_opaque], &BTreeSet::new(), &opts);
        assert!(empty_pod.is_empty());
    }

    #[test]
    fn wire_round_trip_and_corrupt_rejection() {
        let mut facts = PartitionReprFacts {
            referenced_types: vec![TypeId(1), TypeId(2), TypeId(99)],
            descriptors: vec![
                unit_desc(TypeId(1)),
                int_desc(TypeId(2), false, IntWidth::W32),
            ],
            direct_flags: vec![(TypeId(2), flags_to_bits(TypeEscapeFlags::REPR_C))],
            peeled_direct_flags: vec![(
                TypeId(99),
                flags_to_bits(TypeEscapeFlags::VTABLE_CONCRETE),
            )],
            closure_seeds: vec![(TypeId(2), flags_to_bits(TypeEscapeFlags::EXPORTED))],
            fn_sig_edges: vec![(TypeId(99), vec![TypeId(1), TypeId(2)])],
            cast_pairs: vec![(TypeId(1), TypeId(2))],
            smi_high_bit_structs: vec![TypeId(99)],
            smi_bad_fields: vec![(TypeId(99), 1)],
            deferred_smi_casts: vec![(true, TypeId(1), TypeId(2))],
            deferred_const_aggregates: vec![(TypeId(99), 2)],
            map_entry_options: vec![(TypeId(2), TypeId(99))],
            map_stored_dest_tys: vec![(false, TypeId(99)), (true, TypeId(2))],
            static_path_refs: vec![StaticPathFact {
                target_static: JsName::new("S".to_owned()),
                steps: vec![
                    StaticPathStep::Field("x".to_owned()),
                    StaticPathStep::Index(0),
                ],
            }],
            static_defs: vec![(JsName::new("S".to_owned()), TypeId(99))],
            static_field_names: vec![(TypeId(99), vec![(0, "x".to_owned())])],
            item_signatures: vec![ItemSigFact {
                name_hash: name_hash("foo"),
                is_fn: true,
                args: vec![TypeId(1)],
                result: TypeId(2),
            }],
            deferred_sig_queries: vec![DeferredSigQuery {
                item_name_hash: name_hash("bar"),
                flags_bits: flags_to_bits(TypeEscapeFlags::HOST_BOUNDARY),
            }],
            deferred_opaque_markers: vec![
                DeferredOpaqueMarker::ModuleInitClosure {
                    closure_name_hash: Some(name_hash("init_c")),
                    fallback_types: vec![TypeId(1)],
                    fallback_helper_hashes: vec![name_hash("h1")],
                },
                DeferredOpaqueMarker::ScopedTwoClosures {
                    f_name_hash: name_hash("f_c"),
                    s_name_hash: name_hash("s_c"),
                    fallback_types: vec![TypeId(1), TypeId(2)],
                    fallback_helper_hashes: Vec::new(),
                },
                DeferredOpaqueMarker::SingleTarget {
                    target_name_hash: name_hash("cb"),
                    direct_boundary_types: vec![TypeId(2)],
                    fallback_types: vec![TypeId(1), TypeId(2)],
                    fallback_helper_hashes: vec![name_hash("h2")],
                },
            ],
            conservative_pod_flat: true,
            pod_flat_disqualified: vec![TypeId(99)],
            pod_flat_boundary_seeds: vec![TypeId(2)],
            pod_flat_reinterp_ops: vec![
                (PodReinterpKind::PtrToPtr, TypeId(1), TypeId(2)),
                (PodReinterpKind::SliceView, TypeId(2), TypeId(99)),
            ],
            has_discovered_chunk: true,
            taken_sentinel_names: vec!["$sn".to_owned()],
            enum_key_shapes: vec![(TypeId(2), ENUM_SHAPE_V1_SINGLE_IS_0)],
        };

        let bytes = facts.to_wire_bytes();
        let decoded = PartitionReprFacts::from_wire_bytes(&bytes).expect("valid wire decode");
        assert_eq!(decoded, facts);

        // Trailing bytes must fail closed.
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(PartitionReprFacts::from_wire_bytes(&trailing).is_none());

        // Truncated bytes must fail closed.
        assert!(PartitionReprFacts::from_wire_bytes(&bytes[..bytes.len() / 2]).is_none());

        // Wrong schema version (first varint byte) must fail closed.
        let mut bad_schema = bytes;
        bad_schema[0] = (PARTITION_REPR_FACTS_SCHEMA + 1) as u8;
        assert!(PartitionReprFacts::from_wire_bytes(&bad_schema).is_none());

        // Default empty facts round-trip cleanly too.
        facts = PartitionReprFacts::default();
        assert_eq!(
            PartitionReprFacts::from_wire_bytes(&facts.to_wire_bytes()),
            Some(facts)
        );
    }

    #[test]
    fn narrow_slice_hash_invariance_across_unrelated_partition_edits() {
        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_opt_a = TypeId(3);
        let t_opt_b = TypeId(4);
        let t_opt_opt_b = TypeId(5);
        let t_opt_opt_a = TypeId(6);

        for d in [
            unit_desc(t_unit),
            int_desc(t_u32, false, IntWidth::W32),
            option_desc(
                t_opt_a,
                401,
                t_u32,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            option_desc(
                t_opt_b,
                402,
                t_u32,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            option_desc(
                t_opt_opt_b,
                403,
                t_opt_b,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            option_desc(
                t_opt_opt_a,
                404,
                t_opt_a,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
        ] {
            interns.types.insert(d);
        }
        // Even when Partition A and Partition B SHARE the exact same Arc<Interns>, Partition A's
        // `referenced_types` contains ONLY types reachable from Partition A's bodies!
        let shared = Arc::new(interns);
        let f_a = JsName::new("fn_a".to_owned());
        let f_b = JsName::new("fn_b".to_owned());
        let opts = speed_opts();

        let hash_of = |facts: &PartitionReprFacts, ep: &EnumReprPlan, pp: &PodFlatPlan| {
            let mut h = Hasher128::new();
            hash_partition_repr_slice(&mut h, facts, ep, pp);
            h.finish()
        };

        // Case 1: Partition A uses `t_opt_a` (NullNiche, no sentinel). Partition B uses `t_opt_b`.
        let mut table1 = BTreeMap::new();
        table1.insert(
            f_a.clone(),
            make_fn_item(
                "fn_a",
                410,
                shared.clone(),
                vec![t_opt_a],
                t_unit,
                vec![Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                }],
                vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }],
                false,
            ),
        );
        table1.insert(
            f_b.clone(),
            make_fn_item(
                "fn_b",
                411,
                shared.clone(),
                vec![t_opt_b],
                t_unit,
                vec![Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                }],
                vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }],
                false,
            ),
        );
        let offered: BTreeSet<&str> = [f_a.as_str(), f_b.as_str()].into_iter().collect();
        let ids1 = build_items_by_id(&table1);
        let dg1 = build_drop_glue_by_ty(&table1);
        let fa1 = scan_partition_repr_facts(
            &table1,
            std::slice::from_ref(&f_a),
            &offered,
            &ids1,
            &dg1,
            &opts,
        );
        let fb1 = scan_partition_repr_facts(
            &table1,
            std::slice::from_ref(&f_b),
            &offered,
            &ids1,
            &dg1,
            &opts,
        );
        let (ep1, pp1) =
            solve_repr_plans_from_partition_facts(&[&fa1, &fb1], &BTreeSet::new(), &opts);
        let hash_a1 = hash_of(&fa1, &ep1, &pp1);

        // Mutate Partition B: export `fn_b` (pinning `t_opt_b`) AND introduce `t_opt_opt_b`
        // (allocating global `sentinel_none = Some("$sn")`). Partition A has NO SentinelNiche!
        let mut table2 = table1.clone();
        table2.insert(
            f_b.clone(),
            make_fn_item(
                "fn_b",
                411,
                shared.clone(),
                vec![t_opt_b, t_opt_opt_b],
                t_unit,
                vec![Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                }],
                vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }],
                true,
            ),
        );
        let ids2 = build_items_by_id(&table2);
        let dg2 = build_drop_glue_by_ty(&table2);
        let fb2 = scan_partition_repr_facts(
            &table2,
            std::slice::from_ref(&f_b),
            &offered,
            &ids2,
            &dg2,
            &opts,
        );
        let (ep2, pp2) =
            solve_repr_plans_from_partition_facts(&[&fa1, &fb2], &BTreeSet::new(), &opts);
        assert_ne!(ep1.decisions.get(&t_opt_b), ep2.decisions.get(&t_opt_b));
        let hash_a2 = hash_of(&fa1, &ep2, &pp2);
        assert_eq!(
            hash_a1, hash_a2,
            "unrelated Partition B enum/export changes must NOT alter Partition A's slice hash"
        );

        // Case 2: Now Partition A itself uses `t_opt_opt_a` (SentinelNiche): colliding `$sn` in
        // Partition B shifts `sentinel_none` from `$sn` to `$sn$1` and MUST change Partition A's hash.
        let mut table3 = table1.clone();
        table3.insert(
            f_a.clone(),
            make_fn_item(
                "fn_a",
                410,
                shared,
                vec![t_opt_opt_a],
                t_unit,
                vec![Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                }],
                vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }],
                false,
            ),
        );
        let fa3 = scan_partition_repr_facts(
            &table3,
            std::slice::from_ref(&f_a),
            &offered,
            &ids1,
            &dg1,
            &opts,
        );
        let (ep3, pp3) =
            solve_repr_plans_from_partition_facts(&[&fa3, &fb1], &BTreeSet::new(), &opts);
        assert_eq!(ep3.sentinel_none.as_ref().map(JsName::as_str), Some("$sn"));
        let hash_a3 = hash_of(&fa3, &ep3, &pp3);

        let mut fb_collide = fb1;
        fb_collide.taken_sentinel_names.push("$sn".to_owned());
        let (ep4, pp4) =
            solve_repr_plans_from_partition_facts(&[&fa3, &fb_collide], &BTreeSet::new(), &opts);
        assert_eq!(
            ep4.sentinel_none.as_ref().map(JsName::as_str),
            Some("$sn$1")
        );
        let hash_a4 = hash_of(&fa3, &ep4, &pp4);
        assert_ne!(
            hash_a3, hash_a4,
            "changing sentinel_none name MUST invalidate partitions using SentinelNiche"
        );
    }

    #[test]
    fn apply_enum_plan_to_subset_matches_full_rewrite_and_leaves_others_untouched() {
        let build_interns = || {
            let mut interns = Interns::new();
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_f0 = interns.intern_str("_0");
            let s_wrap = interns.intern_str("Wrap");
            let t_unit = TypeId(1);
            let t_u32 = TypeId(2);
            let t_opt_u32 = TypeId(3);
            let t_ref_opt = TypeId(4);
            let t_wrap = TypeId(5);
            for d in [
                unit_desc(t_unit),
                int_desc(t_u32, false, IntWidth::W32),
                option_desc(
                    t_opt_u32,
                    501,
                    t_u32,
                    s_none,
                    s_some,
                    s_f0,
                    BoundaryKind::Option,
                ),
                ref_desc(t_ref_opt, t_opt_u32, false, PointerForm::Thin),
                struct_desc(
                    t_wrap,
                    502,
                    s_wrap,
                    Vec::new(),
                    vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u32,
                        offset: 0,
                    }],
                    4,
                    AdtMeta::default(),
                ),
            ] {
                interns.types.insert(d);
            }
            Arc::new(interns)
        };

        let t_unit = TypeId(1);
        let t_opt_u32 = TypeId(3);
        let t_ref_opt = TypeId(4);
        let t_wrap = TypeId(5);

        let interns_a = build_interns();
        let interns_b = build_interns();

        let mk_wrap_const_fn = |name: &str, hash: u64, interns: Arc<Interns>| {
            make_fn_item(
                name,
                hash,
                interns,
                vec![t_opt_u32, t_ref_opt],
                t_wrap,
                vec![Local {
                    role: LocalRole::Return,
                    ty: t_wrap,
                }],
                vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: t_wrap,
                            },
                            value: Rvalue::Use(Operand {
                                ty: t_wrap,
                                kind: OperandKind::Constant(Constant::Memory(
                                    ConstTree::Aggregate(vec![ConstTree::Scalar {
                                        bits: 42,
                                        bytes: 4,
                                    }]),
                                )),
                            }),
                        },
                    }],
                    terminator: Terminator::Return,
                }],
                false,
            )
        };

        let f_a1 = JsName::new("fn_a1".to_owned());
        let f_a2 = JsName::new("fn_a2".to_owned());
        let f_b = JsName::new("fn_b".to_owned());
        let mut full_table = BTreeMap::new();
        full_table.insert(
            f_a1.clone(),
            mk_wrap_const_fn("fn_a1", 510, interns_a.clone()),
        );
        full_table.insert(f_a2.clone(), mk_wrap_const_fn("fn_a2", 511, interns_a));
        full_table.insert(f_b.clone(), mk_wrap_const_fn("fn_b", 512, interns_b));

        let mut subset_table = full_table.clone();
        let orig_a1_body = subset_table[&f_a1].jir.body().cloned().unwrap();
        let orig_a2_body = subset_table[&f_a2].jir.body().cloned().unwrap();
        let orig_b_body = subset_table[&f_b].jir.body().cloned().unwrap();

        let reachable = vec![f_a1.clone(), f_a2.clone(), f_b.clone()];
        let opts = speed_opts();
        let full_plan = specialize_table(
            &mut full_table,
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &opts,
        );

        apply_enum_plan_to_subset(
            &mut subset_table,
            &[f_a1.clone(), f_a1.clone()], // duplicate in subset must not double-rewrite
            &full_plan,
        );

        // `fn_a1` matches full rewrite verbatim (both TypeTable and unwrapped ConstTree).
        assert_eq!(
            subset_table[&f_a1]
                .jir
                .interns()
                .unwrap()
                .types
                .enum_repr(t_opt_u32),
            full_table[&f_a1]
                .jir
                .interns()
                .unwrap()
                .types
                .enum_repr(t_opt_u32)
        );
        assert_eq!(
            subset_table[&f_a1]
                .jir
                .interns()
                .unwrap()
                .types
                .pointer_form(t_ref_opt),
            Some(PointerForm::Slot)
        );
        assert_eq!(
            subset_table[&f_a1].jir.body(),
            full_table[&f_a1].jir.body(),
            "subset ConstTree rewrite must match full rewrite"
        );
        assert_ne!(
            subset_table[&f_a1].jir.body(),
            Some(&orig_a1_body),
            "newtype ConstTree::Aggregate must be unwrapped"
        );

        // Untouched items (`fn_a2` sharing original Arc, and `fn_b`) stay completely unmutated.
        assert_eq!(
            subset_table[&f_a2]
                .jir
                .interns()
                .unwrap()
                .types
                .enum_repr(t_opt_u32),
            Some(EnumRepr::Tag { fieldless: false })
        );
        assert_eq!(subset_table[&f_a2].jir.body(), Some(&orig_a2_body));
        assert_eq!(
            subset_table[&f_b]
                .jir
                .interns()
                .unwrap()
                .types
                .enum_repr(t_opt_u32),
            Some(EnumRepr::Tag { fieldless: false })
        );
        assert_eq!(subset_table[&f_b].jir.body(), Some(&orig_b_body));
        assert_eq!(t_unit, TypeId(1));
    }

    #[test]
    fn parallel_whole_program_specialize_matches_partition_facts_over_256_items() {
        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_v0 = interns.intern_str("V0");
        let s_v1 = interns.intern_str("V1");
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_opt = TypeId(3);
        let t_imm = TypeId(4);
        let t_mut = TypeId(5);
        let t_ref_mut = TypeId(6);
        let t_exp = TypeId(7);

        for d in [
            unit_desc(t_unit),
            int_desc(t_u32, false, IntWidth::W32),
            option_desc(
                t_opt,
                601,
                t_u32,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            two_payload_enum_desc(t_imm, 602, s_v0, s_v1, s_f0, t_u32),
            two_payload_enum_desc(t_mut, 603, s_v0, s_v1, s_f0, t_u32),
            ref_desc(t_ref_mut, t_mut, true, PointerForm::Thin),
            option_desc(
                t_exp,
                604,
                t_u32,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
        ] {
            interns.types.insert(d);
        }
        let shared = Arc::new(interns);
        let mut table = BTreeMap::new();
        let mut reachable = Vec::new();
        for idx in 0..320u64 {
            let name = format!("f_{idx:03}");
            let js_name = JsName::new(name.clone());
            let item = if idx == 0 {
                make_fn_item(
                    &name,
                    700 + idx,
                    shared.clone(),
                    vec![t_exp],
                    t_unit,
                    vec![Local {
                        role: LocalRole::Return,
                        ty: t_unit,
                    }],
                    vec![BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Return,
                    }],
                    true,
                )
            } else if idx == 175 {
                make_fn_item(
                    &name,
                    700 + idx,
                    shared.clone(),
                    vec![t_mut],
                    t_unit,
                    vec![
                        Local {
                            role: LocalRole::Return,
                            ty: t_unit,
                        },
                        Local {
                            role: LocalRole::Argument,
                            ty: t_mut,
                        },
                        Local {
                            role: LocalRole::Temporary,
                            ty: t_ref_mut,
                        },
                    ],
                    vec![BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(2),
                                    projection: Vec::new(),
                                    ty: t_ref_mut,
                                },
                                value: Rvalue::Reference {
                                    place: Place {
                                        local: LocalId(1),
                                        projection: Vec::new(),
                                        ty: t_mut,
                                    },
                                    kind: BorrowKind::Mutable,
                                },
                            },
                        }],
                        terminator: Terminator::Return,
                    }],
                    false,
                )
            } else {
                make_fn_item(
                    &name,
                    700 + idx,
                    shared.clone(),
                    vec![t_opt, t_imm],
                    t_unit,
                    vec![Local {
                        role: LocalRole::Return,
                        ty: t_unit,
                    }],
                    vec![BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Return,
                    }],
                    false,
                )
            };
            table.insert(js_name.clone(), item);
            reachable.push(js_name);
        }

        let opts = speed_opts();
        let whole_plan = specialize_table(
            &mut table.clone(),
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &opts,
        );

        let offered_set: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
        let items_by_id = build_items_by_id(&table);
        let drop_glue_by_ty = build_drop_glue_by_ty(&table);
        let chunks: Vec<PartitionReprFacts> = reachable
            .chunks(64)
            .map(|chunk| {
                scan_partition_repr_facts(
                    &table,
                    chunk,
                    &offered_set,
                    &items_by_id,
                    &drop_glue_by_ty,
                    &opts,
                )
            })
            .collect();
        let refs: Vec<&PartitionReprFacts> = chunks.iter().collect();
        let (part_plan, _) = solve_repr_plans_from_partition_facts(&refs, &BTreeSet::new(), &opts);

        assert_eq!(part_plan, whole_plan);
        assert!(part_plan.immutable_int_tag_enums.contains(&t_imm));
        assert!(!part_plan.immutable_int_tag_enums.contains(&t_mut));
        assert!(!part_plan.decisions.contains_key(&t_exp));
    }

    #[test]
    fn cross_partition_opaque_host_closure_resolves_when_sibling_undecoded() {
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_captured_opt = TypeId(3);
        let t_js_arg_opt = TypeId(4);
        let t_closure = TypeId(5);
        let closure_def = DefinitionId {
            crate_id: 1,
            local_hash: 801,
        };

        let build_interns = || {
            let mut interns = Interns::new();
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_f0 = interns.intern_str("_0");
            let s_sec = interns.intern_str("mires.host.callback1");
            for d in [
                unit_desc(t_unit),
                int_desc(t_u32, false, IntWidth::W32),
                option_desc(
                    t_captured_opt,
                    810,
                    t_u32,
                    s_none,
                    s_some,
                    s_f0,
                    BoundaryKind::Option,
                ),
                option_desc(
                    t_js_arg_opt,
                    811,
                    t_u32,
                    s_none,
                    s_some,
                    s_f0,
                    BoundaryKind::Option,
                ),
                TypeDescriptor {
                    id: t_closure,
                    name: None,
                    kind: TypeKind::Closure {
                        def: closure_def,
                        upvars: vec![t_captured_opt],
                        fn_pointer_shim: None,
                    },
                    layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
                    js: base_js(t_closure, true),
                },
            ] {
                interns.types.insert(d);
            }
            (Arc::new(interns), s_sec)
        };

        let (interns_a, s_sec_a) = build_interns();
        let (interns_b, _) = build_interns();

        let f_caller = JsName::new("caller_a".to_owned());
        let f_closure = JsName::new("closure_b".to_owned());
        let closure_item_id = ItemId {
            definition: closure_def,
            instantiation: t_closure.0,
        };

        let caller_item = make_fn_item(
            "caller_a",
            820,
            interns_a,
            vec![t_closure],
            t_unit,
            vec![
                Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: t_closure,
                },
            ],
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 999,
                                },
                                instantiation: 0,
                            },
                            link_name: s_sec_a,
                        }),
                        arguments: vec![Operand {
                            ty: t_closure,
                            kind: OperandKind::Move(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_closure,
                            }),
                        }],
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: t_unit,
                        },
                        target: Some(BlockId(1)),
                        unwind: mires_object::jir::semantic::Unwind::Continue,
                        semantic: CallSemantic::Host(HostPayload::Marker {
                            section: s_sec_a,
                            def: DefinitionId {
                                crate_id: 2,
                                local_hash: 999,
                            },
                            helpers: Vec::new(),
                        }),
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
            false,
        );

        let closure_body = Body::Function(FnBody {
            item: closure_item_id,
            signature: Signature {
                arguments: vec![t_closure, t_js_arg_opt],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: t_unit,
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
        });
        let closure_summary =
            ItemSummary::synthetic_available(f_closure.clone(), Some(closure_item_id))
                .with_kind(ItemKind::Fn);
        let closure_item = LinkItem {
            name: f_closure.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "closure_b".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(
                closure_summary,
                closure_body,
                OriginTable::empty(StrId(0)),
                interns_b,
            ),
        };

        let mut table = BTreeMap::new();
        table.insert(f_caller.clone(), caller_item);
        table.insert(f_closure.clone(), closure_item);

        let reachable = vec![f_caller.clone(), f_closure.clone()];
        let opts = speed_opts();
        let whole_plan = specialize_table(
            &mut table.clone(),
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &opts,
        );

        let offered_set: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
        let items_by_id = build_items_by_id(&table);
        let drop_glue_by_ty = build_drop_glue_by_ty(&table);

        // Scan caller with closure's body STRIPPED (undecoded sibling partition).
        let fa = scan_partition_repr_facts(
            &table_with_only_decoded(&table, std::slice::from_ref(&f_caller)),
            std::slice::from_ref(&f_caller),
            &offered_set,
            &items_by_id,
            &drop_glue_by_ty,
            &opts,
        );
        assert!(
            !fa.deferred_opaque_markers.is_empty(),
            "undecoded cross-partition closure must emit a DeferredOpaqueMarker"
        );
        let fb = scan_partition_repr_facts(
            &table_with_only_decoded(&table, std::slice::from_ref(&f_closure)),
            std::slice::from_ref(&f_closure),
            &offered_set,
            &items_by_id,
            &drop_glue_by_ty,
            &opts,
        );
        let rt_a = PartitionReprFacts::from_wire_bytes(&fa.to_wire_bytes()).unwrap();
        let rt_b = PartitionReprFacts::from_wire_bytes(&fb.to_wire_bytes()).unwrap();
        let (part_plan, _) =
            solve_repr_plans_from_partition_facts(&[&rt_a, &rt_b], &BTreeSet::new(), &opts);

        assert_eq!(part_plan, whole_plan);
        assert_eq!(
            part_plan.decisions.get(&t_captured_opt),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1
            }),
            "opaque host closure's captured enum must stay specialized"
        );
        assert!(
            !part_plan.decisions.contains_key(&t_js_arg_opt),
            "opaque host closure's JS-crossing argument enum must remain pinned"
        );
    }

    #[test]
    fn dead_cgu_descriptors_and_flags_are_pruned_while_preserving_map_entry_options() {
        use mires_object::jir::types::{ExportSchema, NominalAbi};

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_live_opt = TypeId(3);
        let t_map_val_live = TypeId(4);
        let t_opt_map_val_live = TypeId(5);
        let t_host_map_live = TypeId(6);
        let t_map_entry_live = TypeId(7);

        // Dead CGU types from sibling/unreachable items sharing the same `Interns`.
        let t_dead_u16 = TypeId(100);
        let t_dead_opt = TypeId(101);
        let t_dead_repr_c = TypeId(102);
        let t_dead_unsafe_cell = TypeId(103);
        let t_dead_fn_ptr = TypeId(104);
        let t_dead_fn_arg = TypeId(105);
        let t_dead_map_val = TypeId(106);
        let t_dead_opt_map_val = TypeId(107);
        let t_dead_map_entry = TypeId(108);
        let t_dead_export_schema = TypeId(109);
        let t_dead_incomplete = TypeId(110);
        let t_dead_missing_child = TypeId(111);

        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_value = interns.intern_str("value");
        let s_hmap = interns.intern_str("HostMap");
        let s_mentry = interns.intern_str("MapEntry");
        let s_repr_c = interns.intern_str("DeadReprC");
        let s_ucell = interns.intern_str("UnsafeCell");
        let s_exp = interns.intern_str("DeadExportSchema");
        let s_incomp = interns.intern_str("DeadIncomplete");

        let dead_sig = interns.intern_sig(SigDescriptor {
            inputs: vec![t_dead_fn_arg],
            output: t_unit,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });

        for d in [
            unit_desc(t_unit),
            int_desc(t_u32, false, IntWidth::W32),
            option_desc(
                t_live_opt,
                901,
                t_u32,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            int_desc(t_map_val_live, true, IntWidth::W32),
            option_desc(
                t_opt_map_val_live,
                902,
                t_map_val_live,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            struct_desc(
                t_host_map_live,
                903,
                s_hmap,
                vec![t_u32, t_map_val_live],
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: t_u32,
                    offset: 0,
                }],
                4,
                AdtMeta {
                    boundary_kind: BoundaryKind::HostHashMap,
                    ..AdtMeta::default()
                },
            ),
            struct_desc(
                t_map_entry_live,
                904,
                s_mentry,
                vec![t_map_val_live],
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: t_opt_map_val_live,
                    offset: 0,
                }],
                8,
                AdtMeta {
                    boundary: PinnedBoundary::Host,
                    ..AdtMeta::default()
                },
            ),
            // Dead types
            int_desc(t_dead_u16, false, IntWidth::W16),
            option_desc(
                t_dead_opt,
                910,
                t_dead_u16,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            struct_desc(
                t_dead_repr_c,
                911,
                s_repr_c,
                Vec::new(),
                vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: t_dead_u16,
                    offset: 0,
                }],
                2,
                AdtMeta {
                    abi: NominalAbi::C,
                    ..AdtMeta::default()
                },
            ),
            struct_desc(
                t_dead_unsafe_cell,
                912,
                s_ucell,
                vec![t_dead_u16],
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: t_dead_u16,
                    offset: 0,
                }],
                2,
                AdtMeta::default(),
            ),
            int_desc(t_dead_fn_arg, true, IntWidth::W16),
            TypeDescriptor {
                id: t_dead_fn_ptr,
                name: None,
                kind: TypeKind::FnPtr { sig: dead_sig },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: base_js(t_dead_fn_ptr, false),
            },
            int_desc(t_dead_map_val, false, IntWidth::W8),
            option_desc(
                t_dead_opt_map_val,
                913,
                t_dead_map_val,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            struct_desc(
                t_dead_map_entry,
                914,
                s_mentry,
                vec![t_dead_map_val],
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: t_dead_opt_map_val,
                    offset: 0,
                }],
                4,
                AdtMeta {
                    boundary: PinnedBoundary::Host,
                    ..AdtMeta::default()
                },
            ),
            struct_desc(
                t_dead_export_schema,
                915,
                s_exp,
                Vec::new(),
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: t_dead_u16,
                    offset: 0,
                }],
                2,
                AdtMeta::default(),
            ),
            struct_desc(
                t_dead_incomplete,
                916,
                s_incomp,
                Vec::new(),
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: t_dead_missing_child,
                    offset: 0,
                }],
                4,
                AdtMeta::default(),
            ),
        ] {
            interns.types.insert(d);
        }
        interns.intern_export_schema(t_dead_export_schema, ExportSchema::default());
        let shared = Arc::new(interns);

        let f_live = JsName::new("live_fn".to_owned());
        let f_exp = JsName::new("exp_map_fn".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            f_live.clone(),
            make_fn_item(
                "live_fn",
                920,
                shared.clone(),
                vec![t_live_opt],
                t_unit,
                vec![Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                }],
                vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }],
                false,
            ),
        );
        table.insert(
            f_exp.clone(),
            make_fn_item(
                "exp_map_fn",
                921,
                shared,
                vec![t_host_map_live],
                t_unit,
                vec![Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                }],
                vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }],
                true,
            ),
        );

        let offered: BTreeSet<&str> = [f_live.as_str(), f_exp.as_str()].into_iter().collect();
        let ids = build_items_by_id(&table);
        let dg = build_drop_glue_by_ty(&table);
        let opts = speed_opts();

        let facts_live = scan_partition_repr_facts(
            &table,
            std::slice::from_ref(&f_live),
            &offered,
            &ids,
            &dg,
            &opts,
        );
        let live_desc_ids: BTreeSet<TypeId> = facts_live.descriptors.iter().map(|d| d.id).collect();
        assert_eq!(
            live_desc_ids,
            BTreeSet::from([t_unit, t_u32, t_live_opt]),
            "live partition must prune every unrelated CGU descriptor"
        );
        assert!(facts_live.direct_flags.is_empty());
        assert!(facts_live.closure_seeds.is_empty());
        assert!(facts_live.fn_sig_edges.is_empty());
        assert!(facts_live.map_entry_options.is_empty());
        assert!(facts_live.pod_flat_disqualified.is_empty());
        assert!(facts_live.pod_flat_boundary_seeds.is_empty());

        let facts_exp = scan_partition_repr_facts(
            &table,
            std::slice::from_ref(&f_exp),
            &offered,
            &ids,
            &dg,
            &opts,
        );
        let exp_desc_ids: BTreeSet<TypeId> = facts_exp.descriptors.iter().map(|d| d.id).collect();
        assert_eq!(
            exp_desc_ids,
            BTreeSet::from([
                t_unit,
                t_u32,
                t_map_val_live,
                t_opt_map_val_live,
                t_host_map_live,
            ]),
            "MapEntry<V>'s Option<V> must be retained when V is reachable, while dead CGU types stay pruned"
        );
        assert_eq!(
            facts_exp.map_entry_options,
            vec![(t_map_val_live, t_opt_map_val_live)]
        );
        assert!(facts_exp.fn_sig_edges.is_empty());
        assert!(facts_exp.pod_flat_disqualified.is_empty());
        assert!(facts_exp.pod_flat_boundary_seeds.contains(&t_host_map_live));
        assert!(!facts_exp
            .pod_flat_boundary_seeds
            .contains(&t_dead_export_schema));

        // Verify global solve keeps `t_live_opt` specialized and excludes `t_opt_map_val_live`.
        let (plan, _) = solve_repr_plans_from_partition_facts(
            &[&facts_live, &facts_exp],
            &BTreeSet::new(),
            &opts,
        );
        assert_eq!(
            plan.decisions.get(&t_live_opt),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            })
        );
        assert!(!plan.decisions.contains_key(&t_opt_map_val_live));
        assert!(!plan.decisions.contains_key(&t_dead_opt));
    }

    #[test]
    fn sparse_needed_completeness_matches_full_check_and_parallel_merge_is_exact() {
        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_v = interns.intern_str("v");
        let s_ok = interns.intern_str("OkStruct");
        let s_bad = interns.intern_str("BadStruct");
        let s_wrap = interns.intern_str("Wrap");
        let s_pad = interns.intern_str("Pad");

        let t_unit = TypeId(1);
        let t_u8 = TypeId(2);
        let t_u32 = TypeId(3);
        let t_opt = TypeId(4);
        let t_wrap = TypeId(5);
        let t_ok = TypeId(6);
        let t_bad = TypeId(7);
        let t_missing = TypeId(8);

        interns.types.insert(unit_desc(t_unit));
        interns.types.insert(int_desc(t_u8, false, IntWidth::W8));
        interns.types.insert(int_desc(t_u32, false, IntWidth::W32));
        interns.types.insert(option_desc(
            t_opt,
            950,
            t_u32,
            s_none,
            s_some,
            s_f0,
            BoundaryKind::Option,
        ));
        interns.types.insert(struct_desc(
            t_wrap,
            951,
            s_wrap,
            Vec::new(),
            vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: t_u32,
                offset: 0,
            }],
            4,
            AdtMeta::default(),
        ));
        interns.types.insert(struct_desc(
            t_ok,
            952,
            s_ok,
            Vec::new(),
            vec![FieldDescriptor {
                key: FieldKey::Name(s_v),
                ty: t_u8,
                offset: 0,
            }],
            1,
            AdtMeta::default(),
        ));
        interns.types.insert(struct_desc(
            t_bad,
            953,
            s_bad,
            Vec::new(),
            vec![FieldDescriptor {
                key: FieldKey::Name(s_v),
                ty: t_missing,
                offset: 0,
            }],
            4,
            AdtMeta::default(),
        ));
        // Add 32 unrelated descriptors so sparse path (`needed.len() * 4 < descriptors.len()`) triggers.
        for i in 0..32u64 {
            interns.types.insert(struct_desc(
                TypeId(200 + i as u128),
                1000 + i,
                s_pad,
                Vec::new(),
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_v),
                    ty: t_u8,
                    offset: 0,
                }],
                1,
                AdtMeta::default(),
            ));
        }

        let needed = BTreeSet::from([t_u8, t_ok, t_bad, t_missing]);
        let mut full_disq = BTreeSet::new();
        check_local_universe_completeness(&interns, &mut full_disq);
        full_disq.retain(|t| needed.contains(t));
        let mut sparse_disq = BTreeSet::new();
        check_needed_universe_completeness(&interns, &needed, &mut sparse_disq);
        assert_eq!(sparse_disq, full_disq);
        assert!(sparse_disq.contains(&t_bad));
        assert!(!sparse_disq.contains(&t_ok));

        // Exercise >= 16 partitions (parallel chunked merge in `solve_repr_plans_from_partition_facts`)
        // AND > 2 unique `Arc<Interns>` (parallel rewrite in `apply.rs::rewrite_shared_interns_inner`).
        let mut table = BTreeMap::new();
        let mut reachable = Vec::new();
        let mut partitions: Vec<Vec<JsName>> = Vec::new();
        for p in 0..24u64 {
            let p_interns = Arc::new(interns.clone());
            let name = format!("par_part_{p:02}");
            let js_name = JsName::new(name.clone());
            let item = make_fn_item(
                &name,
                2000 + p,
                p_interns,
                vec![t_opt, t_wrap],
                t_unit,
                vec![Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                }],
                vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: t_unit,
                            },
                            value: Rvalue::Use(Operand {
                                ty: t_wrap,
                                kind: OperandKind::Constant(Constant::Memory(
                                    ConstTree::Aggregate(vec![ConstTree::Scalar {
                                        bits: u128::from(p),
                                        bytes: 4,
                                    }]),
                                )),
                            }),
                        },
                    }],
                    terminator: Terminator::Return,
                }],
                false,
            );
            table.insert(js_name.clone(), item);
            reachable.push(js_name.clone());
            partitions.push(vec![js_name]);
        }

        let opts = speed_opts();
        let mut whole_table = table.clone();
        let whole_plan = specialize_table(
            &mut whole_table,
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &opts,
        );

        let offered: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
        let ids = build_items_by_id(&table);
        let dg = build_drop_glue_by_ty(&table);
        let part_facts: Vec<PartitionReprFacts> = partitions
            .iter()
            .map(|p| scan_partition_repr_facts(&table, p, &offered, &ids, &dg, &opts))
            .collect();
        let refs: Vec<&PartitionReprFacts> = part_facts.iter().collect();
        let (merged_plan, _) =
            solve_repr_plans_from_partition_facts(&refs, &BTreeSet::new(), &opts);

        assert_eq!(
            merged_plan.decisions.get(&t_opt),
            whole_plan.decisions.get(&t_opt)
        );
        assert_eq!(
            merged_plan.newtype_erasures.get(&t_wrap),
            whole_plan.newtype_erasures.get(&t_wrap)
        );
        // Verify parallel `rewrite_shared_interns_inner` updated every unique `Interns`.
        let mut subset_table = table.clone();
        apply_enum_plan_to_subset(&mut subset_table, &reachable, &merged_plan);
        for name in &reachable {
            assert_eq!(
                subset_table[name]
                    .jir
                    .interns()
                    .unwrap()
                    .types
                    .enum_repr(t_opt),
                whole_table[name]
                    .jir
                    .interns()
                    .unwrap()
                    .types
                    .enum_repr(t_opt),
            );
            assert_eq!(subset_table[name].jir.body(), whole_table[name].jir.body());
        }
    }

    #[test]
    fn host_box_markers_and_callback_drop_preserve_int_tag_and_fail_closed() {
        use mires_object::jir::semantic::DropGlueLoop;
        use mires_object::jir::types::DropKind;

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_js = TypeId(3);
        let t_handle = TypeId(4);
        let t_box_enum = TypeId(10);
        let t_cap_enum = TypeId(11);
        let t_exp_enum = TypeId(12);
        let t_unoff_box_enum = TypeId(13);
        let t_cb_ok_enum = TypeId(14);
        let t_cb_bad_enum = TypeId(15);
        let t_raw_enum = TypeId(16);
        let t_hostbox_box = TypeId(20);
        let t_hostbox_exp = TypeId(21);
        let t_hostbox_unoff = TypeId(22);
        let t_phantom_exp = TypeId(23);
        let t_ref_box_enum = TypeId(24);
        let t_cl_boxref = TypeId(30);
        let t_cl_cb_ok = TypeId(31);
        let t_cl_cb_bad = TypeId(32);

        let mut interns = Interns::new();
        let s_v0 = interns.intern_str("Alpha");
        let s_v1 = interns.intern_str("Beta");
        let s_f0 = interns.intern_str("_0");
        let s_handle = interns.intern_str("HostHandle");
        let s_phantom = interns.intern_str("PhantomData");
        let s_hostbox = interns.intern_str("HostBox");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_cb1 = interns.intern_str("mires.host.callback1");
        let s_rawtojs = interns.intern_str("mires.host.rawtojs");

        let d_js = int_desc(t_js, false, IntWidth::W32);

        let mut d_handle = struct_desc(
            t_handle,
            900,
            s_handle,
            Vec::new(),
            vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: t_u32,
                offset: 0,
            }],
            4,
            AdtMeta {
                boundary: PinnedBoundary::Host,
                ..AdtMeta::default()
            },
        );
        d_handle.js.is_indirect = false;

        let mk_hostbox = |id: TypeId, def_hash: u64, inner: TypeId, phantom: Option<TypeId>| {
            let mut fields = vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: t_handle,
                offset: 0,
            }];
            if let Some(p) = phantom {
                fields.push(FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: p,
                    offset: 4,
                });
            }
            let mut d = struct_desc(
                id,
                def_hash,
                s_hostbox,
                vec![inner],
                fields,
                4,
                AdtMeta {
                    boundary: PinnedBoundary::Host,
                    boundary_kind: BoundaryKind::HostBox,
                    ..AdtMeta::default()
                },
            );
            d.js.transparent = Some(TransparentField {
                field: 0,
                ty: t_handle,
            });
            d.js.peeled = t_handle;
            d
        };

        let mk_closure = |id: TypeId, def_hash: u64, upvars: Vec<TypeId>, needs_drop: bool| {
            let mut layout = LayoutFacts::sized(8, NonZeroU64::new(4).unwrap());
            if needs_drop {
                layout.drop = DropKind::Structural;
            }
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Closure {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: def_hash,
                    },
                    upvars,
                    fn_pointer_shim: None,
                },
                layout,
                js: base_js(id, true),
            }
        };

        let mut d_unoff_box_enum =
            two_payload_enum_desc(t_unoff_box_enum, 913, s_v0, s_v1, s_f0, t_u32);
        d_unoff_box_enum.layout.drop = DropKind::Own;

        let d_phantom_exp = struct_desc(
            t_phantom_exp,
            923,
            s_phantom,
            vec![t_exp_enum],
            Vec::new(),
            0,
            AdtMeta::default(),
        );

        for d in [
            unit_desc(t_unit),
            int_desc(t_u32, false, IntWidth::W32),
            d_js,
            d_handle,
            two_payload_enum_desc(t_box_enum, 910, s_v0, s_v1, s_f0, t_u32),
            two_payload_enum_desc(t_cap_enum, 911, s_v0, s_v1, s_f0, t_u32),
            two_payload_enum_desc(t_exp_enum, 912, s_v0, s_v1, s_f0, t_u32),
            d_unoff_box_enum,
            two_payload_enum_desc(t_cb_ok_enum, 914, s_v0, s_v1, s_f0, t_u32),
            two_payload_enum_desc(t_cb_bad_enum, 915, s_v0, s_v1, s_f0, t_u32),
            two_payload_enum_desc(t_raw_enum, 916, s_v0, s_v1, s_f0, t_u32),
            d_phantom_exp,
            mk_hostbox(t_hostbox_box, 920, t_box_enum, None),
            mk_hostbox(t_hostbox_exp, 921, t_exp_enum, Some(t_phantom_exp)),
            mk_hostbox(t_hostbox_unoff, 922, t_unoff_box_enum, None),
            ref_desc(t_ref_box_enum, t_box_enum, false, PointerForm::Thin),
            mk_closure(t_cl_boxref, 930, vec![t_cap_enum], false),
            mk_closure(t_cl_cb_ok, 931, vec![t_cb_ok_enum], true),
            mk_closure(t_cl_cb_bad, 932, vec![t_cb_bad_enum], true),
        ] {
            interns.types.insert(d);
        }
        let shared = Arc::new(interns);

        let mk_marker = |idx: u32, section: StrId, args: Vec<TypeId>, dest: TypeId| BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Call(Call {
                callee: Callee::Direct(DirectItemRef {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 990 + u64::from(idx),
                        },
                        instantiation: u128::from(idx),
                    },
                    link_name: section,
                }),
                arguments: args
                    .into_iter()
                    .map(|ty| Operand {
                        ty,
                        kind: OperandKind::Move(Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty,
                        }),
                    })
                    .collect(),
                destination: Place {
                    local: LocalId(0),
                    projection: Vec::new(),
                    ty: dest,
                },
                target: Some(BlockId(idx + 1)),
                unwind: mires_object::jir::semantic::Unwind::Continue,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 990 + u64::from(idx),
                    },
                    helpers: Vec::new(),
                }),
                track_caller: mires_object::jir::origin::CallerLocation::None,
            }),
        };

        let mk_inst_fn = |name: &str,
                          def_hash: u64,
                          inst: u128,
                          args: Vec<TypeId>,
                          result: TypeId,
                          semantic: BodySemantic| {
            let mut item = make_fn_item(
                name,
                def_hash,
                shared.clone(),
                args,
                result,
                vec![Local {
                    role: LocalRole::Return,
                    ty: result,
                }],
                vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }],
                false,
            );
            let id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                instantiation: inst,
            };
            if let Some(summary) = item.jir.summary_mut() {
                summary.key.item = Some(id);
            }
            let body = item.jir.body_mut().unwrap().as_fn_mut().unwrap();
            body.item = id;
            body.semantic = semantic;
            item
        };

        let caller = make_fn_item(
            "caller_hostbox",
            950,
            shared.clone(),
            Vec::new(),
            t_unit,
            vec![Local {
                role: LocalRole::Return,
                ty: t_unit,
            }],
            vec![
                mk_marker(0, s_boxnew, vec![t_box_enum], t_hostbox_box),
                mk_marker(1, s_boxref, vec![t_hostbox_box, t_cl_boxref], t_u32),
                mk_marker(2, s_boxnew, vec![t_unoff_box_enum], t_hostbox_unoff),
                mk_marker(3, s_cb1, vec![t_cl_cb_ok], t_js),
                mk_marker(4, s_cb1, vec![t_cl_cb_bad], t_js),
                mk_marker(5, s_rawtojs, vec![t_raw_enum], t_js),
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
            false,
        );
        let exported_box_fn = make_fn_item(
            "exported_hostbox",
            951,
            shared.clone(),
            vec![t_hostbox_exp],
            t_hostbox_exp,
            vec![Local {
                role: LocalRole::Return,
                ty: t_hostbox_exp,
            }],
            vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }],
            true,
        );

        let all_items = [
            ("caller_hostbox", caller),
            ("exported_hostbox", exported_box_fn),
            (
                "cl_boxref_fn",
                mk_inst_fn(
                    "cl_boxref_fn",
                    930,
                    t_cl_boxref.0,
                    vec![t_cl_boxref, t_ref_box_enum],
                    t_u32,
                    BodySemantic::Ordinary,
                ),
            ),
            (
                "cl_cb_ok_fn",
                mk_inst_fn(
                    "cl_cb_ok_fn",
                    931,
                    t_cl_cb_ok.0,
                    vec![t_cl_cb_ok, t_js],
                    t_js,
                    BodySemantic::Ordinary,
                ),
            ),
            (
                "drop_cb_ok",
                mk_inst_fn(
                    "drop_cb_ok",
                    941,
                    t_cl_cb_ok.0,
                    vec![t_cl_cb_ok],
                    t_unit,
                    BodySemantic::DropGlue {
                        ty: t_cl_cb_ok,
                        loop_bound: DropGlueLoop::General,
                    },
                ),
            ),
            (
                "cl_cb_bad_fn",
                mk_inst_fn(
                    "cl_cb_bad_fn",
                    932,
                    t_cl_cb_bad.0,
                    vec![t_cl_cb_bad, t_js],
                    t_js,
                    BodySemantic::Ordinary,
                ),
            ),
            (
                "drop_cb_bad",
                mk_inst_fn(
                    "drop_cb_bad",
                    942,
                    t_cl_cb_bad.0,
                    vec![t_cl_cb_bad],
                    t_unit,
                    BodySemantic::DropGlue {
                        ty: t_cl_cb_bad,
                        loop_bound: DropGlueLoop::General,
                    },
                ),
            ),
            (
                "drop_unoff_box",
                mk_inst_fn(
                    "drop_unoff_box",
                    943,
                    t_unoff_box_enum.0,
                    vec![t_unoff_box_enum],
                    t_unit,
                    BodySemantic::DropGlue {
                        ty: t_unoff_box_enum,
                        loop_bound: DropGlueLoop::General,
                    },
                ),
            ),
        ];

        let mut table = BTreeMap::new();
        let mut reachable = Vec::new();
        for (name, item) in all_items {
            let js_name = JsName::new(name.to_owned());
            if !matches!(name, "drop_cb_bad" | "drop_unoff_box") {
                reachable.push(js_name.clone());
            }
            table.insert(js_name, item);
        }
        let offered = reachable.clone();
        let offered_set: BTreeSet<&str> = offered.iter().map(JsName::as_str).collect();
        let opts = speed_opts();

        let whole_plan = specialize_table(
            &mut table.clone(),
            &reachable,
            &offered,
            &BTreeSet::new(),
            &opts,
        );
        let ids = build_items_by_id(&table);
        let dg = build_drop_glue_by_ty(&table);
        let facts = scan_partition_repr_facts(&table, &reachable, &offered_set, &ids, &dg, &opts);
        let rt = PartitionReprFacts::from_wire_bytes(&facts.to_wire_bytes()).unwrap();
        let (part_plan, _) = solve_repr_plans_from_partition_facts(&[&rt], &BTreeSet::new(), &opts);

        assert_eq!(part_plan, whole_plan);

        let int_tag = Some(&SpecializedEnumRepr::IntTag { fieldless: false });
        assert_eq!(
            part_plan.decisions.get(&t_box_enum),
            int_tag,
            "HostBox::new boxed enum must retain IntTag"
        );
        assert_eq!(
            part_plan.decisions.get(&t_cap_enum),
            int_tag,
            "HostBox::with_ref_fn closure-captured enum must retain IntTag"
        );
        assert_eq!(
            part_plan.decisions.get(&t_exp_enum),
            int_tag,
            "exported HostBox<T> must not transitively taint T with EXPORTED/HOST_BOUNDARY"
        );
        assert_eq!(
            part_plan.decisions.get(&t_cb_ok_enum),
            int_tag,
            "Callback1 closure with offered drop glue must keep captured enum IntTag"
        );
        assert!(
            !part_plan.decisions.contains_key(&t_unoff_box_enum),
            "HostBox::new with unoffered drop glue must fail closed and pin T"
        );
        assert!(
            !part_plan.decisions.contains_key(&t_cb_bad_enum),
            "Callback1 with unoffered drop glue must fail closed and pin captured enum"
        );
        assert!(
            !part_plan.decisions.contains_key(&t_raw_enum),
            "mires.host.rawtojs must NOT be treated as repr-opaque and must pin its argument"
        );
    }
}
