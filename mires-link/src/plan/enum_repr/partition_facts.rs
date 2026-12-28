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
use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    AggregateKind, Body, BodySemantic, BorrowKind, Call, CallSemantic, Callee, CastKind, ConstTree,
    Constant, DropGlue, GlobalReference, HostPayload, ItemId, Local, Operand, OperandKind, Place,
    Rvalue, Statement, StatementKind, StaticRef, StaticStep, Terminator, TypeId,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FieldDescriptor, FieldIdx, FieldKey, IntWidth, IteratorIdentity,
    NominalAbi, PinnedBoundary, RepresentationCandidate, SpecializedEnumRepr, TypeDescriptor,
    TypeKind, TypeTable,
};
use mires_object::object::ItemKind;
use mires_object::opts::DiscoverChunks;

use crate::analysis::type_escape::{
    body_mentioned_types, descriptor_escape_flags, for_each_child_type, is_js_boundary_item,
    is_root_or_js_boundary_item, transparent_step, visit_reachable_types, ChildTypeMode,
    TypeCycleGuard, TypeEscapeAudit, TypeEscapeFlags,
};
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{JsName, LinkItem};
use crate::opt::pass_config::PassConfig;
use crate::opts::Opts;
use crate::plan::names::find_suffixed;
use crate::plan::pod_flat::{
    check_local_universe_completeness, descriptors_structurally_agree, is_raw_alloc_symbol,
    is_synthesized_opaque, PodFlatElem, PodFlatFieldKind, PodFlatPlan, PodReinterpKind,
};
use crate::plan::smi_fields::{
    is_bad_smi_cast_global, SmiEscapeSink, SmiFuncScanner, SmiScanState,
};
use crate::ptr_key::InternsKey;

use super::analyze::{
    select_enum_reprs_in, select_newtype_erasures_in, single_non_zst_field_local,
};
use super::apply::rewrite_subset_interns;
use super::scan::{
    bits_to_flags, classify_opaque_host_intrinsic, collect_identity_mutated_local_types,
    collect_interns_enum_key_shapes, collect_interns_map_entry_options, compute_local_only_deref,
    flags_to_bits, is_host_opaque_boundary, is_offered_typed_alloc_hook, is_offered_vec_drop_item,
    is_representation_opaque_runtime, nullable_extern_option_inner, reachable_mir_blocks,
    scan_tagged_int_call_intrinsic, scan_tagged_int_cast, scan_tagged_int_ref_place,
    OpaqueHostMarker, RefPlaceMode, TaggedIntScanSink,
};
use super::universe::{apply_newtype_erasures_in, TypeLookup, TypeLookupMut, TypeUniverse};
use super::EnumReprPlan;

/// Wire schema version embedded in [`PartitionReprFacts::to_wire_bytes`].
pub const PARTITION_REPR_FACTS_SCHEMA: u32 = 9;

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
    /// `(owner_ty, field_ty)` field-reborrow edges through dereferenced references (`&(*r).field`)
    /// for backwards `REF_ADDR_OBSERVED` propagation.
    pub ref_field_edges: Vec<(TypeId, TypeId)>,
    /// `(enum_ty, ref_ty)` non-local shared payload borrows (`&((*e as Variant).field)`) checked
    /// against `REF_ADDR_OBSERVED` / boundary flags before selecting `TaggedInt`.
    pub tagged_int_payload_refs: Vec<(TypeId, TypeId)>,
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
    index_of: LookupMap<TypeId, u32>,
    extra: Vec<TypeId>,
    base_len: u32,
}

impl WireTypePool {
    fn from_descriptors(descriptors: &[TypeDescriptor]) -> Self {
        let mut index_of = LookupMap::with_capacity(descriptors.len());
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
        let ref_field_edges: Vec<(u32, u32)> = self
            .ref_field_edges
            .iter()
            .map(|&(o, f)| (pool.intern(o), pool.intern(f)))
            .collect();
        let tagged_int_payload_refs: Vec<(u32, u32)> = self
            .tagged_int_payload_refs
            .iter()
            .map(|&(e, r)| (pool.intern(e), pool.intern(r)))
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
                ref_field_edges,
                tagged_int_payload_refs,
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
                (
                    direct_raw,
                    peeled_direct_raw,
                    closure_raw,
                    fn_sig_raw,
                    cast_raw,
                    map_entry_raw,
                    ref_field_raw,
                    tagged_int_ref_raw,
                ),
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
        let ref_field_edges = try_map_vec(ref_field_raw, |(o, f)| {
            Some((resolver.resolve(o)?, resolver.resolve(f)?))
        })?;
        let tagged_int_payload_refs = try_map_vec(tagged_int_ref_raw, |(e, r)| {
            Some((resolver.resolve(e)?, resolver.resolve(r)?))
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
            ref_field_edges,
            tagged_int_payload_refs,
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
///
/// Prefers body-bearing items so a body-less stub never shadows an offered drop glue, and also
/// indexes locally peeled type IDs when available.
pub fn build_drop_glue_by_ty<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
) -> BTreeMap<TypeId, &'a str> {
    let mut out: BTreeMap<TypeId, &'a str> = BTreeMap::new();
    for item in table.values() {
        let Some(ty) = item
            .jir
            .summary()
            .and_then(|s| s.thin())
            .and_then(|t| t.drop_glue_ty())
            .or_else(|| match item.jir.body()?.semantic() {
                Some(BodySemantic::DropGlue { ty, .. }) => Some(ty),
                _ => None,
            })
        else {
            continue;
        };
        let name = item.name.as_str();
        let has_body = item.jir.has_body();
        let mut insert_one = |key: TypeId| {
            let prev_has_body = out
                .get(&key)
                .and_then(|&prev| table.get(prev))
                .is_some_and(|it| it.jir.has_body());
            if !prev_has_body || has_body {
                out.insert(key, name);
            }
        };
        insert_one(ty);
        if let Some(interns) = item.jir.interns() {
            let peeled = interns.types.peeled(ty);
            if peeled != ty {
                insert_one(peeled);
            }
        }
    }
    out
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
    ResolvedFnDef(Vec<TypeId>, TypeId, &'a Interns),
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
    seen_interns: LookupSet<InternsKey<'a>>,
    interns_list: Vec<&'a Interns>,
    seen_sig_interns: LookupSet<InternsKey<'a>>,
    sig_interns_list: Vec<&'a Interns>,
    ref_visited_by_interns: LookupMap<InternsKey<'a>, LookupSet<TypeId>>,
    referenced_types: BTreeSet<TypeId>,
    descriptors: BTreeMap<TypeId, TypeDescriptor>,
    direct_flags: BTreeMap<TypeId, TypeEscapeFlags>,
    peeled_direct_flags: BTreeMap<TypeId, TypeEscapeFlags>,
    closure_seeds: BTreeMap<TypeId, TypeEscapeFlags>,
    fn_sig_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    cast_pairs: BTreeSet<(TypeId, TypeId)>,
    ref_field_edges: BTreeSet<(TypeId, TypeId)>,
    tagged_int_payload_refs: BTreeSet<(TypeId, TypeId)>,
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

struct MirBodyScanCx<'a, 'b, 'c> {
    item_is_offered: bool,
    is_typed_alloc_hook: bool,
    is_vec_drop: bool,
    locals: &'b [Local],
    local_only_deref: &'b [bool],
    local: &'b TypeTable,
    interns: &'a Interns,
    smi: &'b mut SmiFuncScanner<'c>,
    ref_roots: &'b mut BTreeSet<TypeId>,
}

struct PartitionTaggedIntSink<'a> {
    peeled_direct_flags: &'a mut BTreeMap<TypeId, TypeEscapeFlags>,
    closure_seeds: &'a mut BTreeMap<TypeId, TypeEscapeFlags>,
    ref_field_edges: &'a mut BTreeSet<(TypeId, TypeId)>,
    tagged_int_payload_refs: &'a mut BTreeSet<(TypeId, TypeId)>,
}

impl TaggedIntScanSink for PartitionTaggedIntSink<'_> {
    fn mark_tagged_int_disqualified(&mut self, ty: TypeId) {
        self.peeled_direct_flags
            .entry(ty)
            .or_default()
            .insert(TypeEscapeFlags::TAGGED_INT_DISQUALIFIED);
    }

    fn seed_tagged_int_disqualified_closure(&mut self, ty: TypeId) {
        self.closure_seeds
            .entry(ty)
            .or_default()
            .insert(TypeEscapeFlags::TAGGED_INT_DISQUALIFIED);
    }

    fn seed_ref_addr_observed(&mut self, ty: TypeId) {
        self.closure_seeds
            .entry(ty)
            .or_default()
            .insert(TypeEscapeFlags::REF_ADDR_OBSERVED);
    }

    fn record_ref_field_edge(&mut self, owner: TypeId, field: TypeId) {
        if owner != field {
            self.ref_field_edges.insert((owner, field));
        }
    }

    fn record_tagged_int_payload_ref(&mut self, enum_ty: TypeId, ref_ty: TypeId) {
        self.tagged_int_payload_refs.insert((enum_ty, ref_ty));
    }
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
            seen_interns: LookupSet::new(),
            interns_list: Vec::new(),
            seen_sig_interns: LookupSet::new(),
            sig_interns_list: Vec::new(),
            ref_visited_by_interns: LookupMap::new(),
            referenced_types: BTreeSet::new(),
            descriptors: BTreeMap::new(),
            direct_flags: BTreeMap::new(),
            peeled_direct_flags: BTreeMap::new(),
            closure_seeds: BTreeMap::new(),
            fn_sig_edges: BTreeMap::new(),
            cast_pairs: BTreeSet::new(),
            ref_field_edges: BTreeSet::new(),
            tagged_int_payload_refs: BTreeSet::new(),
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
                    TypeKind::Adt {
                        kind: AdtKind::Opaque,
                        ..
                    }
                    | TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Str
                    | TypeKind::Never
                    | TypeKind::Tuple(_)
                    | TypeKind::Array { .. }
                    | TypeKind::Slice(_)
                    | TypeKind::Reference { .. }
                    | TypeKind::RawPointer { .. }
                    | TypeKind::Pattern(_)
                    | TypeKind::Opaque
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Closure { .. }
                    | TypeKind::Coroutine(_)
                    | TypeKind::CoroutineClosure { .. }
                    | TypeKind::Foreign(_) => return true,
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
        if mires_marker_abi::export::decode_linkage_chunk_meta(item.linkage.chunk())
            .chunk
            .is_some()
        {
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

        if super::scan::is_compiler_codec_only_item(item, body, item_is_offered) {
            self.seed_signature_closure(body, TypeEscapeFlags::EXPORTED, interns);
            return;
        }
        if super::scan::is_marshaled_js_export_out_item(item, body, item_is_offered) {
            self.seed_signature_closure(body, TypeEscapeFlags::EXPORTED, interns);
            if let Some(fn_body) = body.as_fn() {
                let mut unmarshaled = Vec::new();
                super::scan::collect_unmarshaled_boundary_roots(
                    fn_body.signature.arguments[0],
                    true,
                    local,
                    &mut unmarshaled,
                );
                for ty in unmarshaled {
                    self.seed_closure(ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
                }
            }
            return;
        }
        if super::scan::is_marshaled_js_export_item(item, body, item_is_offered) {
            self.seed_signature_closure(body, TypeEscapeFlags::EXPORTED, interns);
            if let Some(fn_body) = body.as_fn() {
                for ty in super::scan::collect_unmarshaled_js_export_roots(fn_body, local) {
                    self.seed_closure(ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
                }
            }
        } else if is_js_boundary_item(item) {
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
            for ty in collect_identity_mutated_local_types(fn_body) {
                self.seed_closure(ty, TypeEscapeFlags::MUTATED, interns);
            }
            let locals = &fn_body.locals;
            let blocks = &fn_body.blocks;
            let is_typed_alloc_hook = is_offered_typed_alloc_hook(item, item_is_offered);
            let is_vec_drop = is_offered_vec_drop_item(item, item_is_offered);
            let local_only_deref = compute_local_only_deref(fn_body);
            let mut smi_fn = smi.for_function(local, locals.as_slice());
            let mut scan_cx = MirBodyScanCx {
                item_is_offered,
                is_typed_alloc_hook,
                is_vec_drop,
                locals: locals.as_slice(),
                local_only_deref: &local_only_deref,
                local,
                interns,
                smi: &mut smi_fn,
                ref_roots: &mut ref_roots,
            };
            for (block_id, block) in blocks.iter_enumerated() {
                if !reachable_blocks.contains(&block_id) {
                    continue;
                }
                for stmt in &block.statements {
                    self.scan_stmt(stmt, &mut scan_cx);
                }
                self.scan_terminator(&block.terminator, &mut scan_cx);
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
        clippy::too_many_lines,
        reason = "single-pass MIR statement scanner for enum, newtype, TaggedInt, SMI, and POD partition facts"
    )]
    fn scan_stmt(&mut self, stmt: &Statement, cx: &mut MirBodyScanCx<'a, '_, '_>) {
        let item_is_offered = cx.item_is_offered;
        let is_typed_alloc_hook = cx.is_typed_alloc_hook;
        let is_vec_drop = cx.is_vec_drop;
        let locals = cx.locals;
        let local_only_deref = cx.local_only_deref;
        let local = cx.local;
        let interns = cx.interns;
        let smi: &mut SmiFuncScanner<'_> = cx.smi;
        let ref_roots: &mut BTreeSet<TypeId> = cx.ref_roots;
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
                            CastKind::Transmute
                                | CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::PointerWithExposedProvenance
                        ) {
                            self.seed_closure(op.ty, TypeEscapeFlags::MUTATED, interns);
                            self.seed_closure(*result, TypeEscapeFlags::MUTATED, interns);
                        }
                        {
                            self.record_sig_edges(interns);
                            let mut ti_sink = PartitionTaggedIntSink {
                                peeled_direct_flags: &mut self.peeled_direct_flags,
                                closure_seeds: &mut self.closure_seeds,
                                ref_field_edges: &mut self.ref_field_edges,
                                tagged_int_payload_refs: &mut self.tagged_int_payload_refs,
                            };
                            scan_tagged_int_cast(
                                *kind,
                                op.ty,
                                *result,
                                is_typed_alloc_hook,
                                local,
                                &self.empty_global,
                                &mut ti_sink,
                            );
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
                                CastKind::PointerExposeProvenance
                                | CastKind::PointerWithExposedProvenance
                                | CastKind::IntToInt
                                | CastKind::FloatToInt
                                | CastKind::FloatToFloat
                                | CastKind::IntToFloat
                                | CastKind::FnPtrToPtr
                                | CastKind::Subtype
                                | CastKind::DynUpcast { .. } => PodReinterpKind::CustomDstOnly,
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
                                        ) || d.js.unsized_tail().is_some()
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
                        let is_shared = matches!(
                            kind,
                            BorrowKind::Shared | BorrowKind::FakeShallow | BorrowKind::FakeDeep
                        );
                        if !is_shared {
                            self.mark_place_mutated(ref_place, locals, interns);
                        }
                        let mut sink = PartitionSmiSink {
                            direct_flags: &mut self.direct_flags,
                            closure_seeds: &mut self.closure_seeds,
                            deferred_smi_casts: &mut self.deferred_smi_casts,
                        };
                        smi.record_ref_place(ref_place, &self.empty_global, &mut sink);
                        self.record_sig_edges(interns);
                        let mut ti_sink = PartitionTaggedIntSink {
                            peeled_direct_flags: &mut self.peeled_direct_flags,
                            closure_seeds: &mut self.closure_seeds,
                            ref_field_edges: &mut self.ref_field_edges,
                            tagged_int_payload_refs: &mut self.tagged_int_payload_refs,
                        };
                        scan_tagged_int_ref_place(
                            place,
                            ref_place,
                            if is_shared {
                                RefPlaceMode::SharedRef
                            } else {
                                RefPlaceMode::MutRef
                            },
                            false,
                            local_only_deref,
                            locals,
                            local,
                            &self.empty_global,
                            &mut ti_sink,
                        );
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
                        self.record_sig_edges(interns);
                        let mut ti_sink = PartitionTaggedIntSink {
                            peeled_direct_flags: &mut self.peeled_direct_flags,
                            closure_seeds: &mut self.closure_seeds,
                            ref_field_edges: &mut self.ref_field_edges,
                            tagged_int_payload_refs: &mut self.tagged_int_payload_refs,
                        };
                        scan_tagged_int_ref_place(
                            place,
                            ref_place,
                            if *mutable {
                                RefPlaceMode::MutRef
                            } else {
                                RefPlaceMode::SharedRef
                            },
                            false,
                            local_only_deref,
                            locals,
                            local,
                            &self.empty_global,
                            &mut ti_sink,
                        );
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
                        self.record_sig_edges(interns);
                        let mut ti_sink = PartitionTaggedIntSink {
                            peeled_direct_flags: &mut self.peeled_direct_flags,
                            closure_seeds: &mut self.closure_seeds,
                            ref_field_edges: &mut self.ref_field_edges,
                            tagged_int_payload_refs: &mut self.tagged_int_payload_refs,
                        };
                        scan_tagged_int_ref_place(
                            place,
                            ref_place,
                            RefPlaceMode::RawPointer,
                            is_vec_drop,
                            local_only_deref,
                            locals,
                            local,
                            &self.empty_global,
                            &mut ti_sink,
                        );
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

    fn scan_terminator(&mut self, term: &Terminator, cx: &mut MirBodyScanCx<'a, '_, '_>) {
        let item_is_offered = cx.item_is_offered;
        let locals = cx.locals;
        let local = cx.local;
        let interns = cx.interns;
        let smi: &mut SmiFuncScanner<'_> = cx.smi;
        let ref_roots: &mut BTreeSet<TypeId> = cx.ref_roots;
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
            Terminator::Drop {
                glue: DropGlue::None | DropGlue::Dynamic,
                ..
            }
            | Terminator::Goto(_)
            | Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => {}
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

        if let Callee::Intrinsic { name, types, .. } = &call.callee {
            if matches!(
                interns.str(*name),
                Some("transmute" | "transmute_unchecked")
            ) {
                for &ty in types {
                    self.seed_closure(ty, TypeEscapeFlags::MUTATED, interns);
                }
                for arg in &call.arguments {
                    self.seed_closure(arg.ty, TypeEscapeFlags::MUTATED, interns);
                }
                self.seed_closure(call.destination.ty, TypeEscapeFlags::MUTATED, interns);
            }
        }
        {
            self.record_sig_edges(interns);
            let mut ti_sink = PartitionTaggedIntSink {
                peeled_direct_flags: &mut self.peeled_direct_flags,
                closure_seeds: &mut self.closure_seeds,
                ref_field_edges: &mut self.ref_field_edges,
                tagged_int_payload_refs: &mut self.tagged_int_payload_refs,
            };
            scan_tagged_int_call_intrinsic(call, local, &self.empty_global, interns, &mut ti_sink);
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

        let is_internal_foreign = if let Callee::Foreign { symbol, .. } = &call.callee {
            interns.str(*symbol).is_some_and(|sym| {
                self.table.get(sym).is_some_and(|target| {
                    target.kind == ItemKind::Alloc
                        || (target.kind == ItemKind::Fn
                            && self.is_offered(sym)
                            && !target.linkage.is_exported()
                            && target.dts.is_none())
                })
            })
        } else {
            false
        };

        let is_host_boundary = matches!(call.semantic, CallSemantic::Host(_))
            || (matches!(call.callee, Callee::Foreign { .. }) && !is_internal_foreign)
            || (matches!(call.callee, Callee::Runtime { .. })
                && !is_representation_opaque_runtime(&call.callee, interns));

        let is_non_offered_direct = if let Callee::Direct(target) = &call.callee {
            let target_name = self
                .item_name_by_id(&target.item)
                .or_else(|| interns.str(target.link_name));
            !target_name.is_some_and(|n| {
                self.is_offered(n) || self.table.get(n).is_some_and(|t| t.kind == ItemKind::Alloc)
            })
        } else {
            false
        };

        if is_host_boundary {
            for arg in &call.arguments {
                self.seed_closure(arg.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
            }
            if item_is_offered {
                if let Some(inner) = nullable_extern_option_inner(
                    host_payload,
                    call.destination.ty,
                    local,
                    &self.empty_global,
                    interns,
                ) {
                    self.record_sig_edges(interns);
                    self.mark_peeled_direct(call.destination.ty, TypeEscapeFlags::EXPORTED);
                    self.seed_closure(inner, TypeEscapeFlags::HOST_BOUNDARY, interns);
                } else {
                    self.seed_closure(call.destination.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
                }
            } else {
                self.seed_closure(call.destination.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
            }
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
        interns: &'a Interns,
        check_drop: bool,
    ) -> LocalClosureLookup<'a> {
        let (callable_peeled, complete) = peel_local_complete(ty, local);
        if !complete {
            return LocalClosureLookup::Rejected;
        }
        let Some(callable_desc) = local.get(callable_peeled) else {
            return LocalClosureLookup::Rejected;
        };
        match &callable_desc.kind {
            TypeKind::Closure { def, .. } => {
                let closure_item_id = ItemId {
                    definition: *def,
                    instantiation: callable_peeled.0,
                };
                let Some(closure_name) = self.item_name_by_id(&closure_item_id) else {
                    return LocalClosureLookup::Rejected;
                };
                if !self.is_offered(closure_name) {
                    return LocalClosureLookup::Rejected;
                }
                if check_drop && callable_desc.layout.needs_drop() {
                    let Some(glue_name) = self.drop_glue_name_for(ty, callable_peeled) else {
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
            TypeKind::FnDef { def, sig, instance } => {
                let item_id = instance.map(|direct| direct.item).unwrap_or(ItemId {
                    definition: *def,
                    instantiation: callable_peeled.0,
                });
                let Some(target_name) = self.item_name_by_id(&item_id).or_else(|| {
                    let TypeKind::FnDef {
                        instance: Some(direct),
                        ..
                    } = &callable_desc.kind
                    else {
                        return None;
                    };
                    interns.str(direct.link_name)
                }) else {
                    return LocalClosureLookup::Rejected;
                };
                if !self.is_offered(target_name) {
                    return LocalClosureLookup::Rejected;
                }
                if let Some(target_item) = self.table.get(target_name) {
                    if let (Some(fn_body), Some(fn_interns)) = (
                        target_item.jir.body().and_then(Body::as_fn),
                        target_item.jir.interns(),
                    ) {
                        return LocalClosureLookup::ResolvedFnDef(
                            fn_body.signature.arguments.clone(),
                            fn_body.signature.result,
                            fn_interns,
                        );
                    }
                }
                let Some(fn_sig) = interns.sig(*sig) else {
                    return LocalClosureLookup::Rejected;
                };
                LocalClosureLookup::ResolvedFnDef(fn_sig.inputs.clone(), fn_sig.output, interns)
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => LocalClosureLookup::Rejected,
        }
    }

    fn handle_module_init_marker(
        &mut self,
        call: &Call,
        local: &TypeTable,
        interns: &'a Interns,
    ) -> bool {
        let fallback_types = || {
            let mut tys: Vec<TypeId> = call.arguments.iter().map(|a| a.ty).collect();
            tys.push(call.destination.ty);
            tys
        };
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
        match &desc.kind {
            TypeKind::Closure { upvars, .. } => {
                let all_zst = upvars
                    .iter()
                    .all(|&u| local.get(u).is_some_and(|d| d.layout.is_zst()));
                if !all_zst {
                    return false;
                }
                match self.lookup_offered_closure(ty, local, interns, false) {
                    LocalClosureLookup::Resolved(_, _)
                    | LocalClosureLookup::ResolvedFnDef(_, _, _) => true,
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
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => false,
        }
    }

    fn handle_host_box_new(&self, val_ty: TypeId, local: &TypeTable) -> bool {
        let (val_peeled, complete) = peel_local_complete(val_ty, local);
        if !complete {
            return false;
        }
        let Some(val_desc) = local.get(val_ty).or_else(|| local.get(val_peeled)) else {
            return false;
        };
        let peeled_needs_drop = local.get(val_peeled).is_some_and(|d| d.layout.needs_drop());
        if val_desc.layout.needs_drop() || peeled_needs_drop {
            let Some(glue_name) = self
                .drop_glue_by_ty
                .get(&val_ty)
                .or_else(|| self.drop_glue_by_ty.get(&val_peeled))
                .map(Borrow::borrow)
            else {
                return false;
            };
            if !self.is_offered(glue_name) {
                return false;
            }
        }
        true
    }

    fn handle_host_box_borrow(
        &mut self,
        call: &Call,
        local: &TypeTable,
        interns: &'a Interns,
    ) -> bool {
        let f_ty = call.arguments[1].ty;
        let (peeled, complete) = peel_local_complete(f_ty, local);
        if !complete {
            return false;
        }
        let Some(desc) = local.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Closure { .. } => {
                match self.lookup_offered_closure(f_ty, local, interns, false) {
                    LocalClosureLookup::Resolved(_, _)
                    | LocalClosureLookup::ResolvedFnDef(_, _, _) => true,
                    LocalClosureLookup::Deferred(h) => {
                        let mut fallback_types: Vec<TypeId> =
                            call.arguments.iter().map(|a| a.ty).collect();
                        fallback_types.push(call.destination.ty);
                        self.deferred_opaque_markers.insert(
                            DeferredOpaqueMarker::ModuleInitClosure {
                                closure_name_hash: Some(h),
                                fallback_types,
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
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => false,
        }
    }

    fn handle_host_box_val(&self, call: &Call, interns: &Interns) -> bool {
        if let Callee::Direct(target) = &call.callee {
            let target_name = self
                .item_name_by_id(&target.item)
                .or_else(|| interns.str(target.link_name));
            if target_name
                .is_some_and(|name| self.table.contains_key(name) && !self.is_offered(name))
            {
                return false;
            }
        }
        true
    }

    fn handle_host_try_marker(
        &mut self,
        call: &Call,
        local: &TypeTable,
        interns: &'a Interns,
    ) -> bool {
        match self.lookup_offered_closure(call.arguments[0].ty, local, interns, true) {
            LocalClosureLookup::Resolved(_, _) | LocalClosureLookup::ResolvedFnDef(_, _, _) => {
                self.mark_peeled_direct(call.destination.ty, TypeEscapeFlags::HOST_BOUNDARY);
                true
            }
            LocalClosureLookup::Deferred(h) => {
                self.mark_peeled_direct(call.destination.ty, TypeEscapeFlags::HOST_BOUNDARY);
                let mut fallback_types: Vec<TypeId> = call.arguments.iter().map(|a| a.ty).collect();
                fallback_types.push(call.destination.ty);
                self.deferred_opaque_markers
                    .insert(DeferredOpaqueMarker::ModuleInitClosure {
                        closure_name_hash: Some(h),
                        fallback_types,
                        fallback_helper_hashes: self.collect_host_helper_hashes(call),
                    });
                true
            }
            LocalClosureLookup::Rejected => false,
        }
    }

    fn handle_single_closure_marker(
        &mut self,
        call: &Call,
        closure_idx: usize,
        check_drop: bool,
        local: &TypeTable,
        interns: &'a Interns,
    ) -> bool {
        match self.lookup_offered_closure(
            call.arguments[closure_idx].ty,
            local,
            interns,
            check_drop,
        ) {
            LocalClosureLookup::Resolved(c_body, c_interns) => {
                for (i, arg) in call.arguments.iter().enumerate() {
                    if i != closure_idx {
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
            LocalClosureLookup::ResolvedFnDef(c_args, c_res, c_interns) => {
                for (i, arg) in call.arguments.iter().enumerate() {
                    if i != closure_idx {
                        self.seed_closure(arg.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
                    }
                }
                self.seed_closure(call.destination.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
                for inp in c_args {
                    self.seed_closure(inp, TypeEscapeFlags::HOST_BOUNDARY, c_interns);
                }
                self.seed_closure(c_res, TypeEscapeFlags::HOST_BOUNDARY, c_interns);
                true
            }
            LocalClosureLookup::Deferred(target_name_hash) => {
                let mut direct_boundary_types = Vec::new();
                for (i, arg) in call.arguments.iter().enumerate() {
                    if i != closure_idx {
                        direct_boundary_types.push(arg.ty);
                    }
                }
                direct_boundary_types.push(call.destination.ty);
                let mut fallback_types: Vec<TypeId> = call.arguments.iter().map(|a| a.ty).collect();
                fallback_types.push(call.destination.ty);
                self.deferred_opaque_markers
                    .insert(DeferredOpaqueMarker::SingleTarget {
                        target_name_hash,
                        direct_boundary_types,
                        fallback_types,
                        fallback_helper_hashes: self.collect_host_helper_hashes(call),
                    });
                true
            }
            LocalClosureLookup::Rejected => false,
        }
    }

    fn handle_opaque_host_marker(
        &mut self,
        intrinsic: HostIntrinsic,
        call: &Call,
        local: &TypeTable,
        interns: &'a Interns,
    ) -> bool {
        let Some(marker) = classify_opaque_host_intrinsic(intrinsic) else {
            return false;
        };
        match marker {
            OpaqueHostMarker::ModuleInit => {
                call.arguments.len() == 1 && self.handle_module_init_marker(call, local, interns)
            }
            OpaqueHostMarker::ImportChunk => {
                if call.arguments.len() != 1 {
                    return false;
                }
                self.seed_closure(
                    call.arguments[0].ty,
                    TypeEscapeFlags::HOST_BOUNDARY,
                    interns,
                );
                self.seed_closure(call.destination.ty, TypeEscapeFlags::HOST_BOUNDARY, interns);
                true
            }
            OpaqueHostMarker::BoxNew => {
                matches!(call.arguments.len(), 1 | 2)
                    && self.handle_host_box_new(call.arguments[0].ty, local)
            }
            OpaqueHostMarker::BoxBorrow => {
                call.arguments.len() == 2 && self.handle_host_box_borrow(call, local, interns)
            }
            OpaqueHostMarker::BoxVal => {
                call.arguments.len() == 1 && self.handle_host_box_val(call, interns)
            }
            OpaqueHostMarker::BoxUnary => call.arguments.len() == 1,
            OpaqueHostMarker::OpaqueCarrier => call.arguments.len() == 1,
            OpaqueHostMarker::HostTry => {
                call.arguments.len() == 1 && self.handle_host_try_marker(call, local, interns)
            }
            OpaqueHostMarker::CallbackScoped => {
                call.arguments.len() == 2
                    && self.handle_scoped_two_closure_marker(call, local, interns)
            }
            OpaqueHostMarker::SingleClosure {
                closure_idx,
                expected_args,
                check_drop,
            } => {
                call.arguments.len() == expected_args
                    && self.handle_single_closure_marker(
                        call,
                        closure_idx,
                        check_drop,
                        local,
                        interns,
                    )
            }
            OpaqueHostMarker::AsyncDriver { is_promise } => {
                self.handle_async_driver_marker(is_promise, call, local, interns)
            }
        }
    }

    fn handle_scoped_two_closure_marker(
        &mut self,
        call: &Call,
        local: &TypeTable,
        interns: &'a Interns,
    ) -> bool {
        let f_res = self.lookup_offered_closure(call.arguments[0].ty, local, interns, false);
        let s_res = self.lookup_offered_closure(call.arguments[1].ty, local, interns, false);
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
            (
                LocalClosureLookup::ResolvedFnDef(f_args, f_ret, f_interns),
                LocalClosureLookup::Resolved(s_body, s_interns),
            ) => {
                for inp in f_args {
                    self.seed_closure(inp, TypeEscapeFlags::HOST_BOUNDARY, f_interns);
                }
                self.seed_closure(f_ret, TypeEscapeFlags::HOST_BOUNDARY, f_interns);
                for &inp in s_body.signature.arguments.iter().skip(1) {
                    self.seed_closure(inp, TypeEscapeFlags::HOST_BOUNDARY, s_interns);
                }
                true
            }
            (
                LocalClosureLookup::Resolved(f_body, f_interns),
                LocalClosureLookup::ResolvedFnDef(s_args, _, s_interns),
            ) => {
                for &inp in f_body.signature.arguments.iter().skip(1) {
                    self.seed_closure(inp, TypeEscapeFlags::HOST_BOUNDARY, f_interns);
                }
                self.seed_closure(
                    f_body.signature.result,
                    TypeEscapeFlags::HOST_BOUNDARY,
                    f_interns,
                );
                for inp in s_args {
                    self.seed_closure(inp, TypeEscapeFlags::HOST_BOUNDARY, s_interns);
                }
                true
            }
            (
                LocalClosureLookup::ResolvedFnDef(f_args, f_ret, f_interns),
                LocalClosureLookup::ResolvedFnDef(s_args, _, s_interns),
            ) => {
                for inp in f_args {
                    self.seed_closure(inp, TypeEscapeFlags::HOST_BOUNDARY, f_interns);
                }
                self.seed_closure(f_ret, TypeEscapeFlags::HOST_BOUNDARY, f_interns);
                for inp in s_args {
                    self.seed_closure(inp, TypeEscapeFlags::HOST_BOUNDARY, s_interns);
                }
                true
            }
            (
                LocalClosureLookup::Deferred(f_hash),
                LocalClosureLookup::ResolvedFnDef(s_args, _, s_interns),
            ) => {
                for inp in s_args {
                    self.seed_closure(inp, TypeEscapeFlags::HOST_BOUNDARY, s_interns);
                }
                let mut fallback_types: Vec<TypeId> = call.arguments.iter().map(|a| a.ty).collect();
                fallback_types.push(call.destination.ty);
                self.deferred_opaque_markers
                    .insert(DeferredOpaqueMarker::SingleTarget {
                        target_name_hash: f_hash,
                        direct_boundary_types: Vec::new(),
                        fallback_types,
                        fallback_helper_hashes: self.collect_host_helper_hashes(call),
                    });
                true
            }
            (LocalClosureLookup::Rejected, _)
            | (_, LocalClosureLookup::Rejected)
            | (LocalClosureLookup::ResolvedFnDef(_, _, _), LocalClosureLookup::Deferred(_)) => {
                false
            }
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
                        LocalClosureLookup::ResolvedFnDef(_, _, _)
                        | LocalClosureLookup::Rejected => None,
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
        is_promise: bool,
        call: &Call,
        local: &TypeTable,
        interns: &'a Interns,
    ) -> bool {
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
            Constant::Pointer {
                target: GlobalReference::Type(_),
                ..
            }
            | Constant::ZeroSized
            | Constant::Scalar { .. }
            | Constant::String(_) => {}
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
                        TypeKind::Bool
                        | TypeKind::Char
                        | TypeKind::Integer { .. }
                        | TypeKind::Float(_)
                        | TypeKind::Str
                        | TypeKind::Never
                        | TypeKind::Tuple(_)
                        | TypeKind::Adt { .. }
                        | TypeKind::Pattern(_)
                        | TypeKind::Opaque
                        | TypeKind::FnDef { .. }
                        | TypeKind::FnPtr { .. }
                        | TypeKind::Dynamic { .. }
                        | TypeKind::Closure { .. }
                        | TypeKind::Coroutine(_)
                        | TypeKind::CoroutineClosure { .. }
                        | TypeKind::Foreign(_) => None,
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
                        if let Some(v) = variants.get(*variant) {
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
        let matching_struct_fields = if let TypeKind::Adt {
            kind: AdtKind::Struct {
                fields: sfields, ..
            },
            ..
        } = &desc.kind
        {
            (fields.len() == sfields.len()).then_some(sfields)
        } else {
            None
        };
        if let Some(sfields) = matching_struct_fields {
            match single_non_zst_field_local(sfields, local) {
                Some(Some(_)) => {}
                Some(None) => self.mark_peeled_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED),
                None => {
                    self.deferred_const_aggregates
                        .insert((ty, fields.len() as u32));
                }
            }
        } else {
            self.mark_peeled_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED);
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
            TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Foreign(_) => {}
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
        for &(owner, field) in &self.ref_field_edges {
            worklist.push(owner);
            worklist.push(field);
        }
        for &(enum_ty, ref_ty) in &self.tagged_int_payload_refs {
            worklist.push(enum_ty);
            worklist.push(ref_ty);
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

        let mut map_entry_by_val: LookupMap<TypeId, Vec<TypeId>> = LookupMap::new();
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
            let mut visited_sig: LookupSet<TypeId> = LookupSet::new();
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
            ref_field_edges: self.ref_field_edges.into_iter().collect(),
            tagged_int_payload_refs: self.tagged_int_payload_refs.into_iter().collect(),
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
            TypeKind::Tuple(elems) => {
                if !elems.is_empty() && desc.js.positional_fields().len() == elems.len() {
                    Some(desc.js.positional_fields())
                } else {
                    None
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => None,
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

    let mut complete: LookupMap<TypeId, bool> = LookupMap::with_capacity(needed.len());
    let mut visiting: LookupSet<TypeId> = LookupSet::new();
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
                                    TypeKind::Adt {
                                        kind:
                                            AdtKind::Enum { .. }
                                            | AdtKind::Union { .. }
                                            | AdtKind::Opaque,
                                        ..
                                    }
                                    | TypeKind::Bool
                                    | TypeKind::Char
                                    | TypeKind::Integer { .. }
                                    | TypeKind::Float(_)
                                    | TypeKind::Str
                                    | TypeKind::Never
                                    | TypeKind::Slice(_)
                                    | TypeKind::Reference { .. }
                                    | TypeKind::RawPointer { .. }
                                    | TypeKind::Pattern(_)
                                    | TypeKind::Opaque
                                    | TypeKind::FnDef { .. }
                                    | TypeKind::FnPtr { .. }
                                    | TypeKind::Dynamic { .. }
                                    | TypeKind::Closure { .. }
                                    | TypeKind::Coroutine(_)
                                    | TypeKind::CoroutineClosure { .. }
                                    | TypeKind::Foreign(_) => true,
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
const BIT_TAGGED_INT_DISQUALIFIED: u16 = 1 << 11;
const BIT_REF_ADDR_OBSERVED: u16 = 1 << 12;
const BITS_ALL_VALID: u16 = (1 << 13) - 1;
const BITS_ENUM_PINNED: u16 = BIT_EXPORTED | BIT_HOST_BOUNDARY | BIT_REPR_C | BIT_UNLOWERED_REF;
const BITS_BOUNDARY_WALK: u16 = BIT_EXPORTED | BIT_HOST_BOUNDARY | BIT_UNLOWERED_REF;
const BITS_SMI_DISQUALIFIED: u16 = BITS_ENUM_PINNED | BIT_STATIC_INIT | BIT_TRANSMUTED;
const BITS_REF_ADDR_BAD: u16 =
    BIT_REF_ADDR_OBSERVED | BIT_EXPORTED | BIT_HOST_BOUNDARY | BIT_UNLOWERED_REF;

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
    debug_assert_eq!(
        u32::from(BIT_TAGGED_INT_DISQUALIFIED),
        flags_to_bits(TypeEscapeFlags::TAGGED_INT_DISQUALIFIED)
    );
    debug_assert_eq!(
        u32::from(BIT_REF_ADDR_OBSERVED),
        flags_to_bits(TypeEscapeFlags::REF_ADDR_OBSERVED)
    );
}

/// Dense `u32`-indexed global type descriptor graph backed by `Cow<'a, TypeDescriptor>` so
/// non-mutated descriptors are never cloned and every type lookup is O(1) without B-tree hops.
struct DenseTypeGraph<'a> {
    ids: Vec<TypeId>,
    descs: Vec<Cow<'a, TypeDescriptor>>,
    id_to_idx: LookupMap<TypeId, u32>,
}

impl<'a> DenseTypeGraph<'a> {
    fn from_merged(raw: LookupMap<TypeId, &'a TypeDescriptor>) -> Self {
        let entries: Vec<(TypeId, &'a TypeDescriptor)> = raw.into_sorted_vec();
        let n = entries.len();
        let mut ids = Vec::with_capacity(n);
        let mut descs = Vec::with_capacity(n);
        let mut id_to_idx = LookupMap::with_capacity(n);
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
    extra_flags: LookupMap<TypeId, u16>,
    extra_closure_done: LookupMap<TypeId, u16>,
}

impl DenseAudit {
    fn new(n: usize) -> Self {
        Self {
            flags: vec![0; n],
            closure_done: vec![0; n],
            extra_flags: LookupMap::new(),
            extra_closure_done: LookupMap::new(),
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
}

fn lookup_static_field_next_dense(
    peeled: TypeId,
    wanted: &str,
    graph: &DenseTypeGraph<'_>,
    static_field_names: &LookupMap<TypeId, LookupMap<u32, &str>>,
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
        TypeKind::Adt {
            kind: AdtKind::Opaque,
            ..
        }
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => return None,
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
    static_defs: &LookupMap<&str, TypeId>,
    static_field_names: &LookupMap<TypeId, LookupMap<u32, &str>>,
    graph: &DenseTypeGraph<'_>,
    audit: &mut DenseAudit,
    closure_seeds: &mut LookupMap<TypeId, u16>,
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
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Str
                    | TypeKind::Never
                    | TypeKind::Reference { .. }
                    | TypeKind::RawPointer { .. }
                    | TypeKind::Adt { .. }
                    | TypeKind::Pattern(_)
                    | TypeKind::Opaque
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Closure { .. }
                    | TypeKind::Coroutine(_)
                    | TypeKind::CoroutineClosure { .. }
                    | TypeKind::Foreign(_) => None,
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
    static_defs: &LookupMap<&str, TypeId>,
    static_field_names: &LookupMap<TypeId, LookupMap<u32, &str>>,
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
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Str
                    | TypeKind::Never
                    | TypeKind::Reference { .. }
                    | TypeKind::RawPointer { .. }
                    | TypeKind::Adt { .. }
                    | TypeKind::Pattern(_)
                    | TypeKind::Opaque
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Closure { .. }
                    | TypeKind::Coroutine(_)
                    | TypeKind::CoroutineClosure { .. }
                    | TypeKind::Foreign(_) => {
                        pod_boundary_seeds.push(s_ty);
                        return;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct MergedReprFlags(u8);

impl MergedReprFlags {
    const CONSERVATIVE_POD_FLAT: u8 = 1 << 0;
    const ANY_DISCOVERED_CHUNK: u8 = 1 << 1;
    const ANY_DEFERRED_SIG: u8 = 1 << 2;
    const ANY_STATIC_PATHS: u8 = 1 << 3;

    #[inline]
    const fn has(self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }

    #[inline]
    fn set_if(&mut self, mask: u8, cond: bool) {
        if cond {
            self.0 |= mask;
        }
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

#[derive(Default)]
struct MergedReprFacts<'a> {
    descriptors: LookupMap<TypeId, &'a TypeDescriptor>,
    direct_flags: LookupMap<TypeId, u32>,
    peeled_direct_flags: LookupMap<TypeId, u32>,
    closure_seeds: LookupMap<TypeId, u32>,
    fn_sig_edges: LookupMap<TypeId, LookupSet<TypeId>>,
    cast_pairs: LookupSet<(TypeId, TypeId)>,
    ref_field_edges: LookupSet<(TypeId, TypeId)>,
    tagged_int_payload_refs: LookupSet<(TypeId, TypeId)>,
    smi_high_bit_structs: LookupSet<TypeId>,
    smi_bad_fields: LookupSet<(TypeId, u32)>,
    deferred_smi_casts: LookupSet<(bool, TypeId, TypeId)>,
    deferred_const_aggregates: LookupSet<(TypeId, u32)>,
    map_entry_options: LookupSet<(TypeId, TypeId)>,
    map_stored_dest_tys: LookupSet<(bool, TypeId)>,
    pod_disqualified: LookupSet<TypeId>,
    pod_boundary_seeds: LookupSet<TypeId>,
    pod_reinterp_ops: LookupSet<(u8, TypeId, TypeId)>,
    taken_sentinel_names: BTreeSet<&'a str>,
    enum_key_shapes: LookupMap<TypeId, u8>,
    flags: MergedReprFlags,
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
            descriptors: LookupMap::with_capacity(desc_cap),
            direct_flags: LookupMap::with_capacity(direct_cap),
            peeled_direct_flags: LookupMap::new(),
            closure_seeds: LookupMap::with_capacity(closure_cap),
            fn_sig_edges: LookupMap::with_capacity(fn_sig_cap),
            cast_pairs: LookupSet::new(),
            ref_field_edges: LookupSet::new(),
            tagged_int_payload_refs: LookupSet::new(),
            smi_high_bit_structs: LookupSet::new(),
            smi_bad_fields: LookupSet::new(),
            deferred_smi_casts: LookupSet::new(),
            deferred_const_aggregates: LookupSet::new(),
            map_entry_options: LookupSet::new(),
            map_stored_dest_tys: LookupSet::new(),
            pod_disqualified: LookupSet::new(),
            pod_boundary_seeds: LookupSet::new(),
            pod_reinterp_ops: LookupSet::new(),
            taken_sentinel_names: BTreeSet::new(),
            enum_key_shapes: LookupMap::new(),
            flags: if skip_pod_flat {
                MergedReprFlags(MergedReprFlags::CONSERVATIVE_POD_FLAT)
            } else {
                MergedReprFlags::default()
            },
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
        self.ref_field_edges
            .extend(part.ref_field_edges.iter().copied());
        self.tagged_int_payload_refs
            .extend(part.tagged_int_payload_refs.iter().copied());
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

        self.flags.set_if(
            MergedReprFlags::CONSERVATIVE_POD_FLAT,
            part.conservative_pod_flat,
        );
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

        self.flags.set_if(
            MergedReprFlags::ANY_DISCOVERED_CHUNK,
            part.has_discovered_chunk,
        );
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
        self.flags.set_if(
            MergedReprFlags::ANY_DEFERRED_SIG,
            !part.deferred_sig_queries.is_empty() || !part.deferred_opaque_markers.is_empty(),
        );
        self.flags.set_if(
            MergedReprFlags::ANY_STATIC_PATHS,
            !part.static_path_refs.is_empty(),
        );
    }

    fn merge_from(&mut self, other: Self, skip_pod_flat: bool) {
        // Order-independent associative reduction: `self` precedes `other` in slice order so the
        // earliest descriptor wins on key collision, matching sequential `facts` order exactly.
        if !skip_pod_flat {
            self.pod_disqualified
                .extend_from_set(other.pod_disqualified);
        }
        for (id, desc) in other.descriptors.into_sorted_vec() {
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
        self.direct_flags
            .merge_from(other.direct_flags, |dst, bits| *dst |= bits);
        self.peeled_direct_flags
            .merge_from(other.peeled_direct_flags, |dst, bits| *dst |= bits);
        self.closure_seeds
            .merge_from(other.closure_seeds, |dst, bits| *dst |= bits);
        self.fn_sig_edges
            .merge_from(other.fn_sig_edges, |dst, children| {
                dst.extend_from_set(children);
            });
        self.cast_pairs.extend_from_set(other.cast_pairs);
        self.ref_field_edges.extend_from_set(other.ref_field_edges);
        self.tagged_int_payload_refs
            .extend_from_set(other.tagged_int_payload_refs);
        self.smi_high_bit_structs
            .extend_from_set(other.smi_high_bit_structs);
        self.smi_bad_fields.extend_from_set(other.smi_bad_fields);
        self.deferred_smi_casts
            .extend_from_set(other.deferred_smi_casts);
        self.deferred_const_aggregates
            .extend_from_set(other.deferred_const_aggregates);
        self.map_entry_options
            .extend_from_set(other.map_entry_options);
        self.map_stored_dest_tys
            .extend_from_set(other.map_stored_dest_tys);
        self.flags.merge(other.flags);
        if !skip_pod_flat {
            self.pod_boundary_seeds
                .extend_from_set(other.pod_boundary_seeds);
            self.pod_reinterp_ops
                .extend_from_set(other.pod_reinterp_ops);
        }
        self.taken_sentinel_names.extend(other.taken_sentinel_names);
        self.enum_key_shapes
            .merge_from(other.enum_key_shapes, |prev, shape| {
                if *prev != shape {
                    *prev = 0;
                }
            });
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
    let some_field = variants.iter().find(|v| v.fields.len() == 1)?.fields[FieldIdx(0)].ty;
    let ref_desc = graph.get(graph.peel(some_field))?;
    let TypeKind::Reference { pointee, .. } = ref_desc.kind else {
        return None;
    };
    Some(pointee)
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
    let TypeKind::Reference { pointee, .. } = elem_desc.kind else {
        return None;
    };
    Some(pointee)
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
    dense: LookupMap<u32, Vec<TypeId>>,
    extra: LookupMap<TypeId, Vec<TypeId>>,
}

impl DenseFnSigEdges {
    fn from_merged(graph: &DenseTypeGraph<'_>, raw: LookupMap<TypeId, LookupSet<TypeId>>) -> Self {
        let mut dense: LookupMap<u32, Vec<TypeId>> = LookupMap::with_capacity(raw.len());
        let mut extra: LookupMap<TypeId, Vec<TypeId>> = LookupMap::new();
        for (fn_ty, children) in raw.into_sorted_vec() {
            let list: Vec<TypeId> = children.into_sorted_vec();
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
    seeds: &LookupMap<TypeId, u16>,
    audit: &mut DenseAudit,
) {
    let mut stack: Vec<(u32, u16)> = Vec::with_capacity(seeds.len());
    let mut extra_stack: Vec<(TypeId, u16)> = Vec::new();
    for (&ty, &bits) in seeds.sorted_entries() {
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
            let child_bits = if is_host_opaque_boundary(desc) {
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
    map_entry_options: &LookupSet<(TypeId, TypeId)>,
    audit: &mut DenseAudit,
) {
    let mut val_tys: LookupSet<TypeId> = LookupSet::new();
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

    for &(val_ty, opt_ty) in map_entry_options.sorted_refs() {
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
                .any(|v| v.fields.len() == 1 && val_tys.contains(&v.fields[FieldIdx(0)].ty));
        if matches_val {
            let peeled = graph.peel(graph.ids[idx]);
            audit.mark_direct(graph, peeled, BIT_UNLOWERED_REF);
        }
    }
}

fn resolve_tagged_int_payload_ref_disqualifications_dense(
    graph: &DenseTypeGraph<'_>,
    ref_field_edges: &LookupSet<(TypeId, TypeId)>,
    tagged_int_payload_refs: &LookupSet<(TypeId, TypeId)>,
    audit: &mut DenseAudit,
) {
    if tagged_int_payload_refs.is_empty() {
        return;
    }
    let mut rev_edges: LookupMap<TypeId, Vec<TypeId>> = LookupMap::new();
    let mut work: Vec<TypeId> = Vec::new();
    let mut observed: LookupSet<TypeId> = LookupSet::new();
    for &(owner, field) in ref_field_edges.sorted_refs() {
        rev_edges.entry(field).or_default().push(owner);
        if (audit.flags_of(graph, field) & BITS_REF_ADDR_BAD) != 0 && observed.insert(field) {
            work.push(field);
        }
    }
    while let Some(child) = work.pop() {
        if let Some(owners) = rev_edges.get(&child) {
            for &owner in owners {
                if observed.insert(owner) {
                    audit.mark_direct(graph, owner, BIT_REF_ADDR_OBSERVED);
                    work.push(owner);
                }
            }
        }
    }
    for &(enum_ty, ref_ty) in tagged_int_payload_refs.sorted_refs() {
        if observed.contains(&ref_ty) || (audit.flags_of(graph, ref_ty) & BITS_REF_ADDR_BAD) != 0 {
            audit.mark_direct(graph, enum_ty, BIT_TAGGED_INT_DISQUALIFIED);
            let peeled = graph.peel(enum_ty);
            if peeled != enum_ty {
                audit.mark_direct(graph, peeled, BIT_TAGGED_INT_DISQUALIFIED);
            }
        }
    }
}

fn select_smi_fields_via_subset(
    graph: &DenseTypeGraph<'_>,
    audit: &DenseAudit,
    high_bit_structs: LookupSet<TypeId>,
    bad_fields: LookupSet<(TypeId, u32)>,
) -> BTreeSet<(TypeId, u32)> {
    if high_bit_structs.is_empty() {
        return BTreeSet::new();
    }
    let high_bit_sorted = high_bit_structs.into_sorted_vec();
    let bad_fields_sorted = bad_fields.into_sorted_vec();
    // Include enclosing parent structs that embed a `high_bit_structs` candidate by value so
    // `SmiScanState::select`'s `collect_flat_embeddable_children` yield check matches monolithic
    // whole-program selection even when the parent struct itself has no high-bit `u32` ops.
    let high_bit_peeled: LookupSet<TypeId> =
        high_bit_sorted.iter().map(|&ty| graph.peel(ty)).collect();
    let mut embed_parents: Vec<TypeId> = Vec::new();
    for idx in 0..graph.len() {
        let desc = graph.desc(idx as u32);
        if let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        {
            if fields.iter().any(|f| high_bit_peeled.contains(&f.ty)) {
                embed_parents.push(graph.ids[idx]);
            }
        }
    }
    let subset_types = graph.collect_subset_btree(
        high_bit_sorted
            .iter()
            .copied()
            .chain(bad_fields_sorted.iter().map(|&(ty, _)| ty))
            .chain(embed_parents),
    );
    let mut subset_audit = TypeEscapeAudit::default();
    for &ty in subset_types.keys() {
        let bits = audit.flags_of(graph, ty);
        if bits != 0 {
            subset_audit.mark_direct(ty, bits_to_flags(u32::from(bits)));
        }
    }
    let smi = SmiScanState::from_parts_peeled(high_bit_sorted, bad_fields_sorted, &subset_types);
    smi.select(&subset_types, &subset_audit)
}

fn select_split_i64_fields_dense(
    graph: &DenseTypeGraph<'_>,
    audit: &DenseAudit,
    bad_fields: &LookupSet<(TypeId, u32)>,
) -> BTreeSet<(TypeId, u32)> {
    let peeled_bad: LookupSet<(TypeId, u32)> = bad_fields
        .sorted_refs()
        .into_iter()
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

impl TypeLookup for DenseTypeGraph<'_> {
    type Key = u32;

    #[inline]
    fn key_of(&self, ty: TypeId) -> Option<u32> {
        self.idx_of(ty)
    }

    #[inline]
    fn type_id(&self, key: u32) -> TypeId {
        self.ids[key as usize]
    }

    #[inline]
    fn desc_by_key(&self, key: u32) -> &TypeDescriptor {
        self.desc(key)
    }

    fn for_each_key(&self, mut f: impl FnMut(u32)) {
        for idx in 0..self.len() {
            f(idx as u32);
        }
    }
}

impl TypeLookupMut for DenseTypeGraph<'_> {
    #[inline]
    fn desc_mut_by_key(&mut self, key: u32) -> &mut TypeDescriptor {
        self.descs[key as usize].to_mut()
    }
}

/// ThinLTO dense [`TypeUniverse`] pairing [`DenseTypeGraph`] with [`DenseAudit`] for the shared
/// newtype-erasure and enum-repr solvers in `super::analyze`.
struct DenseTypeUniverse<'a, 'b> {
    graph: &'a DenseTypeGraph<'b>,
    audit: &'a DenseAudit,
}

impl TypeLookup for DenseTypeUniverse<'_, '_> {
    type Key = u32;

    #[inline]
    fn key_of(&self, ty: TypeId) -> Option<u32> {
        self.graph.idx_of(ty)
    }

    #[inline]
    fn type_id(&self, key: u32) -> TypeId {
        self.graph.ids[key as usize]
    }

    #[inline]
    fn desc_by_key(&self, key: u32) -> &TypeDescriptor {
        self.graph.desc(key)
    }

    fn for_each_key(&self, f: impl FnMut(u32)) {
        self.graph.for_each_key(f);
    }
}

impl TypeUniverse for DenseTypeUniverse<'_, '_> {
    type DecisionMap = Vec<Option<SpecializedEnumRepr>>;

    #[inline]
    fn is_enum_pinned(&self, key: u32) -> bool {
        self.audit.intersects_idx(key, BITS_ENUM_PINNED)
    }

    #[inline]
    fn is_codec_only_exported_enum(&self, key: u32) -> bool {
        self.audit.has_idx(key, BIT_EXPORTED)
            && !self
                .audit
                .intersects_idx(key, BIT_HOST_BOUNDARY | BIT_REPR_C | BIT_UNLOWERED_REF)
    }

    #[inline]
    fn is_newtype_or_enum_pinned(&self, key: u32) -> bool {
        self.audit
            .intersects_idx(key, BITS_ENUM_PINNED | BIT_NEWTYPE_PINNED)
    }

    #[inline]
    fn is_vtable_concrete(&self, key: u32) -> bool {
        self.audit.has_idx(key, BIT_VTABLE_CONCRETE)
    }

    #[inline]
    fn is_host_boundary(&self, key: u32) -> bool {
        self.audit.has_idx(key, BIT_HOST_BOUNDARY)
    }

    #[inline]
    fn is_mutated(&self, key: u32) -> bool {
        self.audit.has_idx(key, BIT_MUTATED)
    }

    #[inline]
    fn is_unsafe_cell(&self, key: u32) -> bool {
        self.audit.has_idx(key, BIT_UNSAFE_CELL)
    }

    #[inline]
    fn is_static_init(&self, key: u32) -> bool {
        self.audit.has_idx(key, BIT_STATIC_INIT)
    }

    #[inline]
    fn is_tagged_int_disqualified(&self, key: u32) -> bool {
        self.audit.has_idx(key, BIT_TAGGED_INT_DISQUALIFIED)
    }

    fn new_decisions(&self) -> Self::DecisionMap {
        vec![None; self.graph.len()]
    }

    #[inline]
    fn decision_by_key(decisions: &Self::DecisionMap, key: u32) -> Option<SpecializedEnumRepr> {
        decisions[key as usize]
    }

    #[inline]
    fn set_decision(decisions: &mut Self::DecisionMap, key: u32, repr: SpecializedEnumRepr) {
        decisions[key as usize] = Some(repr);
    }

    fn for_each_decision(
        &self,
        decisions: &Self::DecisionMap,
        mut f: impl FnMut(u32, TypeId, SpecializedEnumRepr),
    ) {
        for (idx_usize, &repr_opt) in decisions.iter().enumerate() {
            if let Some(repr) = repr_opt {
                f(idx_usize as u32, self.graph.ids[idx_usize], repr);
            }
        }
    }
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

    let skip_pod_flat =
        !PassConfig::from_opts(opts).pod_flat() || facts.iter().any(|p| p.conservative_pod_flat);

    let (
        mut graph,
        merged_direct_flags,
        merged_peeled_direct_flags,
        merged_closure_seeds,
        fn_sig_edges,
        cast_pairs,
        ref_field_edges,
        tagged_int_payload_refs,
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
            merged.ref_field_edges,
            merged.tagged_int_payload_refs,
            merged.smi_high_bit_structs,
            merged.smi_bad_fields,
            merged.deferred_smi_casts,
            merged.deferred_const_aggregates,
            merged.map_entry_options,
            merged.map_stored_dest_tys,
            merged.flags.has(MergedReprFlags::CONSERVATIVE_POD_FLAT),
            merged.pod_disqualified,
            merged.pod_boundary_seeds,
            merged.pod_reinterp_ops,
            merged.flags.has(MergedReprFlags::ANY_DISCOVERED_CHUNK),
            taken_sentinel_names,
            merged.enum_key_shapes,
            merged.flags.has(MergedReprFlags::ANY_DEFERRED_SIG),
            merged.flags.has(MergedReprFlags::ANY_STATIC_PATHS),
        )
    });

    let (audit, static_defs, static_field_names) = crate::profile::time("repr_solve.audit", || {
        let mut audit = DenseAudit::new(graph.len());
        let mut closure_seeds: LookupMap<TypeId, u16> =
            LookupMap::with_capacity(merged_closure_seeds.len());
        for (ty, bits) in merged_closure_seeds.into_sorted_vec() {
            let b = wire_bits_to_u16(bits);
            if b != 0 {
                *closure_seeds.entry(ty).or_insert(0) |= b;
            }
        }
        for (ty, bits) in merged_direct_flags.into_sorted_vec() {
            audit.mark_direct(&graph, ty, wire_bits_to_u16(bits));
        }

        // Resolve deferred `mires.map.{try_get,try_get_mut,values}` stored-enum exclusions.
        for (is_values, dest_ty) in map_stored_dest_tys.into_sorted_vec() {
            let stored_ty = if is_values {
                slice_of_ref_pointee_dense(&graph, dest_ty)
            } else {
                option_ref_inner_pointee_dense(&graph, dest_ty)
            };
            if let Some(stored_ty) = stored_ty {
                let peeled = graph.peel(stored_ty);
                if graph
                    .get(peeled)
                    .is_some_and(|d| d.js.enum_repr().is_some())
                {
                    audit.mark_direct(&graph, peeled, BIT_UNLOWERED_REF);
                }
            }
        }

        // Resolve deferred Smi casts that missed a descriptor locally (via minimal subset map).
        if !deferred_smi_casts.is_empty() {
            let deferred_smi_casts_sorted = deferred_smi_casts.into_sorted_vec();
            let smi_cast_types = graph.collect_subset_btree(
                deferred_smi_casts_sorted
                    .iter()
                    .flat_map(|&(_, from_ty, to_ty)| [from_ty, to_ty]),
            );
            for (is_transmute, from_ty, to_ty) in deferred_smi_casts_sorted {
                if is_bad_smi_cast_global(is_transmute, from_ty, to_ty, &smi_cast_types) {
                    *closure_seeds.entry(from_ty).or_insert(0) |=
                        BIT_TRANSMUTED | BIT_TAGGED_INT_DISQUALIFIED;
                    *closure_seeds.entry(to_ty).or_insert(0) |=
                        BIT_TRANSMUTED | BIT_TAGGED_INT_DISQUALIFIED;
                }
            }
        }

        // Resolve deferred `ConstTree::Aggregate` newtype-shape checks.
        let mut peeled_direct_flags: LookupMap<TypeId, u16> =
            LookupMap::with_capacity(merged_peeled_direct_flags.len());
        for (ty, bits) in merged_peeled_direct_flags.into_sorted_vec() {
            let b = wire_bits_to_u16(bits);
            if b != 0 {
                *peeled_direct_flags.entry(ty).or_insert(0) |= b;
            }
        }
        for (ty, field_count) in deferred_const_aggregates.into_sorted_vec() {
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
            build_and_apply_static_path_maps_dense(facts, &graph, &mut audit, &mut closure_seeds)
        } else {
            (LookupMap::new(), LookupMap::new())
        };

        for &ty in extra_excluded {
            *closure_seeds.entry(ty).or_insert(0) |= BIT_UNLOWERED_REF;
        }
        apply_global_descriptor_pins_dense(&graph, &mut audit);
        for (ty, bits) in peeled_direct_flags.into_sorted_vec() {
            audit.mark_direct(&graph, ty, bits);
            let peeled = graph.peel(ty);
            audit.mark_direct(&graph, peeled, bits);
        }
        propagate_closure_seeds_dense(&graph, &fn_sig_edges, &closure_seeds, &mut audit);
        exclude_boundary_host_hashmap_entry_options_dense(&graph, &map_entry_options, &mut audit);
        resolve_tagged_int_payload_ref_disqualifications_dense(
            &graph,
            &ref_field_edges,
            &tagged_int_payload_refs,
            &mut audit,
        );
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
        let newtype_erasures = {
            let universe = DenseTypeUniverse {
                graph: &graph,
                audit: &audit,
            };
            select_newtype_erasures_in(&universe, cast_pairs.sorted_refs().into_iter().copied())
        };
        if !newtype_erasures.is_empty() {
            apply_newtype_erasures_in(&mut graph, &newtype_erasures);
            smi_u32_fields.retain(|(ty, _)| !newtype_erasures.contains_key(ty));
            split_i64_fields.retain(|(ty, _)| !newtype_erasures.contains_key(ty));
        }

        // 3. Bottom-up enum representation selection with deterministic sentinel/ctor allocation.
        let is_chunked = !opts.chunks().is_empty()
            || (!matches!(opts.module().discover_chunks(), DiscoverChunks::Off)
                && any_discovered_chunk);
        let sentinel_candidate = (!is_chunked)
            .then(|| find_suffixed("$sn", &taken_sentinel_names))
            .flatten();
        let err_box_candidate = (!is_chunked)
            .then(|| find_suffixed("$er", &taken_sentinel_names))
            .flatten();
        let universe = DenseTypeUniverse {
            graph: &graph,
            audit: &audit,
        };
        let mut enum_plan =
            select_enum_reprs_in(&universe, sentinel_candidate, err_box_candidate, |id| {
                enum_key_shapes.get(&id).copied().unwrap_or(0)
            });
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
            solve_pod_flat_from_merged_dense(PodFlatDenseInputs {
                facts,
                graph: &graph,
                enum_audit: &audit,
                fn_sig_edges: &fn_sig_edges,
                static_lookup: any_static_paths.then_some(StaticLookup {
                    defs: &static_defs,
                    field_names: &static_field_names,
                }),
                pod_disqualified_raw: pod_disqualified,
                pod_boundary_seeds_raw: pod_boundary_seeds,
                extra_excluded,
                pod_reinterp_ops_raw: pod_reinterp_ops,
            })
        })
    };

    (enum_plan, pod_plan)
}

struct StaticLookup<'a> {
    defs: &'a LookupMap<&'a str, TypeId>,
    field_names: &'a LookupMap<TypeId, LookupMap<u32, &'a str>>,
}

type StaticPathMaps<'a> = (
    LookupMap<&'a str, TypeId>,
    LookupMap<TypeId, LookupMap<u32, &'a str>>,
);

fn build_and_apply_static_path_maps_dense<'a>(
    facts: &'a [&'a PartitionReprFacts],
    graph: &DenseTypeGraph<'_>,
    audit: &mut DenseAudit,
    closure_seeds: &mut LookupMap<TypeId, u16>,
) -> StaticPathMaps<'a> {
    let mut defs: LookupMap<&'a str, TypeId> = LookupMap::new();
    let mut fnames: LookupMap<TypeId, LookupMap<u32, &'a str>> = LookupMap::new();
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
                graph,
                audit,
                closure_seeds,
            );
        }
    }
    (defs, fnames)
}

fn pod_flat_superset_raw_fields(
    desc: &TypeDescriptor,
    is_unsafe_cell: bool,
) -> Option<&[FieldDescriptor]> {
    const MAX_POD_FLAT_BYTES: u64 = 65_536;
    if desc.js.peeled != desc.id
        || desc.js.transparent.is_some()
        || desc.js.crosses_transparent_union
        || desc.js.unsized_tail().is_some()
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
            let fields = desc.js.positional_fields();
            if elems.is_empty() || fields.len() != elems.len() {
                return None;
            }
            Some(fields)
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => None,
    }
}

/// Conservative structural superset pre-filter mirroring `pod_flat::classify_all_structural` over
/// `DenseTypeGraph` so non-POD programs (and 99%+ of non-POD descriptors) never allocate a full
/// `BTreeMap<TypeId, TypeDescriptor>`.
fn classify_pod_flat_superset_dense(graph: &DenseTypeGraph<'_>, audit: &DenseAudit) -> Vec<bool> {
    let n = graph.len();
    // 0 = unknown, 1 = visiting, 2 = not candidate, 3 = superset candidate
    let mut state: Vec<u8> = vec![0; n];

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
                    let Some(raw_fields) =
                        pod_flat_superset_raw_fields(desc, audit.has_idx(idx, BIT_UNSAFE_CELL))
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
                    let ok =
                        pod_flat_superset_raw_fields(desc, audit.has_idx(idx, BIT_UNSAFE_CELL))
                            .is_some_and(|fields| {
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
                                        TypeKind::Integer { width, .. } => {
                                            if *width != IntWidth::W8 {
                                                return false;
                                            }
                                        }
                                        TypeKind::Array { element, length } => {
                                            if *length == 0 {
                                                return false;
                                            }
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
                                        TypeKind::Adt {
                                            kind:
                                                AdtKind::Enum { .. }
                                                | AdtKind::Union { .. }
                                                | AdtKind::Opaque,
                                            ..
                                        }
                                        | TypeKind::Bool
                                        | TypeKind::Char
                                        | TypeKind::Float(_)
                                        | TypeKind::Str
                                        | TypeKind::Never
                                        | TypeKind::Slice(_)
                                        | TypeKind::Reference { .. }
                                        | TypeKind::RawPointer { .. }
                                        | TypeKind::Pattern(_)
                                        | TypeKind::Opaque
                                        | TypeKind::FnDef { .. }
                                        | TypeKind::FnPtr { .. }
                                        | TypeKind::Dynamic { .. }
                                        | TypeKind::Closure { .. }
                                        | TypeKind::Coroutine(_)
                                        | TypeKind::CoroutineClosure { .. }
                                        | TypeKind::Foreign(_) => return false,
                                    }
                                }
                                any_non_zst
                            });
                    state[idx as usize] = if ok { 3 } else { 2 };
                }
            }
        }
    }

    state.into_iter().map(|s| s == 3).collect()
}

struct PodFlatDenseInputs<'a, 'g> {
    facts: &'a [&'a PartitionReprFacts],
    graph: &'a DenseTypeGraph<'g>,
    enum_audit: &'a DenseAudit,
    fn_sig_edges: &'a DenseFnSigEdges,
    static_lookup: Option<StaticLookup<'a>>,
    pod_disqualified_raw: LookupSet<TypeId>,
    pod_boundary_seeds_raw: LookupSet<TypeId>,
    extra_excluded: &'a BTreeSet<TypeId>,
    pod_reinterp_ops_raw: LookupSet<(u8, TypeId, TypeId)>,
}

fn solve_pod_flat_from_merged_dense(inputs: PodFlatDenseInputs<'_, '_>) -> PodFlatPlan {
    let PodFlatDenseInputs {
        facts,
        graph,
        enum_audit,
        fn_sig_edges,
        static_lookup,
        pod_disqualified_raw,
        pod_boundary_seeds_raw,
        extra_excluded,
        pod_reinterp_ops_raw,
    } = inputs;
    let n = graph.len();
    let is_superset_cand = classify_pod_flat_superset_dense(graph, enum_audit);
    let any_superset = is_superset_cand.iter().any(|&b| b);
    if !any_superset {
        return PodFlatPlan::default();
    }

    let mut pod_disq: Vec<bool> = vec![false; n];
    for ty in pod_disqualified_raw.into_sorted_vec() {
        if let Some(idx) = graph.idx_of(ty) {
            pod_disq[idx as usize] = true;
        }
    }
    let mut boundary_seeds: Vec<TypeId> =
        Vec::with_capacity(pod_boundary_seeds_raw.len() + extra_excluded.len());
    boundary_seeds.extend(pod_boundary_seeds_raw.into_sorted_vec());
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
    let mut extra_boundary_reached: LookupSet<TypeId> = LookupSet::new();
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
        let pod_reinterp_ops_sorted = pod_reinterp_ops_raw.into_sorted_vec();
        let mut visited: Vec<bool> = vec![false; n];
        let mut fstack: Vec<u32> = Vec::new();
        for &(_, a, b) in &pod_reinterp_ops_sorted {
            for ty in [a, b] {
                if let Some(idx) = graph.idx_of(ty) {
                    if !visited[idx as usize] {
                        visited[idx as usize] = true;
                        fstack.push(idx);
                    }
                }
            }
        }
        let mut rev_edges: LookupMap<u32, Vec<u32>> = LookupMap::new();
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
        for (k, a, b) in pod_reinterp_ops_sorted {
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
    closure_seeds: &mut LookupMap<TypeId, u16>,
) {
    let mut item_sigs: LookupMap<Hash128, &ItemSigFact> = LookupMap::new();
    for &part in facts {
        for sig in &part.item_signatures {
            item_sigs.entry(sig.name_hash).or_insert(sig);
        }
    }
    let seed_sig = |sig: &ItemSigFact, bits: u16, seeds: &mut LookupMap<TypeId, u16>| {
        for &arg in &sig.args {
            *seeds.entry(arg).or_insert(0) |= bits;
        }
        *seeds.entry(sig.result).or_insert(0) |= bits;
    };
    let fail_closed_marker = |fallback_types: &[TypeId],
                              fallback_helpers: &[Hash128],
                              item_sigs: &LookupMap<Hash128, &ItemSigFact>,
                              seeds: &mut LookupMap<TypeId, u16>| {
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
    hasher.write(b"mires.repr_slice.v4\0");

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
    let imm_struct_bounds = enum_plan
        .immutable_structs
        .first()
        .zip(enum_plan.immutable_structs.last())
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
        && imm_struct_bounds.is_none()
        && smi_bounds.is_none()
        && split_i64_bounds.is_none()
        && pod_bounds.is_none()
    {
        hasher.write(&[6, 0, 8, 0]);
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
                            hasher.write(&none_variant.as_u32().to_le_bytes());
                            hasher.write(&some_variant.as_u32().to_le_bytes());
                        }
                        SpecializedEnumRepr::SentinelNiche {
                            none_variant,
                            some_variant,
                            some_field,
                        } => {
                            uses_sentinel = true;
                            hasher.write(&[3]);
                            hasher.write(&none_variant.as_u32().to_le_bytes());
                            hasher.write(&some_variant.as_u32().to_le_bytes());
                            hasher.write(&some_field.as_u32().to_le_bytes());
                        }
                        SpecializedEnumRepr::ErrBox {
                            ok_variant,
                            ok_field,
                            err_variant,
                            err_field,
                        } => {
                            uses_err_box = true;
                            hasher.write(&[4]);
                            hasher.write(&ok_variant.as_u32().to_le_bytes());
                            hasher.write(&ok_field.as_u32().to_le_bytes());
                            hasher.write(&err_variant.as_u32().to_le_bytes());
                            hasher.write(&err_field.as_u32().to_le_bytes());
                        }
                        SpecializedEnumRepr::TypeofUnion(tu) => {
                            hasher.write(&[5, tu.len() as u8]);
                            for tv in tu.variants() {
                                hasher.write(&[tv.tag.to_u8()]);
                                hasher.write(&tv.raw_field().to_le_bytes());
                            }
                        }
                        SpecializedEnumRepr::ZeroNicheU32 {
                            none_variant,
                            some_variant,
                            some_field,
                        } => {
                            hasher.write(&[6]);
                            hasher.write(&none_variant.as_u32().to_le_bytes());
                            hasher.write(&some_variant.as_u32().to_le_bytes());
                            hasher.write(&some_field.as_u32().to_le_bytes());
                        }
                        SpecializedEnumRepr::TaggedInt(ti) => {
                            hasher.write(&[7, ti.len() as u8, u8::from(ti.is_wide32())]);
                            for tv in ti.variants() {
                                hasher.write(&[tv.kind.to_u8()]);
                                hasher.write(&tv.raw_field().to_le_bytes());
                            }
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
                    hasher.write(&tf.field.as_u32().to_le_bytes());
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

        if let Some((lo, hi)) = imm_struct_bounds {
            if ty >= lo && ty <= hi && enum_plan.immutable_structs.contains(&ty) {
                hasher.write(&[10]);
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
        AdtKind, BoundaryKind, EnumBoundaryKind, EnumMeta, EnumRepr, EnumTagLayout,
        FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, PointerForm, SigAbi, SigDescriptor, SpecializedEnumRepr,
        StructBoundaryKind, StructMeta, TransparentField, TypeDescriptor, TypeKind,
        VariantDescriptor, VariantIdx, WireEnumRepr,
    };

    use super::*;
    use crate::item::{ItemMap, LinkJir, Linkage};
    use crate::opts::{OptimizerConfig, Profile};
    use crate::plan::enum_repr::scan::ENUM_SHAPE_V1_SINGLE_IS_0;
    use crate::plan::enum_repr::specialize_table;

    fn speed_opts() -> Opts {
        Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed))
    }

    #[derive(Default)]
    struct TestStructAttrs {
        abi: NominalAbi,
        boundary: PinnedBoundary,
        boundary_kind: StructBoundaryKind,
    }

    fn base_js(id: TypeId, is_indirect: bool) -> JsFacts {
        JsFacts {
            is_indirect,
            ..JsFacts::plain(id)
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
        js.shape = JsShape::Int(IntFacts { signed, width });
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
        js.shape = JsShape::Pointer(form);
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
        js.shape = JsShape::Pointer(PointerForm::Thin);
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
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        let enum_boundary_kind = match boundary_kind {
            BoundaryKind::Option => EnumBoundaryKind::Option,
            BoundaryKind::Result => EnumBoundaryKind::Result,
            BoundaryKind::None
            | BoundaryKind::String
            | BoundaryKind::Vec
            | BoundaryKind::Box
            | BoundaryKind::StdHashMap
            | BoundaryKind::HostHashMap
            | BoundaryKind::BTreeMap
            | BoundaryKind::StdHashSet
            | BoundaryKind::HostHashSet
            | BoundaryKind::BTreeSet
            | BoundaryKind::JsMapEntries
            | BoundaryKind::JsBTreeMapEntries
            | BoundaryKind::JsSetEntries
            | BoundaryKind::JsBTreeSetEntries
            | BoundaryKind::HostAny
            | BoundaryKind::JsString
            | BoundaryKind::JsArray
            | BoundaryKind::JsUint8Array
            | BoundaryKind::JsFn
            | BoundaryKind::Promise
            | BoundaryKind::TypedPromise
            | BoundaryKind::Opaque
            | BoundaryKind::JsObject
            | BoundaryKind::HostBox
            | BoundaryKind::DisposableCallback
            | BoundaryKind::JsCallback => EnumBoundaryKind::None,
        };
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: vec![payload_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: none_name,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_name,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: payload_ty,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: enum_boundary_kind,
                    },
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
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v0_name,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: payload_ty,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v1_name,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: payload_ty,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn two_pair_payload_enum_desc(
        id: TypeId,
        def_hash: u64,
        v0_name: StrId,
        v1_name: StrId,
        f0_name: StrId,
        f1_name: StrId,
        payload_ty: TypeId,
    ) -> TypeDescriptor {
        let mut js = base_js(id, true);
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v0_name,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(f0_name),
                                    ty: payload_ty,
                                    offset: 4,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(f1_name),
                                    ty: payload_ty,
                                    offset: 8,
                                },
                            ]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v1_name,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: payload_ty,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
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
        attrs: TestStructAttrs,
    ) -> TypeDescriptor {
        let js = base_js(id, true);
        TypeDescriptor {
            id,
            name: Some(name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args,
                abi: attrs.abi,
                boundary: attrs.boundary,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(fields),
                    meta: StructMeta {
                        boundary_kind: attrs.boundary_kind,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(size, NonZeroU64::new(1).unwrap()),
            js,
        }
    }

    struct TestFnSpec<'a> {
        name: &'a str,
        item_hash: u64,
        interns: Arc<Interns>,
        args: Vec<TypeId>,
        result: TypeId,
        locals: Vec<Local>,
        blocks: Vec<BasicBlock>,
        exported: bool,
    }

    fn make_fn_item(spec: TestFnSpec<'_>) -> LinkItem {
        let TestFnSpec {
            name,
            item_hash,
            interns,
            args,
            result,
            locals,
            blocks,
            exported,
        } = spec;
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

    fn make_empty_fn_item(
        name: &str,
        item_hash: u64,
        interns: Arc<Interns>,
        args: Vec<TypeId>,
        result: TypeId,
        exported: bool,
    ) -> LinkItem {
        make_fn_item(TestFnSpec {
            name,
            item_hash,
            interns,
            args,
            result,
            locals: vec![Local {
                role: LocalRole::Return,
                ty: result,
            }],
            blocks: vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }],
            exported,
        })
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

    struct ParityIds;
    impl ParityIds {
        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const OPT_U32: TypeId = TypeId(3);
        const OPT_OPT_U32: TypeId = TypeId(4);
        const OPT_UNIT: TypeId = TypeId(5);
        const IMM_ENUM: TypeId = TypeId(6);
        const MUT_ENUM: TypeId = TypeId(7);
        const REF_MUT_ENUM: TypeId = TypeId(8);
        const NEWTYPE_OK: TypeId = TypeId(9);
        const NEWTYPE_CAST: TypeId = TypeId(10);
        const NON_TRANSPARENT: TypeId = TypeId(11);
        const SMI_NODE: TypeId = TypeId(12);
        const REF_SMI_NODE: TypeId = TypeId(13);
        const EXPORTED_ENUM: TypeId = TypeId(14);
        const FN_PTR_EXPORT: TypeId = TypeId(15);
        const MAP_VAL_EXP: TypeId = TypeId(16);
        const OPT_MAP_VAL_EXP: TypeId = TypeId(17);
        const HOST_MAP_EXP: TypeId = TypeId(18);
        const MAP_ENTRY_EXP: TypeId = TypeId(19);
        const MAP_VAL_INT: TypeId = TypeId(20);
        const OPT_MAP_VAL_INT: TypeId = TypeId(21);
        const HOST_MAP_INT: TypeId = TypeId(22);
        const STATIC_WRAP: TypeId = TypeId(23);
        const STATIC_HOLDER: TypeId = TypeId(24);
        const REF_STATIC_WRAP: TypeId = TypeId(25);
    }

    fn insert_parity_core_types(
        interns: &mut Interns,
        s_none: StrId,
        s_some: StrId,
        s_f0: StrId,
        s_a: StrId,
        s_b: StrId,
    ) {
        let s_wrap = interns.intern_str("Wrap");
        let s_cast_wrap = interns.intern_str("CastWrap");
        let s_pair = interns.intern_str("Pair");
        let s_node = interns.intern_str("SmiNode");
        let s_v0 = interns.intern_str("A");
        let s_v1 = interns.intern_str("B");
        let sig_exp = interns.intern_sig(SigDescriptor {
            inputs: vec![ParityIds::EXPORTED_ENUM],
            output: ParityIds::UNIT,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let fn_ptr_desc = TypeDescriptor {
            id: ParityIds::FN_PTR_EXPORT,
            name: None,
            kind: TypeKind::FnPtr { sig: sig_exp },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: base_js(ParityIds::FN_PTR_EXPORT, false),
        };
        let u32_pair_fields = || {
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: ParityIds::U32,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_b),
                    ty: ParityIds::U32,
                    offset: 4,
                },
            ]
        };
        for d in [
            unit_desc(ParityIds::UNIT),
            int_desc(ParityIds::U32, false, IntWidth::W32),
            option_desc(
                ParityIds::OPT_U32,
                101,
                ParityIds::U32,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            option_desc(
                ParityIds::OPT_OPT_U32,
                102,
                ParityIds::OPT_U32,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            option_desc(
                ParityIds::OPT_UNIT,
                103,
                ParityIds::UNIT,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            two_pair_payload_enum_desc(
                ParityIds::IMM_ENUM,
                104,
                s_v0,
                s_v1,
                s_f0,
                s_b,
                ParityIds::U32,
            ),
            two_pair_payload_enum_desc(
                ParityIds::MUT_ENUM,
                105,
                s_v0,
                s_v1,
                s_f0,
                s_b,
                ParityIds::U32,
            ),
            ref_desc(
                ParityIds::REF_MUT_ENUM,
                ParityIds::MUT_ENUM,
                true,
                PointerForm::Thin,
            ),
            struct_desc(
                ParityIds::NEWTYPE_OK,
                106,
                s_wrap,
                Vec::new(),
                vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: ParityIds::U32,
                    offset: 0,
                }],
                4,
                TestStructAttrs::default(),
            ),
            struct_desc(
                ParityIds::NEWTYPE_CAST,
                107,
                s_cast_wrap,
                Vec::new(),
                vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: ParityIds::U32,
                    offset: 0,
                }],
                4,
                TestStructAttrs::default(),
            ),
            struct_desc(
                ParityIds::NON_TRANSPARENT,
                108,
                s_pair,
                Vec::new(),
                u32_pair_fields(),
                8,
                TestStructAttrs::default(),
            ),
            struct_desc(
                ParityIds::SMI_NODE,
                109,
                s_node,
                Vec::new(),
                u32_pair_fields(),
                8,
                TestStructAttrs::default(),
            ),
            ref_desc(
                ParityIds::REF_SMI_NODE,
                ParityIds::SMI_NODE,
                false,
                PointerForm::Thin,
            ),
            option_desc(
                ParityIds::EXPORTED_ENUM,
                110,
                ParityIds::U32,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            fn_ptr_desc,
        ] {
            interns.types.insert(d);
        }
    }

    fn build_parity_base_interns() -> (Interns, StrId) {
        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_a = interns.intern_str("a");
        let s_b = interns.intern_str("b");
        insert_parity_core_types(&mut interns, s_none, s_some, s_f0, s_a, s_b);

        let s_value = interns.intern_str("value");
        let s_hmap = interns.intern_str("HostMap");
        let s_mentry = interns.intern_str("MapEntry");
        let s_swrap = interns.intern_str("StaticWrap");
        let s_sholder = interns.intern_str("StaticHolder");
        let s_inner = interns.intern_str("inner");
        for d in [
            int_desc(ParityIds::MAP_VAL_EXP, true, IntWidth::W32),
            option_desc(
                ParityIds::OPT_MAP_VAL_EXP,
                111,
                ParityIds::MAP_VAL_EXP,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            struct_desc(
                ParityIds::HOST_MAP_EXP,
                112,
                s_hmap,
                vec![ParityIds::U32, ParityIds::MAP_VAL_EXP],
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: ParityIds::U32,
                    offset: 0,
                }],
                4,
                TestStructAttrs {
                    boundary_kind: StructBoundaryKind::HostHashMap,
                    ..TestStructAttrs::default()
                },
            ),
            struct_desc(
                ParityIds::MAP_ENTRY_EXP,
                113,
                s_mentry,
                vec![ParityIds::MAP_VAL_EXP],
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: ParityIds::OPT_MAP_VAL_EXP,
                    offset: 0,
                }],
                8,
                TestStructAttrs {
                    boundary: PinnedBoundary::Host,
                    ..TestStructAttrs::default()
                },
            ),
            int_desc(ParityIds::MAP_VAL_INT, false, IntWidth::W16),
            option_desc(
                ParityIds::OPT_MAP_VAL_INT,
                114,
                ParityIds::MAP_VAL_INT,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            struct_desc(
                ParityIds::HOST_MAP_INT,
                115,
                s_hmap,
                vec![ParityIds::U32, ParityIds::MAP_VAL_INT],
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: ParityIds::U32,
                    offset: 0,
                }],
                4,
                TestStructAttrs {
                    boundary_kind: StructBoundaryKind::HostHashMap,
                    ..TestStructAttrs::default()
                },
            ),
            struct_desc(
                ParityIds::STATIC_WRAP,
                116,
                s_swrap,
                Vec::new(),
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_inner),
                    ty: ParityIds::U32,
                    offset: 0,
                }],
                4,
                TestStructAttrs::default(),
            ),
            struct_desc(
                ParityIds::STATIC_HOLDER,
                117,
                s_sholder,
                Vec::new(),
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: ParityIds::STATIC_WRAP,
                    offset: 0,
                }],
                4,
                TestStructAttrs::default(),
            ),
            ref_desc(
                ParityIds::REF_STATIC_WRAP,
                ParityIds::STATIC_WRAP,
                false,
                PointerForm::Thin,
            ),
        ] {
            interns.types.insert(d);
        }
        (interns, s_a)
    }

    fn build_parity_part_a_items() -> (LinkItem, LinkItem) {
        let (interns_a, _) = build_parity_base_interns();
        let interns_a = Arc::new(interns_a);
        let item_a = make_fn_item(TestFnSpec {
            name: "part_a_fn",
            item_hash: 201,
            interns: interns_a.clone(),
            args: vec![
                ParityIds::OPT_OPT_U32,
                ParityIds::OPT_UNIT,
                ParityIds::IMM_ENUM,
                ParityIds::NEWTYPE_OK,
                ParityIds::HOST_MAP_INT,
                ParityIds::OPT_MAP_VAL_INT,
            ],
            result: ParityIds::SMI_NODE,
            locals: vec![
                Local {
                    role: LocalRole::Return,
                    ty: ParityIds::SMI_NODE,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: ParityIds::OPT_OPT_U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: ParityIds::U32,
                },
            ],
            blocks: vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: ParityIds::U32,
                            },
                            value: Rvalue::Use(Operand {
                                ty: ParityIds::U32,
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: u128::from(u32::MAX),
                                    width: IntWidth::W32,
                                }),
                            }),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: ParityIds::SMI_NODE,
                            },
                            value: Rvalue::Aggregate {
                                kind: AggregateKind::Adt {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 109,
                                    },
                                    variant: VariantIdx(0),
                                    active_field: None,
                                },
                                result: ParityIds::SMI_NODE,
                                operands: vec![
                                    Operand {
                                        ty: ParityIds::U32,
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(2),
                                            projection: Vec::new(),
                                            ty: ParityIds::U32,
                                        }),
                                    },
                                    Operand {
                                        ty: ParityIds::U32,
                                        kind: OperandKind::Constant(Constant::Scalar {
                                            bits: 0,
                                            width: IntWidth::W32,
                                        }),
                                    },
                                ],
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            }],
            exported: false,
        });
        let item_static = make_static_item(
            "part_a_static",
            202,
            interns_a,
            ParityIds::STATIC_HOLDER,
            ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }])]),
        );
        (item_a, item_static)
    }

    fn build_parity_part_b_item() -> LinkItem {
        let (mut interns_b, s_field_a) = build_parity_base_interns();
        let s_stat_link = interns_b.intern_str("part_a_static");
        make_fn_item(TestFnSpec {
            name: "part_b_fn",
            item_hash: 203,
            interns: Arc::new(interns_b),
            args: vec![
                ParityIds::MUT_ENUM,
                ParityIds::SMI_NODE,
                ParityIds::NEWTYPE_CAST,
            ],
            result: ParityIds::REF_STATIC_WRAP,
            locals: vec![
                Local {
                    role: LocalRole::Return,
                    ty: ParityIds::REF_STATIC_WRAP,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: ParityIds::MUT_ENUM,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: ParityIds::SMI_NODE,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: ParityIds::NEWTYPE_CAST,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: ParityIds::REF_MUT_ENUM,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: ParityIds::REF_SMI_NODE,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: ParityIds::NON_TRANSPARENT,
                },
            ],
            blocks: vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(4),
                                projection: Vec::new(),
                                ty: ParityIds::REF_MUT_ENUM,
                            },
                            value: Rvalue::Reference {
                                place: Place {
                                    local: LocalId(1),
                                    projection: Vec::new(),
                                    ty: ParityIds::MUT_ENUM,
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
                                ty: ParityIds::REF_SMI_NODE,
                            },
                            value: Rvalue::Reference {
                                place: Place {
                                    local: LocalId(2),
                                    projection: vec![Projection::Field {
                                        field: FieldIdx(1),
                                        ty: ParityIds::U32,
                                    }],
                                    ty: ParityIds::U32,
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
                                ty: ParityIds::NON_TRANSPARENT,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::Transmute,
                                value: Operand {
                                    ty: ParityIds::NEWTYPE_CAST,
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(3),
                                        projection: Vec::new(),
                                        ty: ParityIds::NEWTYPE_CAST,
                                    }),
                                },
                                result: ParityIds::NON_TRANSPARENT,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: ParityIds::REF_STATIC_WRAP,
                            },
                            value: Rvalue::Use(Operand {
                                ty: ParityIds::REF_STATIC_WRAP,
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
            exported: false,
        })
    }

    #[test]
    fn multi_partition_parity_matches_whole_program_specialize_table() {
        // Partition A: builds SmiNode with u32::MAX, holds StaticHolder static, uses NullNiche/
        // SentinelNiche/IntTag/Newtype/internal HostMap.
        let f_a = JsName::new("part_a_fn".to_owned());
        let s_a_name = JsName::new("part_a_static".to_owned());
        let (item_a, item_static) = build_parity_part_a_items();

        // Partition B: takes `&mut MUT_ENUM`, takes `&node.b` (disqualifying Smi field 1),
        // casts `NEWTYPE_CAST -> NON_TRANSPARENT`, and reads `StaticField(part_a_static, .a)`.
        let f_b = JsName::new("part_b_fn".to_owned());
        let item_b = build_parity_part_b_item();

        // Partition C: exported boundary item exposing `FnPtr(EXPORTED_ENUM -> ())` and
        // `HostHashMap<u32, MAP_VAL_EXP>`.
        let (interns_c, _) = build_parity_base_interns();
        let f_c = JsName::new("part_c_export".to_owned());
        let item_c = make_empty_fn_item(
            "part_c_export",
            204,
            Arc::new(interns_c),
            vec![ParityIds::FN_PTR_EXPORT, ParityIds::HOST_MAP_EXP],
            ParityIds::UNIT,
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
            part_plan.decisions.get(&ParityIds::OPT_U32),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1)
            })
        );
        assert_eq!(
            part_plan.decisions.get(&ParityIds::OPT_OPT_U32),
            Some(&SpecializedEnumRepr::SentinelNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
                some_field: FieldIdx(0),
            })
        );
        assert_eq!(
            part_plan.sentinel_none.as_ref().map(JsName::as_str),
            Some("$sn")
        );
        assert_eq!(
            part_plan.decisions.get(&ParityIds::OPT_UNIT),
            Some(&SpecializedEnumRepr::IntTag { fieldless: true })
        );
        assert!(part_plan
            .immutable_int_tag_enums
            .contains(&ParityIds::IMM_ENUM));
        assert!(
            !part_plan
                .immutable_int_tag_enums
                .contains(&ParityIds::MUT_ENUM),
            "cross-partition &mut borrow in Partition B must disqualify deep immutability"
        );
        assert_eq!(
            part_plan.newtype_erasures.get(&ParityIds::NEWTYPE_OK),
            Some(&TransparentField {
                field: FieldIdx(0),
                ty: ParityIds::U32
            })
        );
        assert!(
            !part_plan
                .newtype_erasures
                .contains_key(&ParityIds::NEWTYPE_CAST),
            "cross-partition Transmute against non-transparent struct must block newtype erasure"
        );
        assert!(
            !part_plan
                .newtype_erasures
                .contains_key(&ParityIds::STATIC_HOLDER),
            "cross-partition StaticField path must pin StaticHolder against newtype erasure"
        );
        assert!(
            !part_plan.decisions.contains_key(&ParityIds::EXPORTED_ENUM),
            "FnPtr signature edge under exported fn must protect t_exported_enum"
        );
        assert!(
            !part_plan
                .decisions
                .contains_key(&ParityIds::OPT_MAP_VAL_EXP),
            "exported HostHashMap in Partition C must exclude MapEntry's Option<V> in Partition A"
        );
        assert_eq!(
            part_plan.decisions.get(&ParityIds::OPT_MAP_VAL_INT),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1)
            }),
            "internal non-exported HostHashMap must keep full niche specialization"
        );
        assert_eq!(
            part_plan.smi_u32_fields,
            BTreeSet::from([(ParityIds::SMI_NODE, 0)]),
            "cross-partition &node.b must exclude field 1 while keeping field 0 as Smi"
        );
    }

    struct PodParityIds;
    impl PodParityIds {
        const UNIT: TypeId = TypeId(1);
        const U8: TypeId = TypeId(2);
        const ARR2: TypeId = TypeId(3);
        const INNER2: TypeId = TypeId(4);
        const OUTER4: TypeId = TypeId(5);
        const BYTES8: TypeId = TypeId(6);
        const SMALL4_REINTERP: TypeId = TypeId(7);
        const SMALL4_PLAIN: TypeId = TypeId(8);
        const EXPORTED8: TypeId = TypeId(9);
        const HOST8: TypeId = TypeId(10);
        const PTR_SMALL4: TypeId = TypeId(11);
        const PTR_U8: TypeId = TypeId(12);
    }

    fn build_pod_parity_interns() -> (Arc<Interns>, StrId) {
        let mut interns = Interns::new();
        let field_names: Vec<StrId> = ["f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7"]
            .into_iter()
            .map(|n| interns.intern_str(n))
            .collect();
        let s_inner = interns.intern_str("Inner2");
        let s_outer = interns.intern_str("Outer4");
        let s_b8 = interns.intern_str("Bytes8");
        let s_s4r = interns.intern_str("Small4Reinterp");
        let s_s4p = interns.intern_str("Small4Plain");
        let s_e8 = interns.intern_str("Exported8");
        let s_h8 = interns.intern_str("Host8");
        let s_rt = interns.intern_str("some_rt");

        let eight_u8: Vec<FieldDescriptor> = field_names
            .iter()
            .enumerate()
            .map(|(i, &s)| FieldDescriptor {
                key: FieldKey::Name(s),
                ty: PodParityIds::U8,
                offset: i as u64,
            })
            .collect();
        let four_u8 = eight_u8[..4].to_vec();
        let two_u8 = eight_u8[..2].to_vec();

        for d in [
            unit_desc(PodParityIds::UNIT),
            int_desc(PodParityIds::U8, false, IntWidth::W8),
            array_desc(PodParityIds::ARR2, PodParityIds::U8, 2, 2),
            struct_desc(
                PodParityIds::INNER2,
                301,
                s_inner,
                Vec::new(),
                two_u8,
                2,
                TestStructAttrs::default(),
            ),
            struct_desc(
                PodParityIds::OUTER4,
                302,
                s_outer,
                Vec::new(),
                vec![
                    FieldDescriptor {
                        key: FieldKey::Name(field_names[0]),
                        ty: PodParityIds::INNER2,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(field_names[1]),
                        ty: PodParityIds::ARR2,
                        offset: 2,
                    },
                ],
                4,
                TestStructAttrs::default(),
            ),
            struct_desc(
                PodParityIds::BYTES8,
                303,
                s_b8,
                Vec::new(),
                eight_u8.clone(),
                8,
                TestStructAttrs::default(),
            ),
            struct_desc(
                PodParityIds::SMALL4_REINTERP,
                304,
                s_s4r,
                Vec::new(),
                four_u8.clone(),
                4,
                TestStructAttrs::default(),
            ),
            struct_desc(
                PodParityIds::SMALL4_PLAIN,
                305,
                s_s4p,
                Vec::new(),
                four_u8,
                4,
                TestStructAttrs::default(),
            ),
            struct_desc(
                PodParityIds::EXPORTED8,
                306,
                s_e8,
                Vec::new(),
                eight_u8.clone(),
                8,
                TestStructAttrs::default(),
            ),
            struct_desc(
                PodParityIds::HOST8,
                307,
                s_h8,
                Vec::new(),
                eight_u8,
                8,
                TestStructAttrs::default(),
            ),
            raw_ptr_desc(PodParityIds::PTR_SMALL4, PodParityIds::SMALL4_REINTERP),
            raw_ptr_desc(PodParityIds::PTR_U8, PodParityIds::U8),
        ] {
            interns.types.insert(d);
        }
        (Arc::new(interns), s_rt)
    }

    fn build_pod_parity_mir_table() -> (BTreeMap<JsName, LinkItem>, [JsName; 3], StrId) {
        let (interns_a, _) = build_pod_parity_interns();
        let (interns_b, s_rt_b) = build_pod_parity_interns();

        let f_a = JsName::new("pod_a".to_owned());
        let item_a = make_empty_fn_item(
            "pod_a",
            310,
            interns_a,
            vec![
                PodParityIds::OUTER4,
                PodParityIds::BYTES8,
                PodParityIds::SMALL4_PLAIN,
            ],
            PodParityIds::UNIT,
            false,
        );

        let f_b = JsName::new("pod_b".to_owned());
        let item_b = make_fn_item(TestFnSpec {
            name: "pod_b",
            item_hash: 311,
            interns: interns_b.clone(),
            args: vec![PodParityIds::PTR_SMALL4, PodParityIds::HOST8],
            result: PodParityIds::UNIT,
            locals: vec![
                Local {
                    role: LocalRole::Return,
                    ty: PodParityIds::UNIT,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: PodParityIds::PTR_SMALL4,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: PodParityIds::HOST8,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: PodParityIds::PTR_U8,
                },
            ],
            blocks: vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: PodParityIds::PTR_U8,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PtrToPtr,
                                value: Operand {
                                    ty: PodParityIds::PTR_SMALL4,
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(1),
                                        projection: Vec::new(),
                                        ty: PodParityIds::PTR_SMALL4,
                                    }),
                                },
                                result: PodParityIds::PTR_U8,
                            },
                        },
                    }],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Runtime {
                            member: s_rt_b,
                            sysroot: true,
                        },
                        arguments: vec![Operand {
                            ty: PodParityIds::HOST8,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: PodParityIds::HOST8,
                            }),
                        }],
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: PodParityIds::UNIT,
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
            exported: false,
        });

        let f_exp = JsName::new("pod_exp".to_owned());
        let item_exp = make_empty_fn_item(
            "pod_exp",
            312,
            interns_b,
            vec![PodParityIds::EXPORTED8],
            PodParityIds::UNIT,
            true,
        );

        let mut table = BTreeMap::new();
        table.insert(f_a.clone(), item_a);
        table.insert(f_b.clone(), item_b);
        table.insert(f_exp.clone(), item_exp);
        (table, [f_a, f_b, f_exp], s_rt_b)
    }

    fn build_pod_parity_ssa_funcs(
        names: &[JsName; 3],
        s_rt_b: StrId,
    ) -> BTreeMap<JsName, Result<Func, crate::jir::decline::Decline>> {
        let mk_func = |item_hash: u64, args: Vec<TypeId>, values: Vec<TypeId>, ops: Vec<Op>| {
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
                    result: PodParityIds::UNIT,
                    abi: AbiSignature::default(),
                },
                values: fvals,
                cells: IndexVec::new(),
                blocks,
            }
        };

        let mut funcs = BTreeMap::new();
        funcs.insert(
            names[0].clone(),
            Ok(mk_func(
                310,
                vec![
                    PodParityIds::OUTER4,
                    PodParityIds::BYTES8,
                    PodParityIds::SMALL4_PLAIN,
                ],
                vec![
                    PodParityIds::OUTER4,
                    PodParityIds::BYTES8,
                    PodParityIds::SMALL4_PLAIN,
                ],
                Vec::new(),
            )),
        );
        funcs.insert(
            names[1].clone(),
            Ok(mk_func(
                311,
                vec![PodParityIds::PTR_SMALL4, PodParityIds::HOST8],
                vec![
                    PodParityIds::PTR_SMALL4,
                    PodParityIds::HOST8,
                    PodParityIds::PTR_U8,
                    PodParityIds::UNIT,
                ],
                vec![
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: PodParityIds::PTR_SMALL4,
                            to: PodParityIds::PTR_U8,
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
            )),
        );
        funcs.insert(
            names[2].clone(),
            Ok(mk_func(
                312,
                vec![PodParityIds::EXPORTED8],
                vec![PodParityIds::EXPORTED8],
                Vec::new(),
            )),
        );
        funcs
    }

    #[test]
    fn pod_flat_partition_facts_matches_pod_flat_analyze() {
        let (table, names, s_rt_b) = build_pod_parity_mir_table();
        let funcs = build_pod_parity_ssa_funcs(&names, s_rt_b);
        let [f_a, f_b, f_exp] = names;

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
            BTreeSet::from([
                PodParityIds::INNER2,
                PodParityIds::OUTER4,
                PodParityIds::BYTES8,
                PodParityIds::SMALL4_REINTERP,
            ])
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
            ref_field_edges: vec![(TypeId(2), TypeId(99))],
            tagged_int_payload_refs: vec![(TypeId(1), TypeId(2))],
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
            make_empty_fn_item("fn_a", 410, shared.clone(), vec![t_opt_a], t_unit, false),
        );
        table1.insert(
            f_b.clone(),
            make_empty_fn_item("fn_b", 411, shared.clone(), vec![t_opt_b], t_unit, false),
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
            make_empty_fn_item(
                "fn_b",
                411,
                shared.clone(),
                vec![t_opt_b, t_opt_opt_b],
                t_unit,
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
            make_empty_fn_item("fn_a", 410, shared, vec![t_opt_opt_a], t_unit, false),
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
                    TestStructAttrs::default(),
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
            make_fn_item(TestFnSpec {
                name,
                item_hash: hash,
                interns,
                args: vec![t_opt_u32, t_ref_opt],
                result: t_wrap,
                locals: vec![Local {
                    role: LocalRole::Return,
                    ty: t_wrap,
                }],
                blocks: vec![BasicBlock {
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
                                        width: IntWidth::W32,
                                    }]),
                                )),
                            }),
                        },
                    }],
                    terminator: Terminator::Return,
                }],
                exported: false,
            })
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
            Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
        );
        assert_eq!(subset_table[&f_a2].jir.body(), Some(&orig_a2_body));
        assert_eq!(
            subset_table[&f_b]
                .jir
                .interns()
                .unwrap()
                .types
                .enum_repr(t_opt_u32),
            Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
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
            two_pair_payload_enum_desc(t_imm, 602, s_v0, s_v1, s_f0, s_some, t_u32),
            two_pair_payload_enum_desc(t_mut, 603, s_v0, s_v1, s_f0, s_some, t_u32),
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
                make_empty_fn_item(&name, 700 + idx, shared.clone(), vec![t_exp], t_unit, true)
            } else if idx == 175 {
                make_fn_item(TestFnSpec {
                    name: &name,
                    item_hash: 700 + idx,
                    interns: shared.clone(),
                    args: vec![t_mut],
                    result: t_unit,
                    locals: vec![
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
                    blocks: vec![BasicBlock {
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
                    exported: false,
                })
            } else {
                make_empty_fn_item(
                    &name,
                    700 + idx,
                    shared.clone(),
                    vec![t_opt, t_imm],
                    t_unit,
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

        let caller_item = make_fn_item(TestFnSpec {
            name: "caller_a",
            item_hash: 820,
            interns: interns_a,
            args: vec![t_closure],
            result: t_unit,
            locals: vec![
                Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: t_closure,
                },
            ],
            blocks: vec![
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
            exported: false,
        });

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
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1)
            }),
            "opaque host closure's captured enum must stay specialized"
        );
        assert!(
            !part_plan.decisions.contains_key(&t_js_arg_opt),
            "opaque host closure's JS-crossing argument enum must remain pinned"
        );
    }

    struct DeadCguIds;
    impl DeadCguIds {
        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const LIVE_OPT: TypeId = TypeId(3);
        const MAP_VAL_LIVE: TypeId = TypeId(4);
        const OPT_MAP_VAL_LIVE: TypeId = TypeId(5);
        const HOST_MAP_LIVE: TypeId = TypeId(6);
        const MAP_ENTRY_LIVE: TypeId = TypeId(7);
        const DEAD_U16: TypeId = TypeId(100);
        const DEAD_OPT: TypeId = TypeId(101);
        const DEAD_REPR_C: TypeId = TypeId(102);
        const DEAD_UNSAFE_CELL: TypeId = TypeId(103);
        const DEAD_FN_PTR: TypeId = TypeId(104);
        const DEAD_FN_ARG: TypeId = TypeId(105);
        const DEAD_MAP_VAL: TypeId = TypeId(106);
        const DEAD_OPT_MAP_VAL: TypeId = TypeId(107);
        const DEAD_MAP_ENTRY: TypeId = TypeId(108);
        const DEAD_EXPORT_SCHEMA: TypeId = TypeId(109);
        const DEAD_INCOMPLETE: TypeId = TypeId(110);
        const DEAD_MISSING_CHILD: TypeId = TypeId(111);
    }

    fn build_dead_cgu_interns() -> Arc<Interns> {
        use mires_object::jir::types::{ExportSchema, NominalAbi};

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
            inputs: vec![DeadCguIds::DEAD_FN_ARG],
            output: DeadCguIds::UNIT,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });

        let single_val_field = |ty: TypeId| {
            vec![FieldDescriptor {
                key: FieldKey::Name(s_value),
                ty,
                offset: 0,
            }]
        };
        for d in [
            unit_desc(DeadCguIds::UNIT),
            int_desc(DeadCguIds::U32, false, IntWidth::W32),
            option_desc(
                DeadCguIds::LIVE_OPT,
                901,
                DeadCguIds::U32,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            int_desc(DeadCguIds::MAP_VAL_LIVE, true, IntWidth::W32),
            option_desc(
                DeadCguIds::OPT_MAP_VAL_LIVE,
                902,
                DeadCguIds::MAP_VAL_LIVE,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            struct_desc(
                DeadCguIds::HOST_MAP_LIVE,
                903,
                s_hmap,
                vec![DeadCguIds::U32, DeadCguIds::MAP_VAL_LIVE],
                single_val_field(DeadCguIds::U32),
                4,
                TestStructAttrs {
                    boundary_kind: StructBoundaryKind::HostHashMap,
                    ..TestStructAttrs::default()
                },
            ),
            struct_desc(
                DeadCguIds::MAP_ENTRY_LIVE,
                904,
                s_mentry,
                vec![DeadCguIds::MAP_VAL_LIVE],
                single_val_field(DeadCguIds::OPT_MAP_VAL_LIVE),
                8,
                TestStructAttrs {
                    boundary: PinnedBoundary::Host,
                    ..TestStructAttrs::default()
                },
            ),
            // Dead types from sibling/unreachable items sharing the same `Interns`.
            int_desc(DeadCguIds::DEAD_U16, false, IntWidth::W16),
            option_desc(
                DeadCguIds::DEAD_OPT,
                910,
                DeadCguIds::DEAD_U16,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            struct_desc(
                DeadCguIds::DEAD_REPR_C,
                911,
                s_repr_c,
                Vec::new(),
                vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: DeadCguIds::DEAD_U16,
                    offset: 0,
                }],
                2,
                TestStructAttrs {
                    abi: NominalAbi::C,
                    ..TestStructAttrs::default()
                },
            ),
            struct_desc(
                DeadCguIds::DEAD_UNSAFE_CELL,
                912,
                s_ucell,
                vec![DeadCguIds::DEAD_U16],
                single_val_field(DeadCguIds::DEAD_U16),
                2,
                TestStructAttrs::default(),
            ),
            int_desc(DeadCguIds::DEAD_FN_ARG, true, IntWidth::W16),
            TypeDescriptor {
                id: DeadCguIds::DEAD_FN_PTR,
                name: None,
                kind: TypeKind::FnPtr { sig: dead_sig },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: base_js(DeadCguIds::DEAD_FN_PTR, false),
            },
            int_desc(DeadCguIds::DEAD_MAP_VAL, false, IntWidth::W8),
            option_desc(
                DeadCguIds::DEAD_OPT_MAP_VAL,
                913,
                DeadCguIds::DEAD_MAP_VAL,
                s_none,
                s_some,
                s_f0,
                BoundaryKind::Option,
            ),
            struct_desc(
                DeadCguIds::DEAD_MAP_ENTRY,
                914,
                s_mentry,
                vec![DeadCguIds::DEAD_MAP_VAL],
                single_val_field(DeadCguIds::DEAD_OPT_MAP_VAL),
                4,
                TestStructAttrs {
                    boundary: PinnedBoundary::Host,
                    ..TestStructAttrs::default()
                },
            ),
            struct_desc(
                DeadCguIds::DEAD_EXPORT_SCHEMA,
                915,
                s_exp,
                Vec::new(),
                single_val_field(DeadCguIds::DEAD_U16),
                2,
                TestStructAttrs::default(),
            ),
            struct_desc(
                DeadCguIds::DEAD_INCOMPLETE,
                916,
                s_incomp,
                Vec::new(),
                single_val_field(DeadCguIds::DEAD_MISSING_CHILD),
                4,
                TestStructAttrs::default(),
            ),
        ] {
            interns.types.insert(d);
        }
        interns.intern_export_schema(DeadCguIds::DEAD_EXPORT_SCHEMA, ExportSchema::empty());
        Arc::new(interns)
    }

    #[test]
    fn dead_cgu_descriptors_and_flags_are_pruned_while_preserving_map_entry_options() {
        let shared = build_dead_cgu_interns();

        let f_live = JsName::new("live_fn".to_owned());
        let f_exp = JsName::new("exp_map_fn".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            f_live.clone(),
            make_empty_fn_item(
                "live_fn",
                920,
                shared.clone(),
                vec![DeadCguIds::LIVE_OPT],
                DeadCguIds::UNIT,
                false,
            ),
        );
        table.insert(
            f_exp.clone(),
            make_empty_fn_item(
                "exp_map_fn",
                921,
                shared,
                vec![DeadCguIds::HOST_MAP_LIVE],
                DeadCguIds::UNIT,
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
            BTreeSet::from([DeadCguIds::UNIT, DeadCguIds::U32, DeadCguIds::LIVE_OPT]),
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
                DeadCguIds::UNIT,
                DeadCguIds::U32,
                DeadCguIds::MAP_VAL_LIVE,
                DeadCguIds::OPT_MAP_VAL_LIVE,
                DeadCguIds::HOST_MAP_LIVE,
            ]),
            "MapEntry<V>'s Option<V> must be retained when V is reachable, while dead CGU types stay pruned"
        );
        assert_eq!(
            facts_exp.map_entry_options,
            vec![(DeadCguIds::MAP_VAL_LIVE, DeadCguIds::OPT_MAP_VAL_LIVE)]
        );
        assert!(facts_exp.fn_sig_edges.is_empty());
        assert!(facts_exp.pod_flat_disqualified.is_empty());
        assert!(facts_exp
            .pod_flat_boundary_seeds
            .contains(&DeadCguIds::HOST_MAP_LIVE));
        assert!(!facts_exp
            .pod_flat_boundary_seeds
            .contains(&DeadCguIds::DEAD_EXPORT_SCHEMA));

        // Verify global solve keeps `LIVE_OPT` specialized and excludes `OPT_MAP_VAL_LIVE`.
        let (plan, _) = solve_repr_plans_from_partition_facts(
            &[&facts_live, &facts_exp],
            &BTreeSet::new(),
            &opts,
        );
        assert_eq!(
            plan.decisions.get(&DeadCguIds::LIVE_OPT),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            })
        );
        assert!(!plan.decisions.contains_key(&DeadCguIds::OPT_MAP_VAL_LIVE));
        assert!(!plan.decisions.contains_key(&DeadCguIds::DEAD_OPT));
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
            TestStructAttrs::default(),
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
            TestStructAttrs::default(),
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
            TestStructAttrs::default(),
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
                TestStructAttrs::default(),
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
            let item = make_fn_item(TestFnSpec {
                name: &name,
                item_hash: 2000 + p,
                interns: p_interns,
                args: vec![t_opt, t_wrap],
                result: t_unit,
                locals: vec![Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                }],
                blocks: vec![BasicBlock {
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
                                        width: IntWidth::W32,
                                    }]),
                                )),
                            }),
                        },
                    }],
                    terminator: Terminator::Return,
                }],
                exported: false,
            });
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

    struct HostBoxIds;
    impl HostBoxIds {
        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const JS: TypeId = TypeId(3);
        const HANDLE: TypeId = TypeId(4);
        const BOX_ENUM: TypeId = TypeId(10);
        const CAP_ENUM: TypeId = TypeId(11);
        const EXP_ENUM: TypeId = TypeId(12);
        const UNOFF_BOX_ENUM: TypeId = TypeId(13);
        const CB_OK_ENUM: TypeId = TypeId(14);
        const CB_BAD_ENUM: TypeId = TypeId(15);
        const RAW_ENUM: TypeId = TypeId(16);
        const OPAQUE_TO_ENUM: TypeId = TypeId(17);
        const OPAQUE_FROM_ENUM: TypeId = TypeId(18);
        const HOSTBOX_BOX: TypeId = TypeId(20);
        const HOSTBOX_EXP: TypeId = TypeId(21);
        const HOSTBOX_UNOFF: TypeId = TypeId(22);
        const PHANTOM_EXP: TypeId = TypeId(23);
        const REF_BOX_ENUM: TypeId = TypeId(24);
        const CL_BOXREF: TypeId = TypeId(30);
        const CL_CB_OK: TypeId = TypeId(31);
        const CL_CB_BAD: TypeId = TypeId(32);
    }

    struct HostBoxMarkerStrs {
        boxnew: StrId,
        boxref: StrId,
        cb1: StrId,
        rawtojs: StrId,
        opaquetojs: StrId,
        opaquefromjs: StrId,
    }

    fn build_host_box_interns() -> (Arc<Interns>, HostBoxMarkerStrs) {
        use mires_object::jir::types::DropKind;

        let mut interns = Interns::new();
        let s_v0 = interns.intern_str("Alpha");
        let s_v1 = interns.intern_str("Beta");
        let s_f0 = interns.intern_str("_0");
        let s_handle = interns.intern_str("HostHandle");
        let s_phantom = interns.intern_str("PhantomData");
        let s_hostbox = interns.intern_str("HostBox");
        let markers = HostBoxMarkerStrs {
            boxnew: interns.intern_str("mires.host.boxnew"),
            boxref: interns.intern_str("mires.host.boxref"),
            cb1: interns.intern_str("mires.host.callback1"),
            rawtojs: interns.intern_str("mires.host.rawtojs"),
            opaquetojs: interns.intern_str("mires.host.opaquetojs"),
            opaquefromjs: interns.intern_str("mires.host.opaquefromjs"),
        };

        let mut d_handle = struct_desc(
            HostBoxIds::HANDLE,
            900,
            s_handle,
            Vec::new(),
            vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: HostBoxIds::U32,
                offset: 0,
            }],
            4,
            TestStructAttrs {
                boundary: PinnedBoundary::Host,
                ..TestStructAttrs::default()
            },
        );
        d_handle.js.is_indirect = false;

        let mk_hostbox = |id: TypeId, def_hash: u64, inner: TypeId, phantom: Option<TypeId>| {
            let mut fields = vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: HostBoxIds::HANDLE,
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
                TestStructAttrs {
                    boundary: PinnedBoundary::Host,
                    boundary_kind: StructBoundaryKind::HostBox,
                    ..TestStructAttrs::default()
                },
            );
            d.js.transparent = Some(TransparentField {
                field: FieldIdx(0),
                ty: HostBoxIds::HANDLE,
            });
            d.js.peeled = HostBoxIds::HANDLE;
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

        let mut d_unoff_box_enum = two_payload_enum_desc(
            HostBoxIds::UNOFF_BOX_ENUM,
            913,
            s_v0,
            s_v1,
            s_f0,
            HostBoxIds::U32,
        );
        d_unoff_box_enum.layout.drop = DropKind::Own;

        for d in [
            unit_desc(HostBoxIds::UNIT),
            int_desc(HostBoxIds::U32, false, IntWidth::W32),
            int_desc(HostBoxIds::JS, false, IntWidth::W32),
            d_handle,
            two_payload_enum_desc(HostBoxIds::BOX_ENUM, 910, s_v0, s_v1, s_f0, HostBoxIds::U32),
            two_payload_enum_desc(HostBoxIds::CAP_ENUM, 911, s_v0, s_v1, s_f0, HostBoxIds::U32),
            two_payload_enum_desc(HostBoxIds::EXP_ENUM, 912, s_v0, s_v1, s_f0, HostBoxIds::U32),
            d_unoff_box_enum,
            two_payload_enum_desc(
                HostBoxIds::CB_OK_ENUM,
                914,
                s_v0,
                s_v1,
                s_f0,
                HostBoxIds::U32,
            ),
            two_payload_enum_desc(
                HostBoxIds::CB_BAD_ENUM,
                915,
                s_v0,
                s_v1,
                s_f0,
                HostBoxIds::U32,
            ),
            two_payload_enum_desc(HostBoxIds::RAW_ENUM, 916, s_v0, s_v1, s_f0, HostBoxIds::U32),
            two_payload_enum_desc(
                HostBoxIds::OPAQUE_TO_ENUM,
                917,
                s_v0,
                s_v1,
                s_f0,
                HostBoxIds::U32,
            ),
            two_payload_enum_desc(
                HostBoxIds::OPAQUE_FROM_ENUM,
                918,
                s_v0,
                s_v1,
                s_f0,
                HostBoxIds::U32,
            ),
            struct_desc(
                HostBoxIds::PHANTOM_EXP,
                923,
                s_phantom,
                vec![HostBoxIds::EXP_ENUM],
                Vec::new(),
                0,
                TestStructAttrs::default(),
            ),
            mk_hostbox(HostBoxIds::HOSTBOX_BOX, 920, HostBoxIds::BOX_ENUM, None),
            mk_hostbox(
                HostBoxIds::HOSTBOX_EXP,
                921,
                HostBoxIds::EXP_ENUM,
                Some(HostBoxIds::PHANTOM_EXP),
            ),
            mk_hostbox(
                HostBoxIds::HOSTBOX_UNOFF,
                922,
                HostBoxIds::UNOFF_BOX_ENUM,
                None,
            ),
            ref_desc(
                HostBoxIds::REF_BOX_ENUM,
                HostBoxIds::BOX_ENUM,
                false,
                PointerForm::Thin,
            ),
            mk_closure(
                HostBoxIds::CL_BOXREF,
                930,
                vec![HostBoxIds::CAP_ENUM],
                false,
            ),
            mk_closure(
                HostBoxIds::CL_CB_OK,
                931,
                vec![HostBoxIds::CB_OK_ENUM],
                true,
            ),
            mk_closure(
                HostBoxIds::CL_CB_BAD,
                932,
                vec![HostBoxIds::CB_BAD_ENUM],
                true,
            ),
        ] {
            interns.types.insert(d);
        }
        (Arc::new(interns), markers)
    }

    fn build_host_box_items(
        shared: &Arc<Interns>,
        markers: HostBoxMarkerStrs,
    ) -> [(&'static str, LinkItem); 8] {
        use mires_object::jir::semantic::DropGlueLoop;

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
            let mut item = make_empty_fn_item(name, def_hash, shared.clone(), args, result, false);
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

        let caller = make_fn_item(TestFnSpec {
            name: "caller_hostbox",
            item_hash: 950,
            interns: shared.clone(),
            args: Vec::new(),
            result: HostBoxIds::UNIT,
            locals: vec![Local {
                role: LocalRole::Return,
                ty: HostBoxIds::UNIT,
            }],
            blocks: vec![
                mk_marker(
                    0,
                    markers.boxnew,
                    vec![HostBoxIds::BOX_ENUM],
                    HostBoxIds::HOSTBOX_BOX,
                ),
                mk_marker(
                    1,
                    markers.boxref,
                    vec![HostBoxIds::HOSTBOX_BOX, HostBoxIds::CL_BOXREF],
                    HostBoxIds::U32,
                ),
                mk_marker(
                    2,
                    markers.boxnew,
                    vec![HostBoxIds::UNOFF_BOX_ENUM],
                    HostBoxIds::HOSTBOX_UNOFF,
                ),
                mk_marker(3, markers.cb1, vec![HostBoxIds::CL_CB_OK], HostBoxIds::JS),
                mk_marker(4, markers.cb1, vec![HostBoxIds::CL_CB_BAD], HostBoxIds::JS),
                mk_marker(
                    5,
                    markers.rawtojs,
                    vec![HostBoxIds::RAW_ENUM],
                    HostBoxIds::JS,
                ),
                mk_marker(
                    6,
                    markers.opaquetojs,
                    vec![HostBoxIds::OPAQUE_TO_ENUM],
                    HostBoxIds::JS,
                ),
                mk_marker(
                    7,
                    markers.opaquefromjs,
                    vec![HostBoxIds::JS],
                    HostBoxIds::OPAQUE_FROM_ENUM,
                ),
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
            exported: false,
        });
        let exported_box_fn = make_empty_fn_item(
            "exported_hostbox",
            951,
            shared.clone(),
            vec![HostBoxIds::HOSTBOX_EXP],
            HostBoxIds::HOSTBOX_EXP,
            true,
        );

        [
            ("caller_hostbox", caller),
            ("exported_hostbox", exported_box_fn),
            (
                "cl_boxref_fn",
                mk_inst_fn(
                    "cl_boxref_fn",
                    930,
                    HostBoxIds::CL_BOXREF.0,
                    vec![HostBoxIds::CL_BOXREF, HostBoxIds::REF_BOX_ENUM],
                    HostBoxIds::U32,
                    BodySemantic::Ordinary,
                ),
            ),
            (
                "cl_cb_ok_fn",
                mk_inst_fn(
                    "cl_cb_ok_fn",
                    931,
                    HostBoxIds::CL_CB_OK.0,
                    vec![HostBoxIds::CL_CB_OK, HostBoxIds::JS],
                    HostBoxIds::JS,
                    BodySemantic::Ordinary,
                ),
            ),
            (
                "drop_cb_ok",
                mk_inst_fn(
                    "drop_cb_ok",
                    941,
                    HostBoxIds::CL_CB_OK.0,
                    vec![HostBoxIds::CL_CB_OK],
                    HostBoxIds::UNIT,
                    BodySemantic::DropGlue {
                        ty: HostBoxIds::CL_CB_OK,
                        loop_bound: DropGlueLoop::General,
                    },
                ),
            ),
            (
                "cl_cb_bad_fn",
                mk_inst_fn(
                    "cl_cb_bad_fn",
                    932,
                    HostBoxIds::CL_CB_BAD.0,
                    vec![HostBoxIds::CL_CB_BAD, HostBoxIds::JS],
                    HostBoxIds::JS,
                    BodySemantic::Ordinary,
                ),
            ),
            (
                "drop_cb_bad",
                mk_inst_fn(
                    "drop_cb_bad",
                    942,
                    HostBoxIds::CL_CB_BAD.0,
                    vec![HostBoxIds::CL_CB_BAD],
                    HostBoxIds::UNIT,
                    BodySemantic::DropGlue {
                        ty: HostBoxIds::CL_CB_BAD,
                        loop_bound: DropGlueLoop::General,
                    },
                ),
            ),
            (
                "drop_unoff_box",
                mk_inst_fn(
                    "drop_unoff_box",
                    943,
                    HostBoxIds::UNOFF_BOX_ENUM.0,
                    vec![HostBoxIds::UNOFF_BOX_ENUM],
                    HostBoxIds::UNIT,
                    BodySemantic::DropGlue {
                        ty: HostBoxIds::UNOFF_BOX_ENUM,
                        loop_bound: DropGlueLoop::General,
                    },
                ),
            ),
        ]
    }

    #[test]
    fn host_box_markers_and_callback_drop_preserve_int_tag_and_fail_closed() {
        let (shared, markers) = build_host_box_interns();
        let all_items = build_host_box_items(&shared, markers);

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

        assert!(
            matches!(
                part_plan.decisions.get(&HostBoxIds::BOX_ENUM),
                Some(SpecializedEnumRepr::TaggedInt(_))
            ),
            "HostBox::new boxed enum must specialize to TaggedInt, got {:?}",
            part_plan.decisions.get(&HostBoxIds::BOX_ENUM)
        );
        assert!(
            matches!(
                part_plan.decisions.get(&HostBoxIds::CAP_ENUM),
                Some(SpecializedEnumRepr::TaggedInt(_))
            ),
            "HostBox::with_ref_fn closure-captured enum must specialize to TaggedInt, got {:?}",
            part_plan.decisions.get(&HostBoxIds::CAP_ENUM)
        );
        assert!(
            matches!(
                part_plan.decisions.get(&HostBoxIds::EXP_ENUM),
                Some(SpecializedEnumRepr::TaggedInt(_))
            ),
            "exported HostBox<T> must not transitively taint T with EXPORTED/HOST_BOUNDARY, got {:?}",
            part_plan.decisions.get(&HostBoxIds::EXP_ENUM)
        );
        assert!(
            matches!(
                part_plan.decisions.get(&HostBoxIds::CB_OK_ENUM),
                Some(SpecializedEnumRepr::TaggedInt(_))
            ),
            "Callback1 closure with offered drop glue must keep captured enum specialized, got {:?}",
            part_plan.decisions.get(&HostBoxIds::CB_OK_ENUM)
        );
        assert!(
            !part_plan
                .decisions
                .contains_key(&HostBoxIds::UNOFF_BOX_ENUM),
            "HostBox::new with unoffered drop glue must fail closed and pin T"
        );
        assert!(
            !part_plan.decisions.contains_key(&HostBoxIds::CB_BAD_ENUM),
            "Callback1 with unoffered drop glue must fail closed and pin captured enum"
        );
        assert!(
            !part_plan.decisions.contains_key(&HostBoxIds::RAW_ENUM),
            "mires.host.rawtojs must NOT be treated as repr-opaque and must pin its argument"
        );
        assert!(
            matches!(
                part_plan.decisions.get(&HostBoxIds::OPAQUE_TO_ENUM),
                Some(SpecializedEnumRepr::TaggedInt(_))
            ),
            "mires.host.opaquetojs must be repr-opaque and preserve specialization on its argument, got {:?}",
            part_plan.decisions.get(&HostBoxIds::OPAQUE_TO_ENUM)
        );
        assert!(
            matches!(
                part_plan.decisions.get(&HostBoxIds::OPAQUE_FROM_ENUM),
                Some(SpecializedEnumRepr::TaggedInt(_))
            ),
            "mires.host.opaquefromjs must be repr-opaque and preserve specialization on its return type, got {:?}",
            part_plan.decisions.get(&HostBoxIds::OPAQUE_FROM_ENUM)
        );
    }

    #[test]
    fn weak_getrandom_foreign_call_still_pins_result_enum_to_tag() {
        let mut interns = Interns::new();
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_f0 = interns.intern_str("_0");
        let s_sym = interns.intern_str("__getrandom_v03_custom");

        const T_UNIT: TypeId = TypeId(1);
        const T_U32: TypeId = TypeId(2);
        const T_RES: TypeId = TypeId(3);

        for d in [
            unit_desc(T_UNIT),
            int_desc(T_U32, false, IntWidth::W32),
            two_payload_enum_desc(T_RES, 960, s_ok, s_err, s_f0, T_U32),
        ] {
            interns.types.insert(d);
        }
        let shared = Arc::new(interns);

        let caller = make_fn_item(TestFnSpec {
            name: "caller_getrandom",
            item_hash: 961,
            interns: shared,
            args: Vec::new(),
            result: T_UNIT,
            locals: vec![Local {
                role: LocalRole::Return,
                ty: T_UNIT,
            }],
            blocks: vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Foreign {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 962,
                            },
                            symbol: s_sym,
                        },
                        arguments: vec![
                            Operand {
                                ty: T_U32,
                                kind: OperandKind::Move(Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: T_U32,
                                }),
                            },
                            Operand {
                                ty: T_U32,
                                kind: OperandKind::Move(Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: T_U32,
                                }),
                            },
                        ],
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: T_RES,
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
            exported: false,
        });

        let weak_stub = LinkItem {
            name: JsName::new("__getrandom_v03_custom".to_owned()),
            kind: ItemKind::Fn,
            js: "function __getrandom_v03_custom(a,b){const c=__rt.js_getrandom_bytes(a,b);return c===0?{TAG:\"Ok\",_0:void 0}:{TAG:\"Err\",_0:{_0:c}}}\n".to_owned(),
            refs: BTreeSet::from([JsName::new(crate::link::SHIM_NAMESPACE.to_owned())]),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "mires weak fallback for `__getrandom_v03_custom`".to_owned(),
            crate_name: "generated".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        let mut table = BTreeMap::new();
        table.insert(JsName::new("caller_getrandom".to_owned()), caller);
        table.insert(weak_stub.name.clone(), weak_stub);
        let reachable = vec![
            JsName::new("caller_getrandom".to_owned()),
            JsName::new("__getrandom_v03_custom".to_owned()),
        ];
        // Weak fallback stub has no JIR body and is NOT offered to the JIR lane.
        let offered = vec![JsName::new("caller_getrandom".to_owned())];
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
        assert!(
            !part_plan.decisions.contains_key(&T_RES),
            "Callee::Foreign to weak __getrandom_v03_custom must pin Result<(), Error> to EnumRepr::Tag"
        );
    }

    struct ImmutStructParityIds;
    impl ImmutStructParityIds {
        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const IMMUT: TypeId = TypeId(3);
        const TUP: TypeId = TypeId(4);
        const OUTER: TypeId = TypeId(5);
        const OPT_IMMUT: TypeId = TypeId(6);
        const MUT: TypeId = TypeId(7);
        const REF_MUT: TypeId = TypeId(8);
        const ID_MUT: TypeId = TypeId(9);
        const REF_ID_MUT: TypeId = TypeId(10);
    }

    fn build_immutable_struct_parity_table() -> (BTreeMap<JsName, LinkItem>, JsName, JsName) {
        type I = ImmutStructParityIds;
        let mut interns = Interns::new();
        let s_immut = interns.intern_str("ImmutPair");
        let s_outer = interns.intern_str("OuterImmut");
        let s_mut = interns.intern_str("MutPair");
        let s_id_mut = interns.intern_str("IdMutPair");
        let s_a = interns.intern_str("a");
        let s_b = interns.intern_str("b");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");

        let mk_pair = |id: TypeId, hash: u64, name: StrId, f0: TypeId, f1: TypeId| {
            let mut d = struct_desc(
                id,
                hash,
                name,
                Vec::new(),
                vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_a),
                        ty: f0,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_b),
                        ty: f1,
                        offset: 4,
                    },
                ],
                8,
                TestStructAttrs::default(),
            );
            d.js.needs_clone = true;
            d
        };
        let mut d_tup = TypeDescriptor {
            id: I::TUP,
            name: None,
            kind: TypeKind::Tuple(vec![I::U32, I::IMMUT]),
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: base_js(I::TUP, true),
        };
        d_tup.js.needs_clone = true;

        let mut opt_js = base_js(I::OPT_IMMUT, true);
        opt_js.needs_clone = true;
        opt_js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        let d_opt = TypeDescriptor {
            id: I::OPT_IMMUT,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 970,
                },
                args: vec![I::IMMUT],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: I::IMMUT,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: opt_js,
        };

        for d in [
            unit_desc(I::UNIT),
            int_desc(I::U32, false, IntWidth::W32),
            mk_pair(I::IMMUT, 971, s_immut, I::U32, I::U32),
            d_tup,
            mk_pair(I::OUTER, 972, s_outer, I::IMMUT, I::TUP),
            d_opt,
            mk_pair(I::MUT, 973, s_mut, I::U32, I::U32),
            ref_desc(I::REF_MUT, I::MUT, true, PointerForm::Thin),
            mk_pair(I::ID_MUT, 974, s_id_mut, I::U32, I::U32),
            ref_desc(I::REF_ID_MUT, I::ID_MUT, false, PointerForm::Thin),
        ] {
            interns.types.insert(d);
        }
        let shared = Arc::new(interns);
        let u32_zero = Operand {
            ty: I::U32,
            kind: OperandKind::Constant(Constant::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
        };
        let bare = |l: u32, ty: TypeId| Place {
            local: LocalId(l),
            projection: Vec::new(),
            ty,
        };
        let mk_stmt = |kind: StatementKind| Statement { kind };

        let p1_fn = make_fn_item(TestFnSpec {
            name: "part1_reader",
            item_hash: 975,
            interns: shared.clone(),
            args: vec![I::OUTER, I::OPT_IMMUT],
            result: I::UNIT,
            locals: vec![
                Local {
                    role: LocalRole::Return,
                    ty: I::UNIT,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: I::OUTER,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: I::OPT_IMMUT,
                },
            ],
            blocks: vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }],
            exported: false,
        });
        let p2_fn = make_fn_item(TestFnSpec {
            name: "part2_mutator",
            item_hash: 976,
            interns: shared,
            args: Vec::new(),
            result: I::UNIT,
            locals: vec![
                Local {
                    role: LocalRole::Return,
                    ty: I::UNIT,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: I::MUT,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: I::REF_MUT,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: I::ID_MUT,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: I::REF_ID_MUT,
                },
            ],
            blocks: vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    mk_stmt(StatementKind::Assign {
                        destination: bare(2, I::REF_MUT),
                        value: Rvalue::Reference {
                            place: bare(1, I::MUT),
                            kind: BorrowKind::Mutable,
                        },
                    }),
                    mk_stmt(StatementKind::Assign {
                        destination: bare(3, I::ID_MUT),
                        value: Rvalue::Aggregate {
                            kind: AggregateKind::Adt {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 974,
                                },
                                variant: VariantIdx(0),
                                active_field: None,
                            },
                            result: I::ID_MUT,
                            operands: vec![u32_zero.clone(), u32_zero.clone()],
                        },
                    }),
                    mk_stmt(StatementKind::Assign {
                        destination: bare(4, I::REF_ID_MUT),
                        value: Rvalue::Reference {
                            place: bare(3, I::ID_MUT),
                            kind: BorrowKind::Shared,
                        },
                    }),
                    mk_stmt(StatementKind::Assign {
                        destination: bare(3, I::ID_MUT),
                        value: Rvalue::Aggregate {
                            kind: AggregateKind::Adt {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 974,
                                },
                                variant: VariantIdx(0),
                                active_field: None,
                            },
                            result: I::ID_MUT,
                            operands: vec![u32_zero.clone(), u32_zero],
                        },
                    }),
                ],
                terminator: Terminator::Return,
            }],
            exported: false,
        });

        let n1 = JsName::new("part1_reader".to_owned());
        let n2 = JsName::new("part2_mutator".to_owned());
        let mut table = BTreeMap::new();
        table.insert(n1.clone(), p1_fn);
        table.insert(n2.clone(), p2_fn);
        (table, n1, n2)
    }

    #[test]
    fn immutable_structs_thin_lto_parity_and_slice_hash_sensitivity() {
        type I = ImmutStructParityIds;
        let (table, n1, n2) = build_immutable_struct_parity_table();
        let reachable = vec![n1.clone(), n2.clone()];
        let offered_set: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
        let opts = speed_opts();

        let mut mono_table = table.clone();
        let whole_plan = specialize_table(
            &mut mono_table,
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &opts,
        );

        let ids = build_items_by_id(&table);
        let dg = build_drop_glue_by_ty(&table);
        let f1 = scan_partition_repr_facts(
            &table,
            std::slice::from_ref(&n1),
            &offered_set,
            &ids,
            &dg,
            &opts,
        );
        let f2 = scan_partition_repr_facts(
            &table,
            std::slice::from_ref(&n2),
            &offered_set,
            &ids,
            &dg,
            &opts,
        );
        let rt1 = PartitionReprFacts::from_wire_bytes(&f1.to_wire_bytes()).unwrap();
        let rt2 = PartitionReprFacts::from_wire_bytes(&f2.to_wire_bytes()).unwrap();
        let (part_plan, pod_plan) =
            solve_repr_plans_from_partition_facts(&[&rt1, &rt2], &BTreeSet::new(), &opts);

        assert_eq!(part_plan, whole_plan);
        assert!(part_plan.immutable_structs.contains(&I::IMMUT));
        assert!(part_plan.immutable_structs.contains(&I::TUP));
        assert!(part_plan.immutable_structs.contains(&I::OUTER));
        assert!(!part_plan.immutable_structs.contains(&I::MUT));
        assert!(!part_plan.immutable_structs.contains(&I::ID_MUT));

        let mut subset_table = table.clone();
        apply_enum_plan_to_subset(&mut subset_table, std::slice::from_ref(&n1), &part_plan);
        let p1_types = &subset_table[&n1].jir.interns().unwrap().types;
        assert!(!p1_types.needs_clone(I::IMMUT));
        assert!(!p1_types.needs_clone(I::TUP));
        assert!(!p1_types.needs_clone(I::OUTER));
        assert!(!p1_types.needs_clone(I::OPT_IMMUT));
        assert!(p1_types.needs_clone(I::MUT));
        assert!(p1_types.needs_clone(I::ID_MUT));

        // Cache-slice hash must change when a referenced struct joins/leaves `immutable_structs`,
        // and stay unchanged when an unreferenced struct is inserted.
        let slice_hash = |facts: &PartitionReprFacts, ep: &EnumReprPlan| {
            let mut h = Hasher128::new();
            hash_partition_repr_slice(&mut h, facts, ep, &pod_plan);
            h.finish()
        };
        let h_base = slice_hash(&rt1, &part_plan);
        let mut plan_without_immut = part_plan.clone();
        plan_without_immut.immutable_structs.remove(&I::IMMUT);
        assert_ne!(
            h_base,
            slice_hash(&rt1, &plan_without_immut),
            "hash_partition_repr_slice must depend on referenced immutable_structs"
        );
        let mut plan_with_unrelated = part_plan;
        plan_with_unrelated.immutable_structs.insert(TypeId(99_999));
        assert_eq!(
            h_base,
            slice_hash(&rt1, &plan_with_unrelated),
            "unreferenced immutable_structs must not perturb partition slice hash"
        );
        let empty_plan = EnumReprPlan::default();
        let mut unrelated_only = EnumReprPlan::default();
        unrelated_only.immutable_structs.insert(TypeId(99_999));
        assert_eq!(
            slice_hash(&rt1, &empty_plan),
            slice_hash(&rt1, &unrelated_only),
            "empty plan and unrelated-only plan must hash identically"
        );
    }

    #[expect(
        clippy::too_many_lines,
        reason = "multi-partition ThinLTO parity fixture builds interns and items inline"
    )]
    #[test]
    fn opaque_handle_host_try_and_fndef_callback_thin_lto_parity() {
        use mires_object::jir::types::{
            DropKind, HeapAllocator, SigAbi, SigDescriptor, StructCandidate,
        };

        let mut interns = Interns::new();
        let s_ptr = interns.intern_str("ptr");
        let s_ph = interns.intern_str("phantom");
        let s_rc = interns.intern_str("Rc");
        let s_props = interns.intern_str("Props");
        let s_handle = interns.intern_str("HostHandle");
        let s_comp = interns.intern_str("Component");
        let s_bad_op = interns.intern_str("BadOpaque");
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_f0 = interns.intern_str("_0");
        let s_try = interns.intern_str("mires.host.try");
        let s_cb1 = interns.intern_str("mires.host.callback1");
        let s_fn_try_ok = interns.intern_str("p_fndef_try_ok");
        let s_fn_try_bad = interns.intern_str("p_fndef_try_bad");
        let s_fn_cb_ok = interns.intern_str("p_fndef_cb_ok");

        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const RAW_PTR: TypeId = TypeId(3);
        const HANDLE: TypeId = TypeId(4);
        const RC_COMP: TypeId = TypeId(5);
        const RC_BAD_OP: TypeId = TypeId(6);
        const RC_TRY_DEF: TypeId = TypeId(7);
        const RC_TRY_FN: TypeId = TypeId(8);
        const RC_TRY_BAD: TypeId = TypeId(9);
        const PROPS: TypeId = TypeId(10);
        const COMP: TypeId = TypeId(11);
        const BAD_OP: TypeId = TypeId(12);
        const RES_TRY_DEF: TypeId = TypeId(13);
        const RES_TRY_FN: TypeId = TypeId(14);
        const RES_TRY_BAD: TypeId = TypeId(15);
        const CL_TRY_DEF: TypeId = TypeId(16);
        const FN_TRY_OK: TypeId = TypeId(17);
        const FN_TRY_BAD: TypeId = TypeId(18);
        const FN_CB_OK: TypeId = TypeId(19);

        let sig_try_ok = interns.intern_sig(SigDescriptor {
            inputs: Vec::new(),
            output: RC_TRY_FN,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let sig_try_bad = interns.intern_sig(SigDescriptor {
            inputs: Vec::new(),
            output: RC_TRY_BAD,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let sig_cb_ok = interns.intern_sig(SigDescriptor {
            inputs: vec![HANDLE],
            output: UNIT,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });

        let mut raw_ptr_js = base_js(RAW_PTR, false);
        raw_ptr_js.shape = JsShape::Pointer(PointerForm::Thin);
        let d_raw_ptr = TypeDescriptor {
            id: RAW_PTR,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: raw_ptr_js,
        };
        let mut d_handle = struct_desc(
            HANDLE,
            1100,
            s_handle,
            Vec::new(),
            vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: U32,
                offset: 0,
            }],
            4,
            TestStructAttrs {
                boundary: PinnedBoundary::Host,
                ..TestStructAttrs::default()
            },
        );
        d_handle.js.is_indirect = false;

        let mk_rc = |id: TypeId, hash: u64| {
            let mut d = struct_desc(
                id,
                hash,
                s_rc,
                vec![U32],
                vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: RAW_PTR,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_ph),
                        ty: UNIT,
                        offset: 4,
                    },
                ],
                4,
                TestStructAttrs::default(),
            );
            d.layout.drop = DropKind::Own;
            if let TypeKind::Adt {
                kind: AdtKind::Struct { meta, .. },
                ..
            } = &mut d.kind
            {
                meta.candidate = StructCandidate::Rc(HeapAllocator::Global);
            }
            d
        };

        let d_props = struct_desc(
            PROPS,
            1110,
            s_props,
            Vec::new(),
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_ptr),
                    ty: RC_COMP,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: U32,
                    offset: 4,
                },
            ],
            8,
            TestStructAttrs::default(),
        );
        let mut d_comp = struct_desc(
            COMP,
            1111,
            s_comp,
            vec![PROPS],
            vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: HANDLE,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: UNIT,
                    offset: 4,
                },
            ],
            4,
            TestStructAttrs {
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                boundary_kind: StructBoundaryKind::Opaque,
            },
        );
        d_comp.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: HANDLE,
        });
        d_comp.js.peeled = HANDLE;
        d_comp.js.is_indirect = false;

        let d_bad_op = struct_desc(
            BAD_OP,
            1112,
            s_bad_op,
            vec![RC_BAD_OP],
            vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: HANDLE,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: RC_BAD_OP,
                    offset: 4,
                },
            ],
            8,
            TestStructAttrs {
                boundary: PinnedBoundary::Host,
                boundary_kind: StructBoundaryKind::Opaque,
                ..TestStructAttrs::default()
            },
        );

        let mk_res = |id: TypeId, hash: u64, ok_ty: TypeId| {
            let mut d = two_payload_enum_desc(id, hash, s_ok, s_err, s_f0, ok_ty);
            if let TypeKind::Adt {
                args,
                kind:
                    AdtKind::Enum {
                        variants,
                        result_ok_variant,
                        meta,
                        ..
                    },
                ..
            } = &mut d.kind
            {
                *args = vec![ok_ty, HANDLE];
                variants[VariantIdx(1)].fields[FieldIdx(0)].ty = HANDLE;
                *result_ok_variant = Some(VariantIdx(0));
                meta.boundary_kind = EnumBoundaryKind::Result;
            }
            d
        };

        let id_fn_try_ok = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1120,
            },
            instantiation: 0,
        };
        let id_fn_try_bad = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1121,
            },
            instantiation: 0,
        };
        let id_fn_cb_ok = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1122,
            },
            instantiation: 0,
        };
        let cl_def = DefinitionId {
            crate_id: 1,
            local_hash: 1123,
        };
        let mut cl_layout = LayoutFacts::sized(4, NonZeroU64::new(4).unwrap());
        cl_layout.drop = DropKind::Structural;
        let d_cl_try_def = TypeDescriptor {
            id: CL_TRY_DEF,
            name: None,
            kind: TypeKind::Closure {
                def: cl_def,
                upvars: vec![RC_TRY_DEF],
                fn_pointer_shim: None,
            },
            layout: cl_layout,
            js: base_js(CL_TRY_DEF, true),
        };

        for d in [
            unit_desc(UNIT),
            int_desc(U32, false, IntWidth::W32),
            d_raw_ptr,
            d_handle,
            mk_rc(RC_COMP, 1101),
            mk_rc(RC_BAD_OP, 1102),
            mk_rc(RC_TRY_DEF, 1103),
            mk_rc(RC_TRY_FN, 1104),
            mk_rc(RC_TRY_BAD, 1105),
            d_props,
            d_comp,
            d_bad_op,
            mk_res(RES_TRY_DEF, 1113, RC_TRY_DEF),
            mk_res(RES_TRY_FN, 1114, RC_TRY_FN),
            mk_res(RES_TRY_BAD, 1115, RC_TRY_BAD),
            d_cl_try_def,
            TypeDescriptor {
                id: FN_TRY_OK,
                name: None,
                kind: TypeKind::FnDef {
                    def: id_fn_try_ok.definition,
                    sig: sig_try_ok,
                    instance: Some(DirectItemRef {
                        item: id_fn_try_ok,
                        link_name: s_fn_try_ok,
                    }),
                },
                layout: LayoutFacts::zst(),
                js: base_js(FN_TRY_OK, false),
            },
            TypeDescriptor {
                id: FN_TRY_BAD,
                name: None,
                kind: TypeKind::FnDef {
                    def: id_fn_try_bad.definition,
                    sig: sig_try_bad,
                    instance: Some(DirectItemRef {
                        item: id_fn_try_bad,
                        link_name: s_fn_try_bad,
                    }),
                },
                layout: LayoutFacts::zst(),
                js: base_js(FN_TRY_BAD, false),
            },
            TypeDescriptor {
                id: FN_CB_OK,
                name: None,
                kind: TypeKind::FnDef {
                    def: id_fn_cb_ok.definition,
                    sig: sig_cb_ok,
                    instance: Some(DirectItemRef {
                        item: id_fn_cb_ok,
                        link_name: s_fn_cb_ok,
                    }),
                },
                layout: LayoutFacts::zst(),
                js: base_js(FN_CB_OK, false),
            },
        ] {
            interns.types.insert(d);
        }
        let shared = Arc::new(interns);

        let host_call =
            |section: StrId, local_idx: u32, arg_ty: TypeId, dst_ty: TypeId, next: u32| {
                Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: next as u64,
                            },
                            instantiation: 0,
                        },
                        link_name: section,
                    }),
                    arguments: vec![Operand {
                        ty: arg_ty,
                        kind: OperandKind::Move(Place {
                            local: LocalId(local_idx),
                            projection: Vec::new(),
                            ty: arg_ty,
                        }),
                    }],
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: dst_ty,
                    },
                    target: Some(BlockId(next)),
                    unwind: mires_object::jir::semantic::Unwind::Continue,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        def: DefinitionId {
                            crate_id: 9,
                            local_hash: next as u64,
                        },
                        section,
                        helpers: Vec::new(),
                    }),
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                })
            };

        let exp_item = make_fn_item(TestFnSpec {
            name: "p1_export",
            item_hash: 1130,
            interns: shared.clone(),
            args: vec![COMP, BAD_OP],
            result: UNIT,
            locals: vec![Local {
                role: LocalRole::Return,
                ty: UNIT,
            }],
            blocks: vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }],
            exported: true,
        });
        let driver_item = make_fn_item(TestFnSpec {
            name: "p1_driver",
            item_hash: 1131,
            interns: shared.clone(),
            args: Vec::new(),
            result: UNIT,
            locals: vec![
                Local {
                    role: LocalRole::Return,
                    ty: UNIT,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: CL_TRY_DEF,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: FN_TRY_OK,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: FN_TRY_BAD,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: FN_CB_OK,
                },
            ],
            blocks: vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: host_call(s_try, 1, CL_TRY_DEF, RES_TRY_DEF, 1),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: host_call(s_try, 2, FN_TRY_OK, RES_TRY_FN, 2),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: host_call(s_try, 3, FN_TRY_BAD, RES_TRY_BAD, 3),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: host_call(s_cb1, 4, FN_CB_OK, HANDLE, 4),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
            exported: false,
        });
        let mk_inst =
            |name: &str, item: ItemId, args: Vec<TypeId>, result: TypeId, sem: BodySemantic| {
                let js_name = JsName::new(name.to_owned());
                let body = Body::Function(FnBody {
                    item,
                    locals: IndexVec::from(vec![Local {
                        role: LocalRole::Return,
                        ty: result,
                    }]),
                    blocks: IndexVec::from(vec![BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Return,
                    }]),
                    semantic: sem,
                    signature: Signature {
                        arguments: args,
                        result,
                        abi: AbiSignature::default(),
                    },
                });
                LinkItem {
                    js: String::new(),
                    name: js_name.clone(),
                    kind: ItemKind::Fn,
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: String::new(),
                    crate_name: "test".to_owned(),
                    synthesized: None,
                    map: ItemMap::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir: LinkJir::from_decoded(
                        ItemSummary::synthetic_available(js_name, Some(item)),
                        body,
                        crate::jir::origin::OriginTable::empty(StrId(0)),
                        shared.clone(),
                    ),
                }
            };

        let cl_item = mk_inst(
            "p2_cl_try_def",
            ItemId {
                definition: cl_def,
                instantiation: CL_TRY_DEF.0,
            },
            vec![CL_TRY_DEF],
            RC_TRY_DEF,
            BodySemantic::Ordinary,
        );
        let cl_drop = mk_inst(
            "p2_cl_try_drop",
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1132,
                },
                instantiation: 0,
            },
            vec![CL_TRY_DEF],
            UNIT,
            BodySemantic::DropGlue {
                ty: CL_TRY_DEF,
                loop_bound: mires_object::jir::semantic::DropGlueLoop::General,
            },
        );
        let fn_try_ok_item = mk_inst(
            "p_fndef_try_ok",
            id_fn_try_ok,
            Vec::new(),
            RC_TRY_FN,
            BodySemantic::Ordinary,
        );
        let fn_try_bad_item = mk_inst(
            "p_fndef_try_bad",
            id_fn_try_bad,
            Vec::new(),
            RC_TRY_BAD,
            BodySemantic::Ordinary,
        );
        let fn_cb_ok_item = mk_inst(
            "p_fndef_cb_ok",
            id_fn_cb_ok,
            vec![HANDLE],
            UNIT,
            BodySemantic::Ordinary,
        );

        let mut table = BTreeMap::new();
        for item in [
            exp_item,
            driver_item,
            cl_item,
            cl_drop,
            fn_try_ok_item,
            fn_try_bad_item,
            fn_cb_ok_item,
        ] {
            table.insert(item.name.clone(), item);
        }
        let p1 = vec![
            JsName::new("p1_export".to_owned()),
            JsName::new("p1_driver".to_owned()),
            JsName::new("p_fndef_try_ok".to_owned()),
            JsName::new("p_fndef_cb_ok".to_owned()),
        ];
        let p2 = vec![
            JsName::new("p2_cl_try_def".to_owned()),
            JsName::new("p2_cl_try_drop".to_owned()),
        ];
        let mut reachable = p1.clone();
        reachable.extend(p2.iter().cloned());
        let offered_set: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
        let opts = speed_opts();

        let whole_plan = specialize_table(
            &mut table.clone(),
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &opts,
        );

        // Simulate ThinLTO partition 1 where `p2_cl_try_def`'s body is NOT decoded yet so
        // `handle_host_try_marker` exercises the `LocalClosureLookup::Deferred` path!
        let mut p1_table = table.clone();
        let cl_name = JsName::new("p2_cl_try_def".to_owned());
        let cl_summary = p1_table[&cl_name].jir.summary().unwrap().clone();
        p1_table.get_mut(&cl_name).unwrap().jir = LinkJir::from_summary(cl_summary);

        let ids = build_items_by_id(&table);
        let dg = build_drop_glue_by_ty(&table);
        let f1 = scan_partition_repr_facts(&p1_table, &p1, &offered_set, &ids, &dg, &opts);
        let f2 = scan_partition_repr_facts(&table, &p2, &offered_set, &ids, &dg, &opts);
        let rt1 = PartitionReprFacts::from_wire_bytes(&f1.to_wire_bytes()).unwrap();
        let rt2 = PartitionReprFacts::from_wire_bytes(&f2.to_wire_bytes()).unwrap();
        let (part_plan, _) =
            solve_repr_plans_from_partition_facts(&[&rt1, &rt2], &BTreeSet::new(), &opts);

        assert_eq!(part_plan, whole_plan);
        assert!(part_plan.newtype_erasures.contains_key(&RC_COMP));
        assert!(!part_plan.newtype_erasures.contains_key(&RC_BAD_OP));
        assert!(part_plan.newtype_erasures.contains_key(&RC_TRY_DEF));
        assert!(part_plan.newtype_erasures.contains_key(&RC_TRY_FN));
        assert!(!part_plan.newtype_erasures.contains_key(&RC_TRY_BAD));
        assert!(!part_plan.decisions.contains_key(&RES_TRY_DEF));
        assert!(!part_plan.decisions.contains_key(&RES_TRY_FN));
    }

    fn build_typeof_union_thin_lto_table(
    ) -> (BTreeMap<JsName, LinkItem>, [TypeId; 5], JsName, JsName) {
        use mires_object::jir::types::{FloatWidth, StructBoundaryKind, StructCandidate};

        let mut interns = Interns::default();
        let s_null = interns.intern_str("Null");
        let s_text = interns.intern_str("Text");
        let s_num = interns.intern_str("Number");
        let s_bool = interns.intern_str("Bool");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_s = interns.intern_str("s");

        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const F64: TypeId = TypeId(3);
        const BOOL: TypeId = TypeId(4);
        const STRING: TypeId = TypeId(5);
        const VALUE: TypeId = TypeId(6);
        const OPT_VALUE: TypeId = TypeId(7);
        const STR_OR_NUM: TypeId = TypeId(8);
        const OPT_STR_OR_NUM: TypeId = TypeId(9);
        const TWO_NUMS: TypeId = TypeId(10);

        let mut d_string = TypeDescriptor {
            id: STRING,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 400,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_text,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_s),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        boundary_kind: StructBoundaryKind::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Own),
            js: base_js(STRING, true),
        };
        d_string.js.needs_clone = false;

        let mk_enum = |id: TypeId, hash: u64, variants: Vec<(StrId, Option<TypeId>)>| {
            let mut js = base_js(id, true);
            js.needs_clone = true;
            js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            TypeDescriptor {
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
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(
                            variants
                                .into_iter()
                                .enumerate()
                                .map(|(i, (name, field_ty))| VariantDescriptor {
                                    name,
                                    fields: match field_ty {
                                        Some(ty) => IndexVec::from(vec![FieldDescriptor {
                                            key: FieldKey::Name(s_f0),
                                            ty,
                                            offset: 8,
                                        }]),
                                        None => IndexVec::new(),
                                    },
                                    logical_discr: i as i128,
                                })
                                .collect::<Vec<_>>(),
                        ),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
                js,
            }
        };

        for d in [
            TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: base_js(UNIT, false),
            },
            {
                let mut js = base_js(U32, false);
                js.shape = JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                });
                TypeDescriptor {
                    id: U32,
                    name: None,
                    kind: TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W32,
                    },
                    layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                    js,
                }
            },
            TypeDescriptor {
                id: F64,
                name: None,
                kind: TypeKind::Float(FloatWidth::F64),
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
                js: base_js(F64, false),
            },
            TypeDescriptor {
                id: BOOL,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
                js: base_js(BOOL, false),
            },
            d_string,
            mk_enum(
                VALUE,
                410,
                vec![
                    (s_null, None),
                    (s_text, Some(STRING)),
                    (s_num, Some(F64)),
                    (s_bool, Some(BOOL)),
                ],
            ),
            mk_enum(OPT_VALUE, 411, vec![(s_none, None), (s_some, Some(VALUE))]),
            mk_enum(
                STR_OR_NUM,
                412,
                vec![(s_text, Some(STRING)), (s_num, Some(F64))],
            ),
            mk_enum(
                OPT_STR_OR_NUM,
                413,
                vec![(s_none, None), (s_some, Some(STR_OR_NUM))],
            ),
            mk_enum(TWO_NUMS, 414, vec![(s_text, Some(U32)), (s_num, Some(F64))]),
        ] {
            interns.types.insert(d);
        }
        let shared = Arc::new(interns);

        let mk_fn = |name: &str, hash: u64, args: Vec<TypeId>| {
            let js_name = JsName::new(name.to_owned());
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let mut locals = vec![Local {
                role: LocalRole::Return,
                ty: UNIT,
            }];
            for &ty in &args {
                locals.push(Local {
                    role: LocalRole::Argument,
                    ty,
                });
            }
            let body = Body::Function(FnBody {
                item: item_id,
                locals: IndexVec::from(locals),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: args,
                    result: UNIT,
                    abi: AbiSignature::default(),
                },
            });
            LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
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
                jir: LinkJir::from_decoded(
                    ItemSummary::synthetic_available(js_name, Some(item_id)),
                    body,
                    crate::jir::origin::OriginTable::empty(StrId(0)),
                    shared.clone(),
                ),
            }
        };

        let mut table = BTreeMap::new();
        let n1 = JsName::new("part1_fn".to_owned());
        let n2 = JsName::new("part2_fn".to_owned());
        table.insert(
            n1.clone(),
            mk_fn("part1_fn", 501, vec![OPT_VALUE, TWO_NUMS]),
        );
        table.insert(n2.clone(), mk_fn("part2_fn", 502, vec![OPT_STR_OR_NUM]));
        (
            table,
            [VALUE, OPT_VALUE, STR_OR_NUM, OPT_STR_OR_NUM, TWO_NUMS],
            n1,
            n2,
        )
    }

    #[test]
    fn thin_lto_typeof_union_parity_wire_roundtrip_and_slice_hash() {
        use mires_object::jir::types::{TypeofTag, TypeofUnionRepr, TypeofVariant};

        let (
            table,
            [value_ty, opt_value_ty, str_or_num_ty, opt_str_or_num_ty, two_nums_ty],
            n1,
            n2,
        ) = build_typeof_union_thin_lto_table();
        let p1 = vec![n1.clone()];
        let p2 = vec![n2.clone()];
        let reachable = vec![n1, n2];
        let offered: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
        let opts = speed_opts();

        let whole_plan = specialize_table(
            &mut table.clone(),
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &opts,
        );

        let ids = build_items_by_id(&table);
        let dg = build_drop_glue_by_ty(&table);
        let f1 = scan_partition_repr_facts(&table, &p1, &offered, &ids, &dg, &opts);
        let f2 = scan_partition_repr_facts(&table, &p2, &offered, &ids, &dg, &opts);
        let rt1 = PartitionReprFacts::from_wire_bytes(&f1.to_wire_bytes()).unwrap();
        let rt2 = PartitionReprFacts::from_wire_bytes(&f2.to_wire_bytes()).unwrap();
        let (part_plan, pod_plan) =
            solve_repr_plans_from_partition_facts(&[&rt1, &rt2], &BTreeSet::new(), &opts);

        assert_eq!(part_plan, whole_plan);
        let exp_val = TypeofUnionRepr::try_new(&[
            TypeofVariant::null(),
            TypeofVariant::payload(TypeofTag::Object, FieldIdx(0)).unwrap(),
            TypeofVariant::payload(TypeofTag::Number, FieldIdx(0)).unwrap(),
            TypeofVariant::payload(TypeofTag::Boolean, FieldIdx(0)).unwrap(),
        ])
        .unwrap();
        assert_eq!(
            part_plan.decisions.get(&value_ty),
            Some(&SpecializedEnumRepr::TypeofUnion(exp_val))
        );
        assert!(matches!(
            part_plan.decisions.get(&opt_value_ty),
            Some(SpecializedEnumRepr::SentinelNiche { .. })
        ));
        assert!(matches!(
            part_plan.decisions.get(&str_or_num_ty),
            Some(SpecializedEnumRepr::TypeofUnion(_))
        ));
        assert!(matches!(
            part_plan.decisions.get(&opt_str_or_num_ty),
            Some(SpecializedEnumRepr::NullNiche { .. })
        ));
        assert_eq!(
            part_plan.decisions.get(&two_nums_ty),
            Some(&SpecializedEnumRepr::IntTag { fieldless: false })
        );

        // Verify `hash_partition_repr_slice` distinguishes `TypeofUnion` from `IntTag`.
        let mut h_tu = Hasher128::new();
        hash_partition_repr_slice(&mut h_tu, &rt1, &part_plan, &pod_plan);
        let mut alt_plan = part_plan.clone();
        alt_plan
            .decisions
            .insert(value_ty, SpecializedEnumRepr::IntTag { fieldless: false });
        let mut h_int = Hasher128::new();
        hash_partition_repr_slice(&mut h_int, &rt1, &alt_plan, &pod_plan);
        assert_ne!(
            h_tu.finish(),
            h_int.finish(),
            "partition repr slice hash must be sensitive to SpecializedEnumRepr::TypeofUnion"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "cross-partition ThinLTO parity and repr-slice hash verification for ZeroNicheU32 and TaggedInt"
    )]
    fn thin_lto_zero_niche_u32_and_tagged_int_parity_and_slice_hash() {
        use mires_object::jir::semantic::{Local, LocalRole, Projection};
        use mires_object::jir::types::{
            EnumBoundaryKind, EnumMeta, EnumTagLayout, Niche, StructMeta, TaggedIntPayloadKind,
            TaggedIntRepr, TaggedIntVariant, TransparentField, VariantDescriptor, VariantIdx,
        };

        let mut interns = Interns::default();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_sig = interns.intern_str("Signal");
        let s_comp = interns.intern_str("Computed");
        let s_f0 = interns.intern_str("_0");
        let s_nz = interns.intern_str("NonZeroU32");
        let s_node_id = interns.intern_str("NodeId");
        let s_bad_id = interns.intern_str("BadId");
        let s_outer_id = interns.intern_str("OuterId");

        const UNIT: TypeId = TypeId(600);
        const U32: TypeId = TypeId(601);
        const PAT_U32: TypeId = TypeId(602);
        const NZ_U32: TypeId = TypeId(603);
        const NODE_ID: TypeId = TypeId(604);
        const OPT_NODE_ID: TypeId = TypeId(605);
        const OPT_OPT_NODE_ID: TypeId = TypeId(606);
        const SOURCE: TypeId = TypeId(607);
        const OPT_SOURCE: TypeId = TypeId(608);
        const BAD_ID: TypeId = TypeId(609);
        const REF_BAD_ID: TypeId = TypeId(610);
        const PTR_BAD_ID: TypeId = TypeId(611);
        const OUTER_ID: TypeId = TypeId(612);
        const REF_OUTER_ID: TypeId = TypeId(613);
        const CROSS_PART_DISQ: TypeId = TypeId(614);

        let mut pat_js = JsFacts::plain(PAT_U32);
        pat_js.peeled = U32;
        pat_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        let mut nz_js = JsFacts::plain(NZ_U32);
        nz_js.peeled = U32;
        nz_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: PAT_U32,
        });
        nz_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        let mk_nt = |id: TypeId, hash: u64, name: StrId, inner: TypeId| {
            let mut js = JsFacts::plain(id);
            js.is_indirect = true;
            js.needs_clone = true;
            TypeDescriptor {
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
                        name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: inner,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js,
            }
        };
        let mk_ref = |id: TypeId, pointee: TypeId| {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(PointerForm::Slot);
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js,
            }
        };
        let mut ptr_bad_js = JsFacts::plain(PTR_BAD_ID);
        ptr_bad_js.shape = JsShape::Pointer(PointerForm::Slot);

        let mut opt_node_js = JsFacts::plain(OPT_NODE_ID);
        opt_node_js.is_indirect = true;
        opt_node_js.needs_clone = true;
        opt_node_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });

        let mk_2var =
            |id: TypeId, hash: u64, v0: Option<TypeId>, v1: Option<TypeId>, is_opt: bool| {
                let mut js = JsFacts::plain(id);
                js.is_indirect = true;
                js.needs_clone = true;
                js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
                let mk_v = |name: StrId, p: Option<TypeId>, d: i128| VariantDescriptor {
                    name,
                    fields: match p {
                        None => IndexVec::new(),
                        Some(ty) => IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty,
                            offset: 4,
                        }]),
                    },
                    logical_discr: d,
                };
                TypeDescriptor {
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
                        kind: AdtKind::Enum {
                            variants: IndexVec::from(vec![
                                mk_v(if is_opt { s_none } else { s_sig }, v0, 0),
                                mk_v(if is_opt { s_some } else { s_comp }, v1, 1),
                            ]),
                            tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                            result_ok_variant: None,
                            tag_key: None,
                            meta: EnumMeta {
                                boundary_kind: if is_opt {
                                    EnumBoundaryKind::Option
                                } else {
                                    EnumBoundaryKind::None
                                },
                                ..EnumMeta::default()
                            },
                        },
                    },
                    layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
                    js,
                }
            };

        for d in [
            unit_desc(UNIT),
            int_desc(U32, false, IntWidth::W32),
            TypeDescriptor {
                id: PAT_U32,
                name: None,
                kind: TypeKind::Pattern(U32),
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: pat_js,
            },
            TypeDescriptor {
                id: NZ_U32,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 603,
                    },
                    args: vec![U32],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_nz,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: PAT_U32,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: nz_js,
            },
            mk_nt(NODE_ID, 604, s_node_id, NZ_U32),
            TypeDescriptor {
                id: OPT_NODE_ID,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 605,
                    },
                    args: vec![NODE_ID],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                fields: IndexVec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_some,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: NODE_ID,
                                    offset: 0,
                                }]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::Niche(Niche {
                            untagged_variant: VariantIdx(1),
                            niche_field: vec![FieldIdx(0), FieldIdx(0)],
                            niche_start: 0,
                            valid_range: (0, u128::from(u32::MAX)),
                        }),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            boundary_kind: EnumBoundaryKind::Option,
                            ..EnumMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: opt_node_js,
            },
            mk_2var(OPT_OPT_NODE_ID, 606, None, Some(OPT_NODE_ID), true),
            mk_2var(SOURCE, 607, Some(NODE_ID), Some(NODE_ID), false),
            mk_2var(OPT_SOURCE, 608, None, Some(SOURCE), true),
            mk_nt(BAD_ID, 609, s_bad_id, U32),
            mk_ref(REF_BAD_ID, BAD_ID),
            TypeDescriptor {
                id: PTR_BAD_ID,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: BAD_ID,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: ptr_bad_js,
            },
            mk_nt(OUTER_ID, 612, s_outer_id, BAD_ID),
            mk_ref(REF_OUTER_ID, OUTER_ID),
            mk_2var(CROSS_PART_DISQ, 614, Some(OUTER_ID), Some(OUTER_ID), false),
        ] {
            interns.types.insert(d);
        }
        let shared = Arc::new(interns);

        let mk_item = |name: &str, hash: u64, body: Body| {
            let js_name = JsName::new(name.to_owned());
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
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
                jir: LinkJir::from_decoded(
                    ItemSummary::synthetic_available(js_name, Some(item_id)),
                    body,
                    crate::jir::origin::OriginTable::empty(StrId(0)),
                    shared.clone(),
                ),
            }
        };

        // Partition 1: uses OPT_OPT_NODE_ID, OPT_SOURCE, and takes a non-local shared borrow of
        // `CROSS_PART_DISQ`'s `OuterId` payload (stored into Return local).
        let b1 = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 651,
                },
                instantiation: 0,
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: REF_OUTER_ID,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: OPT_OPT_NODE_ID,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: OPT_SOURCE,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: CROSS_PART_DISQ,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: REF_OUTER_ID,
                        },
                        value: Rvalue::Reference {
                            place: Place {
                                local: LocalId(3),
                                projection: vec![
                                    Projection::Downcast {
                                        variant: VariantIdx(0),
                                    },
                                    Projection::Field {
                                        field: FieldIdx(0),
                                        ty: OUTER_ID,
                                    },
                                ],
                                ty: OUTER_ID,
                            },
                            kind: BorrowKind::Shared,
                        },
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![OPT_OPT_NODE_ID, OPT_SOURCE, CROSS_PART_DISQ],
                result: REF_OUTER_ID,
                abi: AbiSignature::default(),
            },
        });
        // Partition 2: reborrows `&((*outer).0)` (`ref_field_edge(OuterId, BadId)`) and casts
        // `&BadId -> *const BadId` (`REF_ADDR_OBSERVED(BadId)`), disqualifying `CROSS_PART_DISQ`
        // across partition boundaries!
        let b2 = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 652,
                },
                instantiation: 0,
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: UNIT,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: REF_OUTER_ID,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: REF_BAD_ID,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: PTR_BAD_ID,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: REF_BAD_ID,
                            },
                            value: Rvalue::Reference {
                                place: Place {
                                    local: LocalId(1),
                                    projection: vec![
                                        Projection::Deref,
                                        Projection::Field {
                                            field: FieldIdx(0),
                                            ty: BAD_ID,
                                        },
                                    ],
                                    ty: BAD_ID,
                                },
                                kind: BorrowKind::Shared,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: PTR_BAD_ID,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PointerCoercion,
                                value: Operand {
                                    ty: REF_BAD_ID,
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(2),
                                        projection: Vec::new(),
                                        ty: REF_BAD_ID,
                                    }),
                                },
                                result: PTR_BAD_ID,
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![REF_OUTER_ID],
                result: UNIT,
                abi: AbiSignature::default(),
            },
        });

        let n1 = JsName::new("p1_znti".to_owned());
        let n2 = JsName::new("p2_znti".to_owned());
        let mut table = BTreeMap::new();
        table.insert(n1.clone(), mk_item("p1_znti", 651, b1));
        table.insert(n2.clone(), mk_item("p2_znti", 652, b2));
        let p1 = vec![n1.clone()];
        let p2 = vec![n2.clone()];
        let reachable = vec![n1, n2];
        let offered: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
        let opts = speed_opts();

        let whole_plan = specialize_table(
            &mut table.clone(),
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &opts,
        );
        let ids = build_items_by_id(&table);
        let dg = build_drop_glue_by_ty(&table);
        let f1 = scan_partition_repr_facts(&table, &p1, &offered, &ids, &dg, &opts);
        let f2 = scan_partition_repr_facts(&table, &p2, &offered, &ids, &dg, &opts);
        let rt1 = PartitionReprFacts::from_wire_bytes(&f1.to_wire_bytes()).unwrap();
        let rt2 = PartitionReprFacts::from_wire_bytes(&f2.to_wire_bytes()).unwrap();
        let (part_plan, pod_plan) =
            solve_repr_plans_from_partition_facts(&[&rt1, &rt2], &BTreeSet::new(), &opts);

        assert_eq!(part_plan, whole_plan);
        assert_eq!(
            part_plan.decisions.get(&OPT_NODE_ID),
            Some(&SpecializedEnumRepr::ZeroNicheU32 {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
                some_field: FieldIdx(0),
            })
        );
        assert_eq!(
            part_plan.decisions.get(&OPT_OPT_NODE_ID),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            })
        );
        let exp_source = TaggedIntRepr::try_new(&[
            TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
            TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
        ])
        .unwrap();
        assert_eq!(
            part_plan.decisions.get(&SOURCE),
            Some(&SpecializedEnumRepr::TaggedInt(exp_source))
        );
        assert_eq!(
            part_plan.decisions.get(&OPT_SOURCE),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            })
        );
        assert_eq!(
            part_plan.decisions.get(&CROSS_PART_DISQ),
            Some(&SpecializedEnumRepr::IntTag { fieldless: false }),
            "cross-partition ref_field_edge + REF_ADDR_OBSERVED must disqualify TaggedInt"
        );

        // Verify `hash_partition_repr_slice` distinguishes BOTH `ZeroNicheU32` and `TaggedInt`.
        let hash_of = |ep: &EnumReprPlan| {
            let mut h = Hasher128::new();
            hash_partition_repr_slice(&mut h, &rt1, ep, &pod_plan);
            h.finish()
        };
        let base_h = hash_of(&part_plan);
        let mut alt_zn = part_plan.clone();
        alt_zn.decisions.insert(
            OPT_NODE_ID,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        assert_ne!(
            base_h,
            hash_of(&alt_zn),
            "slice hash must distinguish ZeroNicheU32 from NullNiche"
        );
        let mut alt_ti = part_plan;
        alt_ti
            .decisions
            .insert(SOURCE, SpecializedEnumRepr::IntTag { fieldless: false });
        assert_ne!(
            base_h,
            hash_of(&alt_ti),
            "slice hash must distinguish TaggedInt from IntTag"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "two-partition ThinLTO parity fixture verifying SmiScanState yields embedded children to FlatFields"
    )]
    fn thin_lto_smi_yields_to_flat_fields_when_parent_lacks_high_bit_ops() {
        use mires_object::jir::semantic::{BasicBlock, BlockId, Local, LocalRole};
        use mires_object::jir::types::{IntFacts, JsFacts, JsShape, LayoutFacts, StructMeta};

        let mut interns1 = Interns::default();
        let s_child = interns1.intern_str("ChildId");
        let s_a = interns1.intern_str("client");
        let s_b = interns1.intern_str("clock");
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_child = TypeId(3);
        let t_parent = TypeId(4);

        let mk_unit = || TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        };
        let mk_u32 = || TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        };
        let mk_child = |s_c: StrId, k0: StrId, k1: StrId| TypeDescriptor {
            id: t_child,
            name: None,
            kind: TypeKind::Adt {
                def: mires_object::jir::semantic::DefinitionId {
                    crate_id: 2,
                    local_hash: 9101,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_c,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k0),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k1),
                            ty: t_u32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_child)
            },
        };

        interns1.types.insert(mk_unit());
        interns1.types.insert(mk_u32());
        interns1.types.insert(mk_child(s_child, s_a, s_b));
        let shared1 = Arc::new(interns1);

        // Partition 2 defines `Parent { id: ChildId, tag: u32 }` with NO high-bit ops.
        let mut interns2 = Interns::default();
        let s_child2 = interns2.intern_str("ChildId");
        let s_a2 = interns2.intern_str("client");
        let s_b2 = interns2.intern_str("clock");
        let s_parent = interns2.intern_str("ParentStruct");
        let s_id = interns2.intern_str("id");
        let s_tag = interns2.intern_str("tag");
        interns2.types.insert(mk_unit());
        interns2.types.insert(mk_u32());
        interns2.types.insert(mk_child(s_child2, s_a2, s_b2));
        interns2.types.insert(TypeDescriptor {
            id: t_parent,
            name: None,
            kind: TypeKind::Adt {
                def: mires_object::jir::semantic::DefinitionId {
                    crate_id: 2,
                    local_hash: 9102,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_parent,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_id),
                            ty: t_child,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_tag),
                            ty: t_u32,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_parent)
            },
        });
        let shared2 = Arc::new(interns2);

        let f1_name = JsName::new("p1_make_child".to_owned());
        let f1_id = ItemId {
            definition: mires_object::jir::semantic::DefinitionId {
                crate_id: 2,
                local_hash: 9201,
            },
            instantiation: 9201,
        };
        let f1_body = Body::Function(mires_object::jir::semantic::FnBody {
            item: f1_id,
            signature: mires_object::jir::semantic::Signature {
                arguments: Vec::new(),
                result: t_child,
                abi: mires_object::jir::semantic::AbiSignature::default(),
            },
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: t_child,
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: mires_object::jir::semantic::LocalId(0),
                            projection: Vec::new(),
                            ty: t_child,
                        },
                        value: Rvalue::Aggregate {
                            kind: AggregateKind::Adt {
                                definition: mires_object::jir::semantic::DefinitionId {
                                    crate_id: 2,
                                    local_hash: 9101,
                                },
                                variant: VariantIdx(0),
                                active_field: None,
                            },
                            result: t_child,
                            operands: vec![
                                Operand {
                                    ty: t_u32,
                                    kind: OperandKind::Constant(Constant::Scalar {
                                        bits: u128::from(u32::MAX),
                                        width: IntWidth::W32,
                                    }),
                                },
                                Operand {
                                    ty: t_u32,
                                    kind: OperandKind::Constant(Constant::Scalar {
                                        bits: 0,
                                        width: IntWidth::W32,
                                    }),
                                },
                            ],
                        },
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
        });

        let f2_name = JsName::new("p2_use_parent".to_owned());
        let f2_id = ItemId {
            definition: mires_object::jir::semantic::DefinitionId {
                crate_id: 2,
                local_hash: 9202,
            },
            instantiation: 9202,
        };
        let f2_body = Body::Function(mires_object::jir::semantic::FnBody {
            item: f2_id,
            signature: mires_object::jir::semantic::Signature {
                arguments: vec![t_parent],
                result: t_unit,
                abi: mires_object::jir::semantic::AbiSignature::default(),
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: t_parent,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
        });

        let mk_item = |name: JsName, id: ItemId, body: Body, interns: Arc<Interns>| LinkItem {
            name: name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: crate::item::Linkage::internal(),
            debug_path: name.as_str().to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: crate::item::ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(name, Some(id)),
                body,
                mires_object::jir::origin::OriginTable::empty(StrId(0)),
                interns,
            ),
        };

        let mut table = BTreeMap::new();
        table.insert(
            f1_name.clone(),
            mk_item(f1_name.clone(), f1_id, f1_body, shared1),
        );
        table.insert(
            f2_name.clone(),
            mk_item(f2_name.clone(), f2_id, f2_body, shared2),
        );
        let reachable = vec![f1_name.clone(), f2_name.clone()];
        let opts = Opts::default()
            .with_optimized()
            .with_profile(Some(crate::opts::Profile::ReleaseSpeed));

        let offered_set: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
        let items_by_id = super::super::scan::build_items_by_id(&table);
        let drop_glue_by_ty: BTreeMap<TypeId, &str> = BTreeMap::new();
        let p1 = scan_partition_repr_facts(
            &table,
            std::slice::from_ref(&f1_name),
            &offered_set,
            &items_by_id,
            &drop_glue_by_ty,
            &opts,
        );
        let p2 = scan_partition_repr_facts(
            &table,
            std::slice::from_ref(&f2_name),
            &offered_set,
            &items_by_id,
            &drop_glue_by_ty,
            &opts,
        );
        let (thin_plan, _) =
            solve_repr_plans_from_partition_facts(&[&p1, &p2], &BTreeSet::new(), &opts);
        let whole_plan = super::super::specialize_table(
            &mut table,
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &opts,
        );

        assert_eq!(thin_plan.smi_u32_fields, whole_plan.smi_u32_fields);
        assert!(
            thin_plan.smi_u32_fields.is_empty(),
            "ThinLTO must yield embeddable ChildId to FlatFieldsPlan even when ParentStruct is in another partition with no high-bit ops: {:?}",
            thin_plan.smi_u32_fields
        );
        let _ = BlockId(0);
    }
}
