//! Compositional, disk-cacheable per-partition ZST-erasure facts for ThinLTO Stage 1c.
//!
//! Each partition scans its own Stage 1 monoid facts (`erased_cast_targets`, Pass A ref taint,
//! Pass B ZST checks, and ADT construction candidates) plus partition-local Stage 2 verification
//! over all structurally eligible `(ZST raw-ptr field, FnPtr field)` ADT candidates visible in
//! the partition's `Interns`, keyed by full [`CandidateSpec`] so multiple structural pairs on the
//! same `(adt_ty, variant, ptr_fidx)` stay independent until global Stage 1 resolution selects
//! the unique active spec.
//!
//! Global Stage 3 verifies only surviving candidates' concrete callees via an on-demand loader
//! (reusing `prebuilt_funcs` on cold builds and decoding at most the referenced callees on warm
//! hits), followed by Stage 4's coupled monotone fixpoint shared 1:1 with monolithic
//! [`super::cast::compute_erased_cast_facts`].

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::Func;
use mires_object::jir::hash::Hasher128;
use mires_object::jir::interns::{Interns, SigId};
use mires_object::jir::semantic::{DefinitionId, ItemId};
use mires_object::jir::types::{AdtKind, FieldDescriptor, TypeId, TypeKind, TypeTable};
use mires_object::object::ItemKind;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::plan::enum_repr::partition_facts::PartitionReprFacts;
use crate::ptr_key::InternsKey;

use super::super::value;
use super::cast::{
    run_erased_cast_stage3_with, scan_stage1_chunk, solve_erased_cast_stage4,
    verify_stage2_chunk_specs, ActiveCandidates, AdtFieldKey, AdtFieldSink, CandidateDiscovery,
    CandidateSpec, ErasedCastFacts, RecordedCallee, Stage4Inputs,
};
use super::use_index::zst_raw_pointee;

pub(crate) const PARTITION_ERASED_CAST_FACTS_SCHEMA: u32 = 2;

/// Compositional per-partition Stage 1 + Stage 2 ZST-erasure summary cached on disk under `ecast/`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct PartitionErasedCastFacts {
    /// Any live `ItemKind::Fn` in this partition declined, lacked `Interns`, had empty JS, or
    /// called `__rt.thin(` — forces global fail-closed `None`.
    pub(crate) has_opaque_or_thin_fn: bool,
    /// Any live non-JIR `ItemKind::Fn` with non-empty JS free of `__rt.thin(` — forces global
    /// `allow_non_arith_zst = false` (targets-only mode).
    pub(crate) has_non_jir_js_fn: bool,
    erased_cast_targets: Vec<TypeId>,
    ref_to_arith_raw_types: Vec<TypeId>,
    ref_rev_edges: Vec<(TypeId, Vec<TypeId>)>,
    zst_to_ref_deps: Vec<(TypeId, Vec<TypeId>)>,
    erased_ref_deps: Vec<(TypeId, TypeId, Vec<AdtFieldSink>)>,
    candidate_zsts: Vec<TypeId>,
    disqualified_zsts: Vec<TypeId>,
    zst_rev_edges: Vec<(TypeId, Vec<TypeId>)>,
    ref_to_zst_deps: Vec<(TypeId, Vec<TypeId>)>,
    adt_candidates: Vec<(AdtFieldKey, Option<CandidateSpec>)>,
    disqualified_specs: Vec<CandidateSpec>,
    recorded_callees: Vec<(CandidateSpec, Vec<RecordedCallee>)>,
    disqualified_opaque_adts: Vec<TypeId>,
    disqualified_opaque_fields: Vec<AdtFieldKey>,
}

/// Global Stage 1c erased-cast solve result along with whether any ADT candidate was disqualified
/// or conflicted (signaling Stage 2 `run_whole_program_b1` that a post-ABI refresh may recover it).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ErasedCastSolveResult {
    pub(crate) facts: ErasedCastFacts,
    pub(crate) had_disqualified_adt_candidate: bool,
}

type WireAdtFieldKey = (u32, u32, u32);
type WireAdtFieldSink = (WireAdtFieldKey, Option<u32>);
type WireCandidateSpec = (u32, u32, u32, u32, u32, u32);
type WireRecordedCallee = (Option<u32>, u32, u32, bool);

type WireHeader = (u32, Vec<TypeId>, Vec<ItemId>, bool, bool);
type WireStage1 = (
    Vec<u32>,
    Vec<u32>,
    Vec<(u32, Vec<u32>)>,
    Vec<(u32, Vec<u32>)>,
    Vec<(u32, u32, Vec<WireAdtFieldSink>)>,
    Vec<u32>,
    Vec<u32>,
);
type WireStage2 = (
    Vec<(u32, Vec<u32>)>,
    Vec<(u32, Vec<u32>)>,
    Vec<(WireAdtFieldKey, Option<WireCandidateSpec>)>,
    Vec<WireCandidateSpec>,
    Vec<(WireCandidateSpec, Vec<WireRecordedCallee>)>,
    Vec<u32>,
    Vec<WireAdtFieldKey>,
);
type WirePartitionErasedCastFacts = (WireHeader, WireStage1, WireStage2);

struct WirePools {
    type_ids: Vec<TypeId>,
    type_idx: BTreeMap<TypeId, u32>,
    item_ids: Vec<ItemId>,
    item_idx: BTreeMap<ItemId, u32>,
}

impl WirePools {
    fn new() -> Self {
        Self {
            type_ids: Vec::new(),
            type_idx: BTreeMap::new(),
            item_ids: Vec::new(),
            item_idx: BTreeMap::new(),
        }
    }

    fn intern_type(&mut self, ty: TypeId) -> u32 {
        if let Some(&idx) = self.type_idx.get(&ty) {
            return idx;
        }
        let idx = u32::try_from(self.type_ids.len()).expect("TypeId wire pool overflows u32");
        self.type_ids.push(ty);
        self.type_idx.insert(ty, idx);
        idx
    }

    fn intern_item(&mut self, item: ItemId) -> u32 {
        if let Some(&idx) = self.item_idx.get(&item) {
            return idx;
        }
        let idx = u32::try_from(self.item_ids.len()).expect("ItemId wire pool overflows u32");
        self.item_ids.push(item);
        self.item_idx.insert(item, idx);
        idx
    }

    fn encode_key(&mut self, key: AdtFieldKey) -> WireAdtFieldKey {
        (self.intern_type(key.0), key.1, key.2)
    }

    fn encode_sink(&mut self, sink: AdtFieldSink) -> WireAdtFieldSink {
        (
            self.encode_key(sink.0),
            sink.1.map(|id| self.intern_item(id)),
        )
    }

    fn encode_spec(&mut self, spec: CandidateSpec) -> WireCandidateSpec {
        let param_idx = u32::try_from(spec.param_idx).expect("param_idx overflows u32");
        (
            self.intern_type(spec.adt_ty),
            spec.variant,
            spec.ptr_fidx,
            spec.fn_fidx,
            self.intern_type(spec.zst_pointee),
            param_idx,
        )
    }

    fn encode_callee(&mut self, callee: RecordedCallee) -> WireRecordedCallee {
        let param_idx = u32::try_from(callee.param_idx).expect("param_idx overflows u32");
        (
            callee.item.map(|id| self.intern_item(id)),
            param_idx,
            self.intern_type(callee.ref_pointee),
            callee.ref_pointee_is_zst,
        )
    }
}

struct WireResolver<'a> {
    type_ids: &'a [TypeId],
    item_ids: &'a [ItemId],
}

impl WireResolver<'_> {
    fn ty(&self, idx: u32) -> Option<TypeId> {
        self.type_ids.get(idx as usize).copied()
    }

    fn item(&self, idx: u32) -> Option<ItemId> {
        self.item_ids.get(idx as usize).copied()
    }

    fn decode_key(&self, raw: WireAdtFieldKey) -> Option<AdtFieldKey> {
        Some((self.ty(raw.0)?, raw.1, raw.2))
    }

    fn decode_sink(&self, raw: WireAdtFieldSink) -> Option<AdtFieldSink> {
        let item = match raw.1 {
            Some(idx) => Some(self.item(idx)?),
            None => None,
        };
        Some((self.decode_key(raw.0)?, item))
    }

    fn decode_spec(&self, raw: WireCandidateSpec) -> Option<CandidateSpec> {
        Some(CandidateSpec {
            adt_ty: self.ty(raw.0)?,
            variant: raw.1,
            ptr_fidx: raw.2,
            fn_fidx: raw.3,
            zst_pointee: self.ty(raw.4)?,
            param_idx: usize::try_from(raw.5).ok()?,
        })
    }

    fn decode_callee(&self, raw: WireRecordedCallee) -> Option<RecordedCallee> {
        let item = match raw.0 {
            Some(idx) => Some(self.item(idx)?),
            None => None,
        };
        Some(RecordedCallee {
            item,
            param_idx: usize::try_from(raw.1).ok()?,
            ref_pointee: self.ty(raw.2)?,
            ref_pointee_is_zst: raw.3,
        })
    }
}

fn try_map_vec<T, U>(items: Vec<T>, mut f: impl FnMut(T) -> Option<U>) -> Option<Vec<U>> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(f(item)?);
    }
    Some(out)
}

impl PartitionErasedCastFacts {
    #[inline]
    pub(crate) fn has_recorded_callees(&self) -> bool {
        !self.recorded_callees.is_empty()
    }

    /// Serializes these partition facts into a deterministic, pooled postcard byte vector.
    pub(crate) fn to_wire_bytes(&self) -> Vec<u8> {
        let mut pools = WirePools::new();
        let erased_cast_targets = self
            .erased_cast_targets
            .iter()
            .map(|&t| pools.intern_type(t))
            .collect();
        let ref_to_arith_raw_types = self
            .ref_to_arith_raw_types
            .iter()
            .map(|&t| pools.intern_type(t))
            .collect();
        let encode_edges = |pools: &mut WirePools, edges: &[(TypeId, Vec<TypeId>)]| {
            edges
                .iter()
                .map(|(k, vs)| {
                    (
                        pools.intern_type(*k),
                        vs.iter().map(|&v| pools.intern_type(v)).collect(),
                    )
                })
                .collect()
        };
        let ref_rev_edges = encode_edges(&mut pools, &self.ref_rev_edges);
        let zst_to_ref_deps = encode_edges(&mut pools, &self.zst_to_ref_deps);
        let erased_ref_deps = self
            .erased_ref_deps
            .iter()
            .map(|(ref_ty, zst, sinks)| {
                (
                    pools.intern_type(*ref_ty),
                    pools.intern_type(*zst),
                    sinks.iter().map(|&s| pools.encode_sink(s)).collect(),
                )
            })
            .collect();
        let candidate_zsts = self
            .candidate_zsts
            .iter()
            .map(|&t| pools.intern_type(t))
            .collect();
        let disqualified_zsts = self
            .disqualified_zsts
            .iter()
            .map(|&t| pools.intern_type(t))
            .collect();
        let zst_rev_edges = encode_edges(&mut pools, &self.zst_rev_edges);
        let ref_to_zst_deps = encode_edges(&mut pools, &self.ref_to_zst_deps);
        let adt_candidates = self
            .adt_candidates
            .iter()
            .map(|&(k, disc)| (pools.encode_key(k), disc.map(|s| pools.encode_spec(s))))
            .collect();
        let disqualified_specs = self
            .disqualified_specs
            .iter()
            .map(|&s| pools.encode_spec(s))
            .collect();
        let recorded_callees = self
            .recorded_callees
            .iter()
            .map(|(s, cs)| {
                (
                    pools.encode_spec(*s),
                    cs.iter().map(|&c| pools.encode_callee(c)).collect(),
                )
            })
            .collect();
        let disqualified_opaque_adts = self
            .disqualified_opaque_adts
            .iter()
            .map(|&t| pools.intern_type(t))
            .collect();
        let disqualified_opaque_fields = self
            .disqualified_opaque_fields
            .iter()
            .map(|&k| pools.encode_key(k))
            .collect();

        let wire: WirePartitionErasedCastFacts = (
            (
                PARTITION_ERASED_CAST_FACTS_SCHEMA,
                pools.type_ids,
                pools.item_ids,
                self.has_opaque_or_thin_fn,
                self.has_non_jir_js_fn,
            ),
            (
                erased_cast_targets,
                ref_to_arith_raw_types,
                ref_rev_edges,
                zst_to_ref_deps,
                erased_ref_deps,
                candidate_zsts,
                disqualified_zsts,
            ),
            (
                zst_rev_edges,
                ref_to_zst_deps,
                adt_candidates,
                disqualified_specs,
                recorded_callees,
                disqualified_opaque_adts,
                disqualified_opaque_fields,
            ),
        );
        postcard::to_allocvec(&wire)
            .expect("postcard serialization of PartitionErasedCastFacts is infallible")
    }

    /// Decodes a postcard payload, failing closed (`None`) on schema mismatch, trailing bytes, or
    /// out-of-bounds pool indices.
    pub(crate) fn from_wire_bytes(bytes: &[u8]) -> Option<Self> {
        let (wire, rest) = postcard::take_from_bytes::<WirePartitionErasedCastFacts>(bytes).ok()?;
        if !rest.is_empty() {
            return None;
        }
        let (
            (schema, type_ids, item_ids, has_opaque_or_thin_fn, has_non_jir_js_fn),
            (
                erased_cast_targets_raw,
                ref_to_arith_raw_types_raw,
                ref_rev_edges_raw,
                zst_to_ref_deps_raw,
                erased_ref_deps_raw,
                candidate_zsts_raw,
                disqualified_zsts_raw,
            ),
            (
                zst_rev_edges_raw,
                ref_to_zst_deps_raw,
                adt_candidates_raw,
                disqualified_specs_raw,
                recorded_callees_raw,
                disqualified_opaque_adts_raw,
                disqualified_opaque_fields_raw,
            ),
        ) = wire;
        if schema != PARTITION_ERASED_CAST_FACTS_SCHEMA {
            return None;
        }
        let res = WireResolver {
            type_ids: &type_ids,
            item_ids: &item_ids,
        };
        let decode_edges = |raw: Vec<(u32, Vec<u32>)>| {
            try_map_vec(raw, |(k, vs)| {
                Some((res.ty(k)?, try_map_vec(vs, |v| res.ty(v))?))
            })
        };

        Some(Self {
            has_opaque_or_thin_fn,
            has_non_jir_js_fn,
            erased_cast_targets: try_map_vec(erased_cast_targets_raw, |i| res.ty(i))?,
            ref_to_arith_raw_types: try_map_vec(ref_to_arith_raw_types_raw, |i| res.ty(i))?,
            ref_rev_edges: decode_edges(ref_rev_edges_raw)?,
            zst_to_ref_deps: decode_edges(zst_to_ref_deps_raw)?,
            erased_ref_deps: try_map_vec(erased_ref_deps_raw, |(r, z, ks)| {
                Some((
                    res.ty(r)?,
                    res.ty(z)?,
                    try_map_vec(ks, |s| res.decode_sink(s))?,
                ))
            })?,
            candidate_zsts: try_map_vec(candidate_zsts_raw, |i| res.ty(i))?,
            disqualified_zsts: try_map_vec(disqualified_zsts_raw, |i| res.ty(i))?,
            zst_rev_edges: decode_edges(zst_rev_edges_raw)?,
            ref_to_zst_deps: decode_edges(ref_to_zst_deps_raw)?,
            adt_candidates: try_map_vec(adt_candidates_raw, |(k, disc)| {
                let decoded_disc = match disc {
                    Some(s) => Some(res.decode_spec(s)?),
                    None => None,
                };
                Some((res.decode_key(k)?, decoded_disc))
            })?,
            disqualified_specs: try_map_vec(disqualified_specs_raw, |s| res.decode_spec(s))?,
            recorded_callees: try_map_vec(recorded_callees_raw, |(s, cs)| {
                Some((
                    res.decode_spec(s)?,
                    try_map_vec(cs, |c| res.decode_callee(c))?,
                ))
            })?,
            disqualified_opaque_adts: try_map_vec(disqualified_opaque_adts_raw, |i| res.ty(i))?,
            disqualified_opaque_fields: try_map_vec(disqualified_opaque_fields_raw, |k| {
                res.decode_key(k)
            })?,
        })
    }
}

/// Scans `interns` for every non-transparent `Adt` variant structurally containing a ZST
/// raw-pointer field paired with a `FnPtr` field taking that ZST raw pointer, so partition-local
/// Stage 2 verification covers every candidate ADT regardless of which partition constructs it.
pub(super) fn discover_structural_adt_candidates(
    interns: &Interns,
    by_adt: &mut BTreeMap<TypeId, BTreeSet<CandidateSpec>>,
    opaque_adts: &mut BTreeSet<TypeId>,
    missing_sig_fields: &mut BTreeSet<AdtFieldKey>,
) {
    let table = &interns.types;
    for desc in table.iter() {
        if table.transparent_field(desc.id).is_some() || table.peeled(desc.id) != desc.id {
            continue;
        }
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            } => {
                opaque_adts.insert(desc.id);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                scan_structural_variant_fields(
                    table,
                    interns,
                    desc.id,
                    0,
                    fields.as_slice(),
                    by_adt,
                    missing_sig_fields,
                );
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                for (v_idx, variant) in variants.iter().enumerate() {
                    if let Ok(variant_u32) = u32::try_from(v_idx) {
                        scan_structural_variant_fields(
                            table,
                            interns,
                            desc.id,
                            variant_u32,
                            variant.fields.as_slice(),
                            by_adt,
                            missing_sig_fields,
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

fn scan_structural_variant_fields(
    table: &TypeTable,
    interns: &Interns,
    adt_ty: TypeId,
    variant: u32,
    fields: &[FieldDescriptor],
    by_adt: &mut BTreeMap<TypeId, BTreeSet<CandidateSpec>>,
    missing_sig_fields: &mut BTreeSet<AdtFieldKey>,
) {
    if fields.len() < 2 {
        return;
    }
    let mut ptr_fields: Vec<(u32, TypeId)> = Vec::new();
    let mut fn_fields: Vec<(u32, SigId)> = Vec::new();
    for (idx, field) in fields.iter().enumerate() {
        let Ok(fidx) = u32::try_from(idx) else {
            continue;
        };
        if let Some(zst_pt) = zst_raw_pointee(table, field.ty) {
            ptr_fields.push((fidx, zst_pt));
        } else if let Some(TypeKind::FnPtr { sig }) = value::kind(table, table.peeled(field.ty)) {
            fn_fields.push((fidx, *sig));
        }
    }
    if ptr_fields.is_empty() || fn_fields.is_empty() {
        return;
    }
    for (ptr_fidx, zst_pt) in ptr_fields {
        for &(fn_fidx, sig_id) in &fn_fields {
            let Some(sig) = interns.sig(sig_id) else {
                missing_sig_fields.insert((adt_ty, variant, ptr_fidx));
                continue;
            };
            for (param_idx, &param_ty) in sig.inputs.iter().enumerate() {
                if zst_raw_pointee(table, param_ty) == Some(zst_pt) {
                    by_adt.entry(adt_ty).or_default().insert(CandidateSpec {
                        adt_ty,
                        variant,
                        ptr_fidx,
                        fn_fidx,
                        zst_pointee: zst_pt,
                        param_idx,
                    });
                }
            }
        }
    }
}

/// Scans one partition's prebuilt functions + non-JIR items into a disk-cacheable
/// [`PartitionErasedCastFacts`] summary.
pub(crate) fn scan_partition_erased_cast_facts<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    item_names: &[JsName],
) -> PartitionErasedCastFacts {
    let mut part_funcs: Vec<(&Func, &Interns)> = Vec::new();
    let mut has_opaque_or_thin_fn = false;
    let mut has_non_jir_js_fn = false;

    for name in item_names {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn {
            continue;
        }
        if let Some(Ok(func)) = funcs.get(name) {
            if let Some(interns) = item.jir.interns() {
                part_funcs.push((func.borrow(), interns));
            } else {
                has_opaque_or_thin_fn = true;
            }
        } else if item.js.is_empty() || item.js.contains("__rt.thin(") {
            has_opaque_or_thin_fn = true;
        } else {
            has_non_jir_js_fn = true;
        }
    }

    if has_opaque_or_thin_fn {
        return PartitionErasedCastFacts {
            has_opaque_or_thin_fn: true,
            ..PartitionErasedCastFacts::default()
        };
    }

    if part_funcs.is_empty() {
        return PartitionErasedCastFacts {
            has_non_jir_js_fn,
            ..PartitionErasedCastFacts::default()
        };
    }

    let s1 = scan_stage1_chunk(&part_funcs);

    let mut seen_interns: BTreeSet<InternsKey<'_>> = BTreeSet::new();
    let mut structural_by_adt: BTreeMap<TypeId, BTreeSet<CandidateSpec>> = BTreeMap::new();
    let mut opaque_adts: BTreeSet<TypeId> = BTreeSet::new();
    let mut missing_sig_fields: BTreeSet<AdtFieldKey> = BTreeSet::new();
    for &(_, interns) in &part_funcs {
        if seen_interns.insert(InternsKey::of(interns)) {
            discover_structural_adt_candidates(
                interns,
                &mut structural_by_adt,
                &mut opaque_adts,
                &mut missing_sig_fields,
            );
        }
    }
    for disc in s1.adt_candidates.values() {
        if let CandidateDiscovery::Unique(spec) = *disc {
            structural_by_adt
                .entry(spec.adt_ty)
                .or_default()
                .insert(spec);
        }
    }

    let s2 = if !structural_by_adt.is_empty() || !opaque_adts.is_empty() {
        let active = ActiveCandidates {
            by_adt: structural_by_adt
                .into_iter()
                .map(|(ty, specs)| (ty, specs.into_iter().collect()))
                .collect(),
        };
        let opaque_opt = (!opaque_adts.is_empty()).then_some(&opaque_adts);
        verify_stage2_chunk_specs(&part_funcs, &active, opaque_opt)
    } else {
        Default::default()
    };

    let pack_edges = |map: BTreeMap<TypeId, BTreeSet<TypeId>>| -> Vec<(TypeId, Vec<TypeId>)> {
        map.into_iter()
            .map(|(k, vs)| (k, vs.into_iter().collect()))
            .collect()
    };
    let mut erased_ref_deps: Vec<(TypeId, TypeId, Vec<AdtFieldSink>)> = s1
        .erased_ref_deps
        .into_iter()
        .map(|(ref_ty, zst, sinks)| (ref_ty, zst, sinks.into_iter().collect()))
        .collect();
    erased_ref_deps.sort();
    erased_ref_deps.dedup();

    PartitionErasedCastFacts {
        has_opaque_or_thin_fn: false,
        has_non_jir_js_fn,
        erased_cast_targets: s1.erased_cast_targets.into_iter().collect(),
        ref_to_arith_raw_types: s1.ref_to_arith_raw_types.into_iter().collect(),
        ref_rev_edges: pack_edges(s1.ref_rev_edges),
        zst_to_ref_deps: pack_edges(s1.zst_to_ref_deps),
        erased_ref_deps,
        candidate_zsts: s1.candidate_zsts.into_iter().collect(),
        disqualified_zsts: s1.disqualified_zsts.into_iter().collect(),
        zst_rev_edges: pack_edges(s1.zst_rev_edges),
        ref_to_zst_deps: pack_edges(s1.ref_to_zst_deps),
        adt_candidates: s1
            .adt_candidates
            .into_iter()
            .map(|(k, disc)| {
                let encoded = match disc {
                    CandidateDiscovery::Unique(spec) => Some(spec),
                    CandidateDiscovery::Conflict => None,
                };
                (k, encoded)
            })
            .collect(),
        disqualified_specs: s2.disqualified_specs.into_iter().collect(),
        recorded_callees: s2
            .recorded_callees
            .into_iter()
            .map(|(spec, cs)| (spec, cs.into_iter().collect()))
            .collect(),
        disqualified_opaque_adts: s2.disqualified_opaque_adts.into_iter().collect(),
        disqualified_opaque_fields: missing_sig_fields.into_iter().collect(),
    }
}

/// Solves global [`ErasedCastFacts`] across all partitions' [`PartitionErasedCastFacts`], loading
/// ONLY the concrete Stage 3 callees referenced by surviving ADT candidates via `with_callee`.
///
/// Returns `None` (fail closed) whenever any partition saw an opaque, declined, or `__rt.thin(`
/// non-JIR function.
pub(crate) fn solve_erased_cast_facts_with_loader<L>(
    parts: &[&PartitionErasedCastFacts],
    allow_non_arith_zst: bool,
    mut with_callee: L,
) -> Option<ErasedCastSolveResult>
where
    L: FnMut(ItemId, &mut dyn FnMut(&Func, &Interns)),
{
    if parts.iter().any(|p| p.has_opaque_or_thin_fn) {
        return None;
    }

    let any_non_jir_js = parts.iter().any(|p| p.has_non_jir_js_fn);
    let effective_allow = allow_non_arith_zst && !any_non_jir_js;
    if !effective_allow {
        let mut erased_cast_targets = BTreeSet::new();
        for part in parts {
            erased_cast_targets.extend(part.erased_cast_targets.iter().copied());
        }
        return Some(ErasedCastSolveResult {
            facts: ErasedCastFacts {
                erased_cast_targets,
                ..ErasedCastFacts::default()
            },
            had_disqualified_adt_candidate: allow_non_arith_zst && any_non_jir_js,
        });
    }

    let mut erased_cast_targets = BTreeSet::new();
    let mut ref_to_arith_raw_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut ref_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut zst_to_ref_deps: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut erased_ref_deps: Vec<(TypeId, TypeId, BTreeSet<AdtFieldSink>)> = Vec::new();
    let mut candidate_zsts: BTreeSet<TypeId> = BTreeSet::new();
    let mut disqualified_zsts: BTreeSet<TypeId> = BTreeSet::new();
    let mut zst_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut ref_to_zst_deps: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut adt_candidates: BTreeMap<AdtFieldKey, CandidateDiscovery> = BTreeMap::new();

    for part in parts {
        erased_cast_targets.extend(part.erased_cast_targets.iter().copied());
        ref_to_arith_raw_types.extend(part.ref_to_arith_raw_types.iter().copied());
        for (k, vs) in &part.ref_rev_edges {
            ref_rev_edges
                .entry(*k)
                .or_default()
                .extend(vs.iter().copied());
        }
        for (k, vs) in &part.zst_to_ref_deps {
            zst_to_ref_deps
                .entry(*k)
                .or_default()
                .extend(vs.iter().copied());
        }
        for (ref_ty, zst, sinks) in &part.erased_ref_deps {
            erased_ref_deps.push((*ref_ty, *zst, sinks.iter().copied().collect()));
        }
        candidate_zsts.extend(part.candidate_zsts.iter().copied());
        disqualified_zsts.extend(part.disqualified_zsts.iter().copied());
        for (k, vs) in &part.zst_rev_edges {
            zst_rev_edges
                .entry(*k)
                .or_default()
                .extend(vs.iter().copied());
        }
        for (k, vs) in &part.ref_to_zst_deps {
            ref_to_zst_deps
                .entry(*k)
                .or_default()
                .extend(vs.iter().copied());
        }
        for &(key, disc_opt) in &part.adt_candidates {
            let disc = match disc_opt {
                Some(spec) => CandidateDiscovery::Unique(spec),
                None => CandidateDiscovery::Conflict,
            };
            adt_candidates
                .entry(key)
                .and_modify(|prev| prev.merge(disc))
                .or_insert(disc);
        }
    }

    let mut active_specs: BTreeSet<CandidateSpec> = BTreeSet::new();
    let mut active_by_adt: BTreeMap<TypeId, Vec<AdtFieldKey>> = BTreeMap::new();
    let mut active_keys: BTreeSet<AdtFieldKey> = BTreeSet::new();
    let mut active_fn_fields: BTreeMap<AdtFieldKey, u32> = BTreeMap::new();
    let mut any_conflict = false;
    for (key, disc) in adt_candidates {
        match disc {
            CandidateDiscovery::Unique(spec) => {
                active_specs.insert(spec);
                active_by_adt.entry(spec.adt_ty).or_default().push(key);
                active_keys.insert(key);
                active_fn_fields.insert(key, spec.fn_fidx);
            }
            CandidateDiscovery::Conflict => {
                any_conflict = true;
            }
        }
    }

    let mut disqualified_fields: BTreeSet<AdtFieldKey> = BTreeSet::new();
    let mut recorded_callees: BTreeMap<AdtFieldKey, BTreeSet<RecordedCallee>> = BTreeMap::new();
    if !active_keys.is_empty() {
        for part in parts {
            for &spec in &part.disqualified_specs {
                if active_specs.contains(&spec) {
                    disqualified_fields.insert(spec.key());
                }
            }
            for (spec, callees) in &part.recorded_callees {
                if active_specs.contains(spec) {
                    recorded_callees
                        .entry(spec.key())
                        .or_default()
                        .extend(callees.iter().copied());
                }
            }
            for &adt_ty in &part.disqualified_opaque_adts {
                if let Some(keys) = active_by_adt.get(&adt_ty) {
                    disqualified_fields.extend(keys.iter().copied());
                }
            }
            for &fk in &part.disqualified_opaque_fields {
                if active_keys.contains(&fk) {
                    disqualified_fields.insert(fk);
                }
            }
        }
    }

    let stage3 = run_erased_cast_stage3_with(
        &active_keys,
        &recorded_callees,
        &mut disqualified_fields,
        &mut with_callee,
    );

    let facts = solve_erased_cast_stage4(Stage4Inputs {
        erased_cast_targets,
        ref_to_arith_raw_types,
        ref_rev_edges,
        zst_to_ref_deps,
        erased_ref_deps,
        candidate_zsts,
        disqualified_zsts,
        zst_rev_edges,
        ref_to_zst_deps,
        active_keys: active_keys.clone(),
        active_fn_fields,
        disqualified_fields,
        ref_to_field_deps: stage3.ref_to_field_deps,
        zst_to_field_deps: stage3.zst_to_field_deps,
        erased_field_deps: stage3.erased_field_deps,
        active_callees: stage3.active_callees,
        disqualified_callees: stage3.disqualified_callees,
        ref_to_callee_deps: stage3.ref_to_callee_deps,
        zst_to_callee_deps: stage3.zst_to_callee_deps,
        erased_callee_deps: stage3.erased_callee_deps,
    });

    let had_disqualified_adt_candidate =
        any_conflict || facts.safe_erased_adt_fields.len() < active_keys.len();

    Some(ErasedCastSolveResult {
        facts,
        had_disqualified_adt_candidate,
    })
}

fn hash_type_set_slice(hasher: &mut Hasher128, ref_types: &[TypeId], set: &BTreeSet<TypeId>) {
    let mut matched: Vec<TypeId> = Vec::new();
    if ref_types.len() <= set.len() {
        for &ty in ref_types {
            if set.contains(&ty) {
                matched.push(ty);
            }
        }
    } else {
        for &ty in set {
            if ref_types.binary_search(&ty).is_ok() {
                matched.push(ty);
            }
        }
    }
    hasher.write(&(matched.len() as u64).to_le_bytes());
    for ty in matched {
        hasher.write(&ty.0.to_le_bytes());
    }
}

const ITEM_ID_MIN: ItemId = ItemId {
    definition: DefinitionId {
        crate_id: 0,
        local_hash: 0,
    },
    instantiation: 0,
};

const ITEM_ID_MAX: ItemId = ItemId {
    definition: DefinitionId {
        crate_id: u64::MAX,
        local_hash: u64::MAX,
    },
    instantiation: u128::MAX,
};

/// Hashes ONLY the slice of [`ErasedCastFacts`] observable by a partition whose transitively
/// referenced types are `repr_facts.referenced_types`.
pub(crate) fn hash_partition_erased_cast_slice(
    hasher: &mut Hasher128,
    repr_facts: &PartitionReprFacts,
    facts: Option<&ErasedCastFacts>,
) {
    hasher.write(b"mires.thin_lto.ecast_slice.v2\0");
    let Some(facts) = facts else {
        hasher.write(&[0]);
        return;
    };
    hasher.write(&[1]);
    if facts.erased_cast_targets.is_empty()
        && facts.non_arith_zst_erasers.is_empty()
        && facts.safe_erased_adt_fields.is_empty()
        && facts.safe_erased_adt_callees.is_empty()
        && facts.adt_key_fn_fidx.is_empty()
    {
        hasher.write(&[0]);
        return;
    }
    hasher.write(&[1]);

    let is_strictly_sorted = repr_facts.referenced_types.windows(2).all(|w| w[0] < w[1]);
    let dedup_buf: Vec<TypeId>;
    let ref_types: &[TypeId] = if is_strictly_sorted {
        &repr_facts.referenced_types
    } else {
        let mut sorted = repr_facts.referenced_types.clone();
        sorted.sort_unstable();
        sorted.dedup();
        dedup_buf = sorted;
        &dedup_buf
    };

    hash_type_set_slice(hasher, ref_types, &facts.erased_cast_targets);
    hash_type_set_slice(hasher, ref_types, &facts.non_arith_zst_erasers);

    let mut matched_fields: Vec<AdtFieldKey> = Vec::new();
    if ref_types.len() <= facts.safe_erased_adt_fields.len() {
        for &ty in ref_types {
            for &entry in facts
                .safe_erased_adt_fields
                .range((ty, 0, 0)..=(ty, u32::MAX, u32::MAX))
            {
                matched_fields.push(entry);
            }
        }
    } else {
        for &entry in &facts.safe_erased_adt_fields {
            if ref_types.binary_search(&entry.0).is_ok() {
                matched_fields.push(entry);
            }
        }
    }
    hasher.write(&(matched_fields.len() as u64).to_le_bytes());
    for (adt_ty, variant, ptr_fidx) in matched_fields {
        hasher.write(&adt_ty.0.to_le_bytes());
        hasher.write(&variant.to_le_bytes());
        hasher.write(&ptr_fidx.to_le_bytes());
    }

    let mut matched_callees: Vec<(AdtFieldKey, ItemId)> = Vec::new();
    if ref_types.len() <= facts.safe_erased_adt_callees.len() {
        for &ty in ref_types {
            for &entry in facts
                .safe_erased_adt_callees
                .range(((ty, 0, 0), ITEM_ID_MIN)..=((ty, u32::MAX, u32::MAX), ITEM_ID_MAX))
            {
                matched_callees.push(entry);
            }
        }
    } else {
        for &entry in &facts.safe_erased_adt_callees {
            let ((adt_ty, _, _), _) = entry;
            if ref_types.binary_search(&adt_ty).is_ok() {
                matched_callees.push(entry);
            }
        }
    }
    hasher.write(&(matched_callees.len() as u64).to_le_bytes());
    for ((adt_ty, variant, ptr_fidx), item) in matched_callees {
        hasher.write(&adt_ty.0.to_le_bytes());
        hasher.write(&variant.to_le_bytes());
        hasher.write(&ptr_fidx.to_le_bytes());
        hasher.write(&item.definition.crate_id.to_le_bytes());
        hasher.write(&item.definition.local_hash.to_le_bytes());
        hasher.write(&item.instantiation.to_le_bytes());
    }

    let mut matched_fn_fields: Vec<(AdtFieldKey, u32)> = Vec::new();
    if ref_types.len() <= facts.adt_key_fn_fidx.len() {
        for &ty in ref_types {
            for (&key, &fn_fidx) in facts
                .adt_key_fn_fidx
                .range((ty, 0, 0)..=(ty, u32::MAX, u32::MAX))
            {
                matched_fn_fields.push((key, fn_fidx));
            }
        }
    } else {
        for (&key, &fn_fidx) in &facts.adt_key_fn_fidx {
            if ref_types.binary_search(&key.0).is_ok() {
                matched_fn_fields.push((key, fn_fidx));
            }
        }
    }
    hasher.write(&(matched_fn_fields.len() as u64).to_le_bytes());
    for ((adt_ty, variant, ptr_fidx), fn_fidx) in matched_fn_fields {
        hasher.write(&adt_ty.0.to_le_bytes());
        hasher.write(&variant.to_le_bytes());
        hasher.write(&ptr_fidx.to_le_bytes());
        hasher.write(&fn_fidx.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, ValueDef, ValueId,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, CastKind, DefinitionId, DirectItemRef, ItemId, Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts, PointerForm, SigAbi,
        SigDescriptor, TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::object::ItemKind;

    use super::*;
    use crate::item::{ItemMap, LinkItem, LinkJir, Linkage};
    use crate::lower::js::ptr::compute_erased_cast_facts;

    fn item_id(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: n,
            },
            instantiation: 0,
        }
    }

    fn mk_desc(
        id: TypeId,
        kind: TypeKind,
        size: u64,
        is_indirect: bool,
        pointer_form: Option<PointerForm>,
        fields: Vec<FieldDescriptor>,
    ) -> TypeDescriptor {
        let layout = if size == 0 {
            LayoutFacts::zst()
        } else {
            LayoutFacts::sized(size, NonZeroU64::new(size.min(4)).expect("non-zero align"))
        };
        let shape = if let Some(pf) = pointer_form {
            mires_object::jir::types::JsShape::Pointer(pf)
        } else if !fields.is_empty() && !matches!(kind, TypeKind::Adt { .. }) {
            mires_object::jir::types::JsShape::PositionalFields(
                mires_object::index_vec::IndexVec::from(fields),
            )
        } else {
            mires_object::jir::types::JsShape::Plain
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout,
            js: JsFacts {
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape,
                is_freeze: false,
            },
        }
    }

    fn mk_link_fn(name: &str, interns: Arc<Interns>) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        LinkItem {
            name: js_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            synthesized: None,
            jir: LinkJir::SummaryOnly {
                summary: std::sync::Arc::new(ItemSummary::synthetic_available(js_name, None)),
                linked_interns: Some(interns),
            },
        }
    }

    fn mk_non_jir_fn(name: &str, js: &str) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            synthesized: None,
            jir: LinkJir::Synthesized,
        }
    }

    fn mk_func(
        id: ItemId,
        params: Vec<TypeId>,
        result_ty: TypeId,
        extra_values: Vec<TypeId>,
        plain_ops: Vec<Op>,
        term: RTerm,
    ) -> Func {
        let mut values: IndexVec<ValueId, ValueDef> = IndexVec::new();
        let mut entry_params = Vec::with_capacity(params.len());
        for &ty in &params {
            let v = values.push(ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            entry_params.push(v);
        }
        for ty in extra_values {
            values.push(ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
        }
        Func {
            item: id,
            sig: Signature {
                arguments: params,
                result: result_ty,
                abi: AbiSignature::default(),
            },
            values,
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: entry_params,
                plain_ops,
                term,
            }]),
        }
    }

    #[test]
    fn wire_round_trip_and_corrupt_rejection() {
        let spec_a = CandidateSpec {
            adt_ty: TypeId(10),
            variant: 0,
            ptr_fidx: 0,
            fn_fidx: 1,
            zst_pointee: TypeId(1),
            param_idx: 0,
        };
        let spec_b = CandidateSpec {
            adt_ty: TypeId(10),
            variant: 0,
            ptr_fidx: 0,
            fn_fidx: 2,
            zst_pointee: TypeId(1),
            param_idx: 1,
        };
        let facts = PartitionErasedCastFacts {
            has_opaque_or_thin_fn: false,
            has_non_jir_js_fn: true,
            erased_cast_targets: vec![TypeId(2), TypeId(3)],
            ref_to_arith_raw_types: vec![TypeId(4)],
            ref_rev_edges: vec![(TypeId(4), vec![TypeId(5)])],
            zst_to_ref_deps: vec![(TypeId(1), vec![TypeId(5)])],
            erased_ref_deps: vec![(
                TypeId(5),
                TypeId(1),
                vec![
                    ((TypeId(10), 0, 0), Some(item_id(42))),
                    ((TypeId(10), 0, 0), None),
                ],
            )],
            candidate_zsts: vec![TypeId(1)],
            disqualified_zsts: vec![TypeId(6)],
            zst_rev_edges: vec![(TypeId(6), vec![TypeId(1)])],
            ref_to_zst_deps: vec![(TypeId(4), vec![TypeId(1)])],
            adt_candidates: vec![
                ((TypeId(10), 0, 0), Some(spec_a)),
                ((TypeId(11), 1, 0), None),
            ],
            disqualified_specs: vec![spec_b],
            recorded_callees: vec![(
                spec_a,
                vec![RecordedCallee {
                    item: Some(item_id(42)),
                    param_idx: 0,
                    ref_pointee: TypeId(2),
                    ref_pointee_is_zst: false,
                }],
            )],
            disqualified_opaque_adts: vec![TypeId(99)],
            disqualified_opaque_fields: vec![(TypeId(88), 0, 1)],
        };

        let bytes = facts.to_wire_bytes();
        let decoded = PartitionErasedCastFacts::from_wire_bytes(&bytes)
            .expect("valid PartitionErasedCastFacts must decode");
        assert_eq!(decoded, facts);

        // Trailing byte must fail closed.
        let mut trailing = bytes.clone();
        trailing.push(0xAA);
        assert!(PartitionErasedCastFacts::from_wire_bytes(&trailing).is_none());

        // Truncated buffer must fail closed.
        assert!(PartitionErasedCastFacts::from_wire_bytes(&bytes[..bytes.len() / 2]).is_none());

        // Wrong schema version must fail closed.
        let mut wrong_schema = bytes;
        wrong_schema[0] = (PARTITION_ERASED_CAST_FACTS_SCHEMA as u8).wrapping_add(1);
        assert!(PartitionErasedCastFacts::from_wire_bytes(&wrong_schema).is_none());

        // Out-of-bounds TypeId pool index must fail closed.
        let bad_wire: WirePartitionErasedCastFacts = (
            (
                PARTITION_ERASED_CAST_FACTS_SCHEMA,
                vec![TypeId(1)],
                vec![],
                false,
                false,
            ),
            (vec![99], vec![], vec![], vec![], vec![], vec![], vec![]),
            (vec![], vec![], vec![], vec![], vec![], vec![], vec![]),
        );
        let bad_bytes = postcard::to_allocvec(&bad_wire).expect("encode bad wire");
        assert!(PartitionErasedCastFacts::from_wire_bytes(&bad_bytes).is_none());
    }

    struct SplitCarrierTypes {
        interns: Arc<Interns>,
        t_u32: TypeId,
        t_ptr_unit: TypeId,
        t_ref_u32: TypeId,
        t_ptr_u32: TypeId,
        t_fn_ptr_erased: TypeId,
        t_fn_def_callee: TypeId,
        t_carrier: TypeId,
        t_fn_ptr_other: TypeId,
        callee_id: ItemId,
    }

    fn build_split_carrier_types() -> SplitCarrierTypes {
        let mut interns = Interns::new();
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_ptr_unit = TypeId(3);
        let t_ref_u32 = TypeId(4);
        let t_ptr_u32 = TypeId(5);
        let t_fn_ptr_erased = TypeId(6);
        let t_fn_def_callee = TypeId(7);
        let t_carrier = TypeId(8);
        let t_fn_ptr_other = TypeId(9);
        let callee_id = item_id(100);

        let sig_erased = interns.intern_sig(SigDescriptor {
            inputs: vec![t_ptr_unit],
            output: t_u32,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let sig_concrete = interns.intern_sig(SigDescriptor {
            inputs: vec![t_ref_u32],
            output: t_u32,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let sig_other = interns.intern_sig(SigDescriptor {
            inputs: vec![t_ptr_unit, t_ptr_unit],
            output: t_u32,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let s_carrier = interns.intern_str("Carrier");
        let s_p = interns.intern_str("p");
        let s_f = interns.intern_str("f");
        let s_g = interns.intern_str("g");
        let s_callee = interns.intern_str("callee_fn");

        interns.intern_type(mk_desc(
            t_unit,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            None,
            Vec::new(),
        ));
        interns.intern_type(mk_desc(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
            Vec::new(),
        ));
        interns.intern_type(mk_desc(
            t_ptr_unit,
            TypeKind::RawPointer {
                pointee: t_unit,
                mutable: false,
            },
            4,
            false,
            Some(PointerForm::Slot),
            Vec::new(),
        ));
        interns.intern_type(mk_desc(
            t_ref_u32,
            TypeKind::Reference {
                pointee: t_u32,
                mutable: false,
            },
            4,
            false,
            Some(PointerForm::Slot),
            Vec::new(),
        ));
        interns.intern_type(mk_desc(
            t_ptr_u32,
            TypeKind::RawPointer {
                pointee: t_u32,
                mutable: false,
            },
            4,
            false,
            Some(PointerForm::Slot),
            Vec::new(),
        ));
        interns.intern_type(mk_desc(
            t_fn_ptr_erased,
            TypeKind::FnPtr { sig: sig_erased },
            4,
            false,
            None,
            Vec::new(),
        ));
        interns.intern_type(mk_desc(
            t_fn_ptr_other,
            TypeKind::FnPtr { sig: sig_other },
            4,
            false,
            None,
            Vec::new(),
        ));
        interns.intern_type(mk_desc(
            t_fn_def_callee,
            TypeKind::FnDef {
                def: callee_id.definition,
                sig: sig_concrete,
                instance: Some(DirectItemRef {
                    item: callee_id,
                    link_name: s_callee,
                }),
            },
            0,
            false,
            None,
            Vec::new(),
        ));
        let carrier_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_p),
                ty: t_ptr_unit,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f),
                ty: t_fn_ptr_erased,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_g),
                ty: t_fn_ptr_other,
                offset: 8,
            },
        ];
        // Carrier has TWO FnPtr fields taking `*const ()` (`f` and `g`) to verify CandidateSpec
        // keying keeps unrelated structural pairs isolated from the real `(ptr=0, fn=1, param=0)`.
        interns.intern_type(mk_desc(
            t_carrier,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 500,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_carrier,
                    fields: mires_object::index_vec::IndexVec::from(carrier_fields.clone()),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            12,
            true,
            None,
            carrier_fields,
        ));
        SplitCarrierTypes {
            interns: Arc::new(interns),
            t_u32,
            t_ptr_unit,
            t_ref_u32,
            t_ptr_u32,
            t_fn_ptr_erased,
            t_fn_def_callee,
            t_carrier,
            t_fn_ptr_other,
            callee_id,
        }
    }

    #[test]
    fn compositional_matches_monolithic_across_split_partitions() {
        let SplitCarrierTypes {
            interns,
            t_u32,
            t_ptr_unit,
            t_ref_u32,
            t_ptr_u32,
            t_fn_ptr_erased,
            t_fn_def_callee,
            t_carrier,
            t_fn_ptr_other,
            callee_id,
        } = build_split_carrier_types();
        let ctor_id = item_id(101);
        let reader_id = item_id(102);

        // Partition 1: `callee_fn(r: &u32) -> u32 { *r }` (safe single-element callee).
        let f_callee = mk_func(
            callee_id,
            vec![t_ref_u32],
            t_u32,
            vec![t_u32],
            vec![Op::value(
                ValueId(1),
                OriginId(0),
                OpKind::Deref(ValueId(0)),
            )],
            RTerm::Return(Some(ValueId(1))),
        );

        // Partition 2: `ctor(r: &u32, fdef: FnDef(callee), other: fn(*const (), *const ()) -> u32) -> Carrier`
        let f_ctor = mk_func(
            ctor_id,
            vec![t_ref_u32, t_fn_def_callee, t_fn_ptr_other],
            t_carrier,
            vec![t_ptr_unit, t_fn_ptr_erased, t_carrier],
            vec![
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ref_u32,
                        to: t_ptr_unit,
                    },
                ),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(1),
                        from: t_fn_def_callee,
                        to: t_fn_ptr_erased,
                    },
                ),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::Aggregate {
                        ty: t_carrier,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(3), ValueId(4), ValueId(2)],
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(5))),
        );

        // Partition 3: `reader(c: Carrier, p: *const ()) -> u32` calls `(c.f)(c.p)` and casts `p -> *const u32`.
        let f_reader = mk_func(
            reader_id,
            vec![t_carrier, t_ptr_unit],
            t_u32,
            vec![t_ptr_unit, t_fn_ptr_erased, t_u32, t_ptr_u32],
            vec![
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(0),
                        variant: Some(0),
                        field: 0,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(0),
                        variant: Some(0),
                        field: 1,
                    },
                ),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::Call {
                        callee: RCallee::Indirect {
                            function: ValueId(3),
                            signature: t_fn_ptr_erased,
                        },
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: t_ptr_unit,
                        to: t_ptr_u32,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(4))),
        );

        let n_callee = JsName::new("callee_fn".to_owned());
        let n_ctor = JsName::new("ctor".to_owned());
        let n_reader = JsName::new("reader".to_owned());

        let mut table = BTreeMap::new();
        table.insert(
            n_callee.clone(),
            mk_link_fn("callee_fn", Arc::clone(&interns)),
        );
        table.insert(n_ctor.clone(), mk_link_fn("ctor", Arc::clone(&interns)));
        table.insert(n_reader.clone(), mk_link_fn("reader", Arc::clone(&interns)));

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(n_callee.clone(), Ok(f_callee.clone()));
        funcs.insert(n_ctor.clone(), Ok(f_ctor.clone()));
        funcs.insert(n_reader.clone(), Ok(f_reader.clone()));

        let monolithic = compute_erased_cast_facts(
            &[
                (&f_callee, &interns),
                (&f_ctor, &interns),
                (&f_reader, &interns),
            ],
            true,
        );

        let p1 = scan_partition_erased_cast_facts(&table, &funcs, std::slice::from_ref(&n_callee));
        let p2 = scan_partition_erased_cast_facts(&table, &funcs, std::slice::from_ref(&n_ctor));
        let p3 = scan_partition_erased_cast_facts(&table, &funcs, std::slice::from_ref(&n_reader));

        // Round-trip every partition through the disk wire format before solving.
        let p1_rt = PartitionErasedCastFacts::from_wire_bytes(&p1.to_wire_bytes()).unwrap();
        let p2_rt = PartitionErasedCastFacts::from_wire_bytes(&p2.to_wire_bytes()).unwrap();
        let p3_rt = PartitionErasedCastFacts::from_wire_bytes(&p3.to_wire_bytes()).unwrap();

        let mut loaded_items = Vec::new();
        let solved =
            solve_erased_cast_facts_with_loader(&[&p1_rt, &p2_rt, &p3_rt], true, |id, visit| {
                loaded_items.push(id);
                if id == callee_id {
                    visit(&f_callee, &interns);
                } else if id == ctor_id {
                    visit(&f_ctor, &interns);
                } else if id == reader_id {
                    visit(&f_reader, &interns);
                }
            })
            .expect("all JIR functions must solve");

        assert_eq!(solved.facts, monolithic);
        assert!(solved.facts.erased_cast_targets.contains(&t_u32));
        assert!(solved
            .facts
            .safe_erased_adt_fields
            .contains(&(t_carrier, 0, 0)));
        assert!(!solved.had_disqualified_adt_candidate);
        assert_eq!(loaded_items, vec![callee_id]);

        // Non-JIR JS fn without `__rt.thin(` forces targets-only mode (`allow_non_arith_zst = false`).
        let n_js = JsName::new("js_helper".to_owned());
        table.insert(
            n_js.clone(),
            mk_non_jir_fn("js_helper", "function js_helper() {}"),
        );
        let p_js = scan_partition_erased_cast_facts(&table, &funcs, &[n_js]);
        assert!(p_js.has_non_jir_js_fn);
        let targets_only =
            solve_erased_cast_facts_with_loader(&[&p1_rt, &p2_rt, &p3_rt, &p_js], true, |_, _| {
                unreachable!("targets-only must not load Stage 3 callees")
            })
            .expect("non-thin JS fn keeps targets-only facts");
        assert_eq!(
            targets_only.facts.erased_cast_targets,
            monolithic.erased_cast_targets
        );
        assert!(targets_only.facts.non_arith_zst_erasers.is_empty());
        assert!(targets_only.facts.safe_erased_adt_fields.is_empty());
        assert!(targets_only.had_disqualified_adt_candidate);

        // Non-JIR JS fn containing `__rt.thin(` fails closed to `None`.
        let n_thin = JsName::new("js_thin".to_owned());
        table.insert(
            n_thin.clone(),
            mk_non_jir_fn("js_thin", "function js_thin(x) { return __rt.thin(x); }"),
        );
        let p_thin = scan_partition_erased_cast_facts(&table, &funcs, &[n_thin]);
        assert!(p_thin.has_opaque_or_thin_fn);
        assert!(solve_erased_cast_facts_with_loader(
            &[&p1_rt, &p2_rt, &p3_rt, &p_thin],
            true,
            |_, _| {},
        )
        .is_none());
    }

    #[test]
    fn slice_hash_ignores_unreferenced_types() {
        let repr = PartitionReprFacts {
            referenced_types: vec![TypeId(2), TypeId(8)],
            ..PartitionReprFacts::default()
        };
        let mut facts_a = ErasedCastFacts::default();
        facts_a.erased_cast_targets.insert(TypeId(2));
        facts_a.non_arith_zst_erasers.insert(TypeId(999));
        facts_a.safe_erased_adt_fields.insert((TypeId(8), 0, 0));
        facts_a
            .safe_erased_adt_callees
            .insert(((TypeId(8), 0, 0), item_id(1)));
        facts_a.adt_key_fn_fidx.insert((TypeId(8), 0, 0), 1);

        let mut facts_b = facts_a.clone();
        facts_b.erased_cast_targets.insert(TypeId(777));
        facts_b.non_arith_zst_erasers.remove(&TypeId(999));
        facts_b.safe_erased_adt_fields.insert((TypeId(777), 0, 0));
        facts_b
            .safe_erased_adt_callees
            .insert(((TypeId(777), 0, 0), item_id(99)));
        facts_b.adt_key_fn_fidx.insert((TypeId(777), 0, 0), 1);

        let hash_of = |facts: Option<&ErasedCastFacts>| {
            let mut h = Hasher128::new();
            hash_partition_erased_cast_slice(&mut h, &repr, facts);
            h.finish()
        };

        assert_eq!(
            hash_of(Some(&facts_a)),
            hash_of(Some(&facts_b)),
            "edits to unreferenced types must not bust this partition's erased-cast slice"
        );
        assert_ne!(
            hash_of(Some(&facts_a)),
            hash_of(None),
            "Conservative (None) must hash differently from Some(facts)"
        );

        let mut facts_c = facts_a.clone();
        facts_c.safe_erased_adt_fields.remove(&(TypeId(8), 0, 0));
        assert_ne!(
            hash_of(Some(&facts_a)),
            hash_of(Some(&facts_c)),
            "change to a referenced ADT safe field must change the slice hash"
        );

        let mut facts_d = facts_a.clone();
        facts_d
            .safe_erased_adt_callees
            .insert(((TypeId(8), 0, 0), item_id(2)));
        assert_ne!(
            hash_of(Some(&facts_a)),
            hash_of(Some(&facts_d)),
            "change to a referenced ADT per-callee entry must change the slice hash"
        );
    }

    fn add_bad_callee_types(
        base: &mut SplitCarrierTypes,
        bad_callee_id: ItemId,
    ) -> (TypeId, TypeId) {
        let t_fn_def_bad = TypeId(10);
        let t_usize = TypeId(11);
        let interns_mut = Arc::get_mut(&mut base.interns).expect("unique test Interns");
        let sig_concrete = interns_mut.intern_sig(SigDescriptor {
            inputs: vec![base.t_ref_u32],
            output: base.t_u32,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let s_bad = interns_mut.intern_str("callee_bad");
        interns_mut.intern_type(mk_desc(
            t_fn_def_bad,
            TypeKind::FnDef {
                def: bad_callee_id.definition,
                sig: sig_concrete,
                instance: Some(DirectItemRef {
                    item: bad_callee_id,
                    link_name: s_bad,
                }),
            },
            0,
            false,
            None,
            Vec::new(),
        ));
        interns_mut.intern_type(mk_desc(
            t_usize,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
            Vec::new(),
        ));
        (t_fn_def_bad, t_usize)
    }

    #[test]
    fn per_callee_safety_compositional_matches_monolithic_with_mixed_safe_and_unsafe_callees() {
        let mut base = build_split_carrier_types();
        let bad_callee_id = item_id(200);
        let (t_fn_def_bad, t_usize) = add_bad_callee_types(&mut base, bad_callee_id);

        let SplitCarrierTypes {
            interns,
            t_u32,
            t_ptr_unit,
            t_ref_u32,
            t_ptr_u32,
            t_fn_ptr_erased,
            t_fn_def_callee,
            t_carrier,
            t_fn_ptr_other,
            callee_id,
        } = base;
        let ctor_ok_id = item_id(101);
        let ctor_bad_id = item_id(102);
        let reader_id = item_id(103);

        // Safe callee: `callee_fn(r: &u32) -> u32 { *r }`.
        let f_callee_ok = mk_func(
            callee_id,
            vec![t_ref_u32],
            t_u32,
            vec![t_u32],
            vec![Op::value(
                ValueId(1),
                OriginId(0),
                OpKind::Deref(ValueId(0)),
            )],
            RTerm::Return(Some(ValueId(1))),
        );
        // Unsafe callee: performs `BinaryOp::Offset` on `&u32`.
        let f_callee_bad = mk_func(
            bad_callee_id,
            vec![t_ref_u32],
            t_u32,
            vec![t_ptr_u32, t_usize, t_ptr_u32, t_u32],
            vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: mires_jir_ssa::repr::Root::Value(ValueId(0)),
                        path: vec![mires_jir_ssa::repr::Proj::Deref],
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                        bits: 1,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Binary {
                        op: mires_object::jir::semantic::BinaryOp::Offset,
                        l: ValueId(1),
                        r: ValueId(2),
                        ty: t_ptr_u32,
                    },
                ),
                Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(3))),
            ],
            RTerm::Return(Some(ValueId(4))),
        );

        let mk_ctor = |id: ItemId, fn_def_ty: TypeId| {
            mk_func(
                id,
                vec![t_ref_u32, fn_def_ty, t_fn_ptr_other],
                t_carrier,
                vec![t_ptr_unit, t_fn_ptr_erased, t_carrier],
                vec![
                    Op::value(
                        ValueId(3),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ref_u32,
                            to: t_ptr_unit,
                        },
                    ),
                    Op::value(
                        ValueId(4),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(1),
                            from: fn_def_ty,
                            to: t_fn_ptr_erased,
                        },
                    ),
                    Op::value(
                        ValueId(5),
                        OriginId(0),
                        OpKind::Aggregate {
                            ty: t_carrier,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(3), ValueId(4), ValueId(2)],
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(5))),
            )
        };
        let f_ctor_ok = mk_ctor(ctor_ok_id, t_fn_def_callee);
        let f_ctor_bad = mk_ctor(ctor_bad_id, t_fn_def_bad);
        let f_reader = mk_func(
            reader_id,
            vec![t_carrier],
            t_u32,
            vec![t_ptr_unit, t_fn_ptr_erased, t_u32],
            vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(0),
                        variant: Some(0),
                        field: 0,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(0),
                        variant: Some(0),
                        field: 1,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Call {
                        callee: RCallee::Indirect {
                            function: ValueId(2),
                            signature: t_fn_ptr_erased,
                        },
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(3))),
        );

        let names = [
            JsName::new("callee_ok".to_owned()),
            JsName::new("callee_bad".to_owned()),
            JsName::new("ctor_ok".to_owned()),
            JsName::new("ctor_bad".to_owned()),
            JsName::new("reader".to_owned()),
        ];
        let body_list = [f_callee_ok, f_callee_bad, f_ctor_ok, f_ctor_bad, f_reader];
        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for (name, func) in names.iter().zip(body_list.iter()) {
            table.insert(
                name.clone(),
                mk_link_fn(name.as_str(), Arc::clone(&interns)),
            );
            funcs.insert(name.clone(), Ok(func.clone()));
        }

        let mono_slice: Vec<(&Func, &Interns)> =
            body_list.iter().map(|f| (f, interns.as_ref())).collect();
        let monolithic = compute_erased_cast_facts(&mono_slice, true);

        let parts: Vec<PartitionErasedCastFacts> = names
            .iter()
            .map(|n| {
                let raw = scan_partition_erased_cast_facts(&table, &funcs, std::slice::from_ref(n));
                PartitionErasedCastFacts::from_wire_bytes(&raw.to_wire_bytes())
                    .expect("wire round-trip")
            })
            .collect();
        let part_refs: Vec<&PartitionErasedCastFacts> = parts.iter().collect();
        let solved = solve_erased_cast_facts_with_loader(&part_refs, true, |id, visit| {
            for f in &body_list {
                if f.item == id {
                    visit(f, &interns);
                }
            }
        })
        .expect("mixed per-callee partition solve");

        assert_eq!(solved.facts, monolithic);
        let key = (t_carrier, 0, 0);
        assert!(
            solved.facts.safe_erased_adt_fields.is_empty(),
            "whole-field safety must stay empty when any callee is unsafe"
        );
        assert!(solved
            .facts
            .safe_erased_adt_callees
            .contains(&(key, callee_id)));
        assert!(!solved
            .facts
            .safe_erased_adt_callees
            .contains(&(key, bad_callee_id)));
        assert_eq!(solved.facts.adt_key_fn_fidx.get(&key), Some(&1));
        assert!(solved.had_disqualified_adt_candidate);
    }
}
