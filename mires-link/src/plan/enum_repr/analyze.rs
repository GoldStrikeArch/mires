//! Enum layout classification, newtype erasure selection, niche/discriminant/flat-tag/null-niche
//! eligibility solvers, and deep-immutability analysis.
//!
//! All core selection rules are generic over [`TypeUniverse`] so whole-program (`specialize_table`)
//! and ThinLTO partition (`solve_repr_plans_from_partition_facts`) pipelines execute one shared
//! implementation.

use std::collections::BTreeMap;

use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::TypeId;
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, EnumTagLayout, FieldDescriptor, FieldIdx,
    IntRepr, IntWidth, IteratorIdentity, NominalAbi, PinnedBoundary, RepresentationCandidate,
    SpecializedEnumRepr, TaggedIntPayloadKind, TaggedIntRepr, TaggedIntVariant, TransparentField,
    TypeDescriptor, TypeKind, TypeofTag, TypeofUnionRepr, TypeofVariant, VariantIdx, WireEnumRepr,
    MAX_TAGGED_INT_VARIANTS, MAX_TYPEOF_UNION_VARIANTS,
};

use crate::analysis::type_escape::{transparent_step, TypeCycleGuard, TypeEscapeAudit};
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{JsName, LinkItem};
use crate::opts::Opts;
use crate::plan::names::NamePool;

use super::scan::{ENUM_SHAPE_V0_SINGLE_IS_0, ENUM_SHAPE_V1_SINGLE_IS_0};
use super::universe::{GlobalTypeUniverse, TypeLookup, TypeUniverse};
use super::EnumReprPlan;

/// Selects eligible internal single-non-ZST-field newtype structs (such as `Rc<T>`, `Arc<T>`,
/// and user wrapper structs) whose layout matches their offset-0 sole non-ZST field and that
/// never cross a boundary or `ConstTree::Aggregate`.
pub(super) fn select_newtype_erasures(
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
    cast_pairs: &[(TypeId, TypeId)],
) -> BTreeMap<TypeId, TransparentField> {
    let universe = GlobalTypeUniverse {
        types: global_types,
        audit,
    };
    select_newtype_erasures_in(&universe, cast_pairs.iter().copied())
}

/// Shared newtype-erasure solver executed by both whole-program and ThinLTO partition planners.
pub(super) fn select_newtype_erasures_in<U: TypeUniverse>(
    u: &U,
    cast_pairs: impl IntoIterator<Item = (TypeId, TypeId)>,
) -> BTreeMap<TypeId, TransparentField> {
    let mut cands = collect_newtype_candidates(u);
    if cands.is_empty() {
        return BTreeMap::new();
    }
    prune_cyclic_newtypes(u, &mut cands);
    if !cands.is_empty() {
        enforce_cast_pair_lockstep(u, cast_pairs, &mut cands);
    }
    cands.into_btree_map()
}

fn collect_newtype_candidates<U: TypeUniverse>(u: &U) -> LookupMap<TypeId, TransparentField> {
    let mut cands: LookupMap<TypeId, TransparentField> = LookupMap::new();
    u.for_each_key(|key| {
        let id = u.type_id(key);
        let desc = u.desc_by_key(key);
        if u.is_newtype_or_enum_pinned(key)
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
            || desc.js.unsized_tail().is_some()
        {
            return;
        }
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return;
        };
        let Some((field_idx, inner_ty)) = u.single_non_zst_field(fields) else {
            return;
        };
        let Some(field_desc) = fields.get(field_idx) else {
            return;
        };
        if field_desc.offset != 0 {
            return;
        }
        let Some(inner_desc) = u.get(inner_ty) else {
            return;
        };
        if !inner_desc.layout.is_sized()
            || inner_desc.layout.is_zst()
            || desc.layout.size().is_none()
            || desc.layout.size() != inner_desc.layout.size()
            || matches!(
                inner_desc.kind,
                TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never
            )
            || u.is_uninhabited(inner_ty)
            || inner_desc.js.unsized_tail().is_some()
            || inner_desc.js.crosses_transparent_union
        {
            return;
        }
        cands.insert(
            id,
            TransparentField {
                field: field_idx,
                ty: inner_ty,
            },
        );
    });
    cands
}

/// Drops any wrapper cycle so topological erasure order is guaranteed acyclic.
fn prune_cyclic_newtypes<U: TypeUniverse>(u: &U, cands: &mut LookupMap<TypeId, TransparentField>) {
    let cyclic: Vec<TypeId> = cands
        .sorted_keys()
        .into_iter()
        .filter(|&start| {
            let mut cur = start;
            let mut seen = TypeCycleGuard::default();
            while seen.insert(cur) {
                let next = if let Some(tf) = cands.get(&cur) {
                    Some(tf.ty)
                } else {
                    u.get(cur).and_then(transparent_step)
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
}

/// Enforces lockstep erasure across `PointerCoercion` / `DynUpcast` / `Transmute` pairs between
/// two non-transparent structs (e.g. `CoerceUnsized` `Rc<T> -> Rc<dyn Trait>`), transitively
/// walking pointer pointees, single-non-ZST-field smart-pointer wrappers
/// (`Box`/`Rc`/`Unique`/`NonNull`), and unsized-tail struct fields.
fn enforce_cast_pair_lockstep<U: TypeUniverse>(
    u: &U,
    cast_pairs: impl IntoIterator<Item = (TypeId, TypeId)>,
    cands: &mut LookupMap<TypeId, TransparentField>,
) {
    let mut expanded_pairs: LookupSet<(TypeId, TypeId)> = LookupSet::new();
    let mut pair_worklist: Vec<(TypeId, TypeId)> = Vec::new();
    for (a, b) in cast_pairs {
        if expanded_pairs.insert((a, b)) {
            pair_worklist.push((a, b));
        }
    }
    if pair_worklist.is_empty() {
        return;
    }

    let single_non_zst_field_ty = |ty: TypeId| -> Option<TypeId> {
        let desc = u.get(ty)?;
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        u.single_non_zst_field(fields).map(|(_, inner)| inner)
    };

    while let Some((a, b)) = pair_worklist.pop() {
        let a_p = u.peel(a);
        let b_p = u.peel(b);
        if (a_p, b_p) != (a, b) && expanded_pairs.insert((a_p, b_p)) {
            pair_worklist.push((a_p, b_p));
        }
        let (Some(da), Some(db)) = (u.get(a_p), u.get(b_p)) else {
            continue;
        };
        match (&da.kind, &db.kind) {
            (
                TypeKind::Reference { pointee: pa, .. } | TypeKind::RawPointer { pointee: pa, .. },
                TypeKind::Reference { pointee: pb, .. } | TypeKind::RawPointer { pointee: pb, .. },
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
                if let Some(tail_tf) = db.js.unsized_tail().or_else(|| da.js.unsized_tail()) {
                    if let (Some(ta), Some(tb)) = (fa.get(tail_tf.field), fb.get(tail_tf.field)) {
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
        u.get(ty).is_some_and(|d| {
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
        .into_sorted_vec()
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

/// Candidate enum eligible for bottom-up `NullNiche`, `SentinelNiche`, `ErrBox`, or
/// `TypeofUnion` selection.
enum PassBCandidate<K> {
    Niche {
        depth: u32,
        key: K,
        none_variant: VariantIdx,
        some_variant: VariantIdx,
        some_field: FieldIdx,
        payload_ty: TypeId,
        /// True when the `none_variant` is uninhabited (e.g. `ControlFlow<Ordering, Infallible>`,
        /// `Result<T, Infallible>`). If niche selection fails (e.g. chunked build with
        /// null-inhabiting payload), such untagged `Variants::Single` enums must stay
        /// `WireEnumRepr::Tag` rather than falling back to `IntTag`.
        single_inhabited_untagged: bool,
        /// True when a `BoundaryKind::Option` enum is pinned solely by compiler-generated
        /// `FromJs`/`ToJs` codecs (`EXPORTED` without `HOST_BOUNDARY`/`REPR_C`/`UNLOWERED_REF`).
        /// Eligible ONLY for `ZeroNicheU32` / `NullNiche` (never `SentinelNiche` or `IntTag`).
        codec_only_option: bool,
    },
    ErrBox {
        depth: u32,
        key: K,
        ok_variant: VariantIdx,
        ok_field: FieldIdx,
        ok_ty: TypeId,
        err_variant: VariantIdx,
        err_field: FieldIdx,
    },
    TypeofUnion {
        depth: u32,
        key: K,
        len: u8,
        /// Per-variant sole non-ZST payload `(field_idx, field_ty)`, or `None` for all-ZST
        /// (`TypeofTag::Null`) variants.
        payloads: Box<[Option<(FieldIdx, TypeId)>; MAX_TYPEOF_UNION_VARIANTS]>,
    },
    TaggedInt {
        depth: u32,
        key: K,
        len: u8,
        /// Per-variant sole non-ZST payload `(field_idx, field_ty)`, or `None` for all-ZST unit
        /// variants.
        payloads: Box<[Option<(FieldIdx, TypeId)>; MAX_TAGGED_INT_VARIANTS]>,
    },
}

impl<K: Copy> PassBCandidate<K> {
    fn sort_key(&self) -> (u32, K) {
        match *self {
            Self::Niche { depth, key, .. }
            | Self::ErrBox { depth, key, .. }
            | Self::TypeofUnion { depth, key, .. }
            | Self::TaggedInt { depth, key, .. } => (depth, key),
        }
    }
}

/// Computes canonical bottom-up enum representation decisions over `global_types`.
pub(super) fn select_enum_reprs(
    table: &BTreeMap<JsName, LinkItem>,
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
    enum_key_shapes: &BTreeMap<TypeId, u8>,
    opts: &Opts,
) -> EnumReprPlan {
    let is_chunked = crate::link::is_chunked(opts, table);
    let (sentinel_candidate, err_box_candidate) = if is_chunked {
        (None, None)
    } else {
        let mut pool = NamePool::from_table(table);
        (pool.alloc_suffixed("$sn"), pool.alloc_suffixed("$er"))
    };
    select_enum_reprs_with_synthesized(
        sentinel_candidate,
        err_box_candidate,
        global_types,
        audit,
        enum_key_shapes,
    )
}

/// Computes canonical bottom-up enum representation decisions over `global_types` using
/// caller-supplied synthesized name candidates (`None` when chunk splitting is active or no name is
/// free).
pub(super) fn select_enum_reprs_with_synthesized(
    sentinel_candidate: Option<JsName>,
    err_box_candidate: Option<JsName>,
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
    enum_key_shapes: &BTreeMap<TypeId, u8>,
) -> EnumReprPlan {
    let universe = GlobalTypeUniverse {
        types: global_types,
        audit,
    };
    select_enum_reprs_in(&universe, sentinel_candidate, err_box_candidate, |id| {
        enum_key_shapes.get(&id).copied().unwrap_or(0)
    })
}

/// Shared bottom-up Pass A/B/C/D enum representation solver executed by both whole-program and
/// ThinLTO partition planners.
pub(super) fn select_enum_reprs_in<U: TypeUniverse>(
    u: &U,
    sentinel_candidate: Option<JsName>,
    err_box_candidate: Option<JsName>,
    enum_key_shape: impl Fn(TypeId) -> u8,
) -> EnumReprPlan {
    let mut decisions = u.new_decisions();
    let (candidates, mut pass_b_candidates) = collect_enum_candidates(u);
    let mut remaining_tag_enums = classify_pass_a_enums(
        u,
        &candidates,
        &enum_key_shape,
        &mut decisions,
        &mut pass_b_candidates,
    );
    resolve_pass_b_candidates(
        u,
        pass_b_candidates,
        sentinel_candidate.is_some(),
        err_box_candidate.is_some(),
        &mut decisions,
        &mut remaining_tag_enums,
    );

    // Pass C: All remaining internal `WireEnumRepr::Tag` enums -> `SpecializedEnumRepr::IntTag`.
    for (key, fieldless) in remaining_tag_enums {
        U::set_decision(
            &mut decisions,
            key,
            SpecializedEnumRepr::IntTag { fieldless },
        );
    }

    // Pass D: Materialize `EnumReprPlan` and identify deeply immutable `>=2`-variant
    // `IntTag { fieldless: false }` and `ErrBox` enums (`needs_clone = false`).
    let mut plan = EnumReprPlan::default();
    materialize_plan_and_immutability(u, &decisions, &mut plan);
    if plan.sentinel_niche_count() > 0 {
        plan.sentinel_none = sentinel_candidate;
    }
    if plan.err_box_count() > 0 {
        plan.err_box_ctor = err_box_candidate;
    }
    plan
}

/// Scans `u` for eligible internal `WireEnumRepr::Tag` enums, separating single-inhabited
/// 2-variant enums directly into Pass B niche candidates.
fn collect_enum_candidates<U: TypeUniverse>(u: &U) -> (Vec<U::Key>, Vec<PassBCandidate<U::Key>>) {
    let mut candidates: Vec<U::Key> = Vec::new();
    let mut pass_b_candidates: Vec<PassBCandidate<U::Key>> = Vec::new();

    u.for_each_key(|key| {
        let desc = u.desc_by_key(key);
        let enum_pinned = u.is_enum_pinned(key);
        let codec_only_option = enum_pinned
            && desc.boundary_kind() == BoundaryKind::Option
            && u.is_codec_only_exported_enum(key)
            && !u.is_vtable_concrete(key)
            && desc.tag_key().is_none();
        if (enum_pinned && !codec_only_option)
            || desc.abi() == NominalAbi::C
            || desc.boundary() != PinnedBoundary::None
            || desc.js.transparent.is_some()
        {
            return;
        }
        let Some(WireEnumRepr::Tag { fieldless }) = desc.js.enum_repr() else {
            return;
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
            return;
        };
        if variants.len() < 2 {
            return;
        }
        let untagged = tag_layout.is_untagged();
        let mut inhabited_count = 0usize;
        let mut first_inhabited = VariantIdx(0);
        for (v_idx, v) in variants.iter_enumerated() {
            if !v.fields.iter().any(|f| u.is_uninhabited(f.ty)) {
                if inhabited_count == 0 {
                    first_inhabited = v_idx;
                }
                inhabited_count += 1;
            }
        }
        if codec_only_option {
            if !fieldless && !untagged && variants.len() == 2 && inhabited_count == 2 {
                let v0_zst = variants[VariantIdx(0)]
                    .fields
                    .iter()
                    .all(|f| u.is_zst(f.ty));
                let v1_zst = variants[VariantIdx(1)]
                    .fields
                    .iter()
                    .all(|f| u.is_zst(f.ty));
                let niche = if v0_zst {
                    u.single_non_zst_field(&variants[VariantIdx(1)].fields).map(
                        |(some_field, payload_ty)| PassBCandidate::Niche {
                            depth: u.transparent_enum_depth(payload_ty),
                            key,
                            none_variant: VariantIdx(0),
                            some_variant: VariantIdx(1),
                            some_field,
                            payload_ty,
                            single_inhabited_untagged: false,
                            codec_only_option: true,
                        },
                    )
                } else if v1_zst {
                    u.single_non_zst_field(&variants[VariantIdx(0)].fields).map(
                        |(some_field, payload_ty)| PassBCandidate::Niche {
                            depth: u.transparent_enum_depth(payload_ty),
                            key,
                            none_variant: VariantIdx(1),
                            some_variant: VariantIdx(0),
                            some_field,
                            payload_ty,
                            single_inhabited_untagged: false,
                            codec_only_option: true,
                        },
                    )
                } else {
                    None
                };
                if let Some(cand @ PassBCandidate::Niche { payload_ty, .. }) = niche {
                    if !u.is_zst(payload_ty) && !u.is_uninhabited(payload_ty) {
                        pass_b_candidates.push(cand);
                    }
                }
            }
            return;
        }
        if inhabited_count == 1 {
            // Single-inhabited-variant 2-variant enum (e.g. `ControlFlow<Ordering, Infallible>`,
            // `Result<T, Infallible>`): unbox the sole inhabited single-non-ZST payload via
            // `NullNiche` / `SentinelNiche` so values never allocate `{ TAG, _0 }` wrappers.
            if !fieldless && variants.len() == 2 {
                let some_idx = first_inhabited;
                let none_idx = VariantIdx(1 - some_idx.as_u32());
                if let Some((some_field, payload_ty)) =
                    u.single_non_zst_field(&variants[some_idx].fields)
                {
                    if !u.is_zst(payload_ty) && !u.is_uninhabited(payload_ty) {
                        pass_b_candidates.push(PassBCandidate::Niche {
                            depth: u.transparent_enum_depth(payload_ty),
                            key,
                            none_variant: none_idx,
                            some_variant: some_idx,
                            some_field,
                            payload_ty,
                            single_inhabited_untagged: untagged,
                            codec_only_option: false,
                        });
                    }
                }
            }
            return;
        }
        if untagged || inhabited_count < 2 {
            return;
        }
        candidates.push(key);
    });

    (candidates, pass_b_candidates)
}

/// Pass A: All-ZST-field enums -> `IntTag { fieldless: true }`; 2-variant option-like or
/// `Result`-like enums -> Pass B; everything else -> Pass C.
fn classify_pass_a_enums<U: TypeUniverse>(
    u: &U,
    candidates: &[U::Key],
    enum_key_shape: &impl Fn(TypeId) -> u8,
    decisions: &mut U::DecisionMap,
    pass_b_candidates: &mut Vec<PassBCandidate<U::Key>>,
) -> Vec<(U::Key, bool)> {
    let mut remaining_tag_enums: Vec<(U::Key, bool)> = Vec::new();

    for &key in candidates {
        let desc = u.desc_by_key(key);
        let Some(WireEnumRepr::Tag { fieldless }) = desc.js.enum_repr() else {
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
        if fieldless
            || variants
                .iter()
                .all(|v| v.fields.iter().all(|f| u.is_zst(f.ty)))
        {
            U::set_decision(
                decisions,
                key,
                SpecializedEnumRepr::IntTag { fieldless: true },
            );
            continue;
        }
        if !fieldless && variants.len() == 2 {
            let v0_zst = variants[VariantIdx(0)]
                .fields
                .iter()
                .all(|f| u.is_zst(f.ty));
            let v1_zst = variants[VariantIdx(1)]
                .fields
                .iter()
                .all(|f| u.is_zst(f.ty));
            let niche = if v0_zst {
                u.single_non_zst_field(&variants[VariantIdx(1)].fields).map(
                    |(some_field, payload_ty)| PassBCandidate::Niche {
                        depth: u.transparent_enum_depth(payload_ty),
                        key,
                        none_variant: VariantIdx(0),
                        some_variant: VariantIdx(1),
                        some_field,
                        payload_ty,
                        single_inhabited_untagged: false,
                        codec_only_option: false,
                    },
                )
            } else if v1_zst {
                u.single_non_zst_field(&variants[VariantIdx(0)].fields).map(
                    |(some_field, payload_ty)| PassBCandidate::Niche {
                        depth: u.transparent_enum_depth(payload_ty),
                        key,
                        none_variant: VariantIdx(1),
                        some_variant: VariantIdx(0),
                        some_field,
                        payload_ty,
                        single_inhabited_untagged: false,
                        codec_only_option: false,
                    },
                )
            } else {
                None
            };
            if let Some(cand @ PassBCandidate::Niche { payload_ty, .. }) = niche {
                if !u.is_zst(payload_ty) && !u.is_uninhabited(payload_ty) {
                    pass_b_candidates.push(cand);
                    continue;
                }
            }
            if !v0_zst && !v1_zst && desc.tag_key().is_none() {
                if let Some(ok_idx) = result_ok_variant.filter(|&v| v.as_u32() < 2) {
                    let err_idx = VariantIdx(1 - ok_idx.as_u32());
                    let err_key_bit = if err_idx == VariantIdx(0) {
                        ENUM_SHAPE_V0_SINGLE_IS_0
                    } else {
                        ENUM_SHAPE_V1_SINGLE_IS_0
                    };
                    let shape = enum_key_shape(u.type_id(key));
                    if (shape & err_key_bit) != 0 {
                        if let (Some((ok_field, ok_ty)), Some((err_field, err_ty))) = (
                            u.single_non_zst_field(&variants[ok_idx].fields),
                            u.single_non_zst_field(&variants[err_idx].fields),
                        ) {
                            if !u.is_zst(ok_ty)
                                && !u.is_uninhabited(ok_ty)
                                && !u.is_zst(err_ty)
                                && !u.is_uninhabited(err_ty)
                            {
                                pass_b_candidates.push(PassBCandidate::ErrBox {
                                    depth: u.transparent_enum_depth(ok_ty),
                                    key,
                                    ok_variant: ok_idx,
                                    ok_field,
                                    ok_ty,
                                    err_variant: err_idx,
                                    err_field,
                                });
                                continue;
                            }
                        }
                    }
                }
            }
        }
        if !fieldless
            && desc.tag_key().is_none()
            && (2..=MAX_TAGGED_INT_VARIANTS).contains(&variants.len())
        {
            let mut payloads = [None; MAX_TAGGED_INT_VARIANTS];
            let mut eligible = true;
            let mut null_count = 0u8;
            let mut has_payload = false;
            let mut max_depth = 0u32;
            for (vi, v) in variants.iter().enumerate() {
                if v.fields.iter().any(|f| u.is_uninhabited(f.ty)) {
                    eligible = false;
                    break;
                }
                if v.fields.iter().all(|f| u.is_zst(f.ty)) {
                    null_count += 1;
                    payloads[vi] = None;
                } else if let Some((field_idx, payload_ty)) = u.single_non_zst_field(&v.fields) {
                    if field_idx.as_u32() > u32::from(u16::MAX)
                        || u.is_zst(payload_ty)
                        || u.is_uninhabited(payload_ty)
                    {
                        eligible = false;
                        break;
                    }
                    has_payload = true;
                    max_depth = max_depth.max(u.transparent_enum_depth(payload_ty));
                    payloads[vi] = Some((field_idx, payload_ty));
                } else {
                    eligible = false;
                    break;
                }
            }
            if eligible && has_payload {
                if variants.len() <= MAX_TYPEOF_UNION_VARIANTS && null_count <= 1 {
                    let mut tu_payloads = [None; MAX_TYPEOF_UNION_VARIANTS];
                    tu_payloads[..variants.len()].copy_from_slice(&payloads[..variants.len()]);
                    pass_b_candidates.push(PassBCandidate::TypeofUnion {
                        depth: max_depth,
                        key,
                        len: variants.len() as u8,
                        payloads: Box::new(tu_payloads),
                    });
                } else {
                    pass_b_candidates.push(PassBCandidate::TaggedInt {
                        depth: max_depth,
                        key,
                        len: variants.len() as u8,
                        payloads: Box::new(payloads),
                    });
                }
                continue;
            }
        }
        remaining_tag_enums.push((key, fieldless));
    }

    remaining_tag_enums
}

/// Pass B: Resolves `NullNiche`, `SentinelNiche`, and `ErrBox` in ascending nesting depth so inner
/// `Option<T>` / `Result<T, E>` is decided before `Option<Result<T, E>>` /
/// `Result<Option<T>, E>` / `Result<Result<T, E1>, E2>`.
fn resolve_pass_b_candidates<U: TypeUniverse>(
    u: &U,
    mut pass_b_candidates: Vec<PassBCandidate<U::Key>>,
    has_sentinel: bool,
    has_err_box: bool,
    decisions: &mut U::DecisionMap,
    remaining_tag_enums: &mut Vec<(U::Key, bool)>,
) {
    pass_b_candidates.sort_by_key(PassBCandidate::sort_key);

    for cand in pass_b_candidates {
        match cand {
            PassBCandidate::Niche {
                key,
                none_variant,
                some_variant,
                some_field,
                payload_ty,
                single_inhabited_untagged,
                codec_only_option,
                ..
            } => {
                let is_vtable_concrete = u.is_vtable_concrete(key);
                if !single_inhabited_untagged
                    && is_zero_niche_u32_candidate(
                        u,
                        key,
                        none_variant,
                        some_variant,
                        some_field,
                        payload_ty,
                    )
                {
                    U::set_decision(
                        decisions,
                        key,
                        SpecializedEnumRepr::ZeroNicheU32 {
                            none_variant,
                            some_variant,
                            some_field,
                        },
                    );
                } else if some_field == FieldIdx(0)
                    && !may_inhabit_null(u, payload_ty, decisions)
                    && (!is_vtable_concrete
                        || payload_is_non_object_primitive(u, payload_ty, decisions))
                {
                    U::set_decision(
                        decisions,
                        key,
                        SpecializedEnumRepr::NullNiche {
                            none_variant,
                            some_variant,
                        },
                    );
                } else if !is_vtable_concrete
                    && has_sentinel
                    && !may_inhabit_sentinel_none(u, payload_ty, decisions)
                {
                    // Sound even for `codec_only_option` (`#[js(nullable)]` externs, compiler
                    // codecs, marshaled `#[js_export]` / `JsExportOut`): every codec/facade
                    // converts module-private `$sn` <-> `undefined`/`null` at the JS boundary,
                    // `nullable_with_guarantee` uses `value::enum_value` (`$sn`), and chunked
                    // builds fail closed via `has_sentinel == false`.
                    U::set_decision(
                        decisions,
                        key,
                        SpecializedEnumRepr::SentinelNiche {
                            none_variant,
                            some_variant,
                            some_field,
                        },
                    );
                } else if !single_inhabited_untagged && !codec_only_option {
                    remaining_tag_enums.push((key, false));
                }
            }
            PassBCandidate::ErrBox {
                key,
                ok_variant,
                ok_field,
                ok_ty,
                err_variant,
                err_field,
                ..
            } => {
                let is_vtable_concrete = u.is_vtable_concrete(key);
                if !is_vtable_concrete
                    && has_err_box
                    && !may_inhabit_err_box(u, ok_ty, decisions)
                    && ok_payload_is_monomorphic_for_err_box(u, ok_ty, decisions)
                {
                    U::set_decision(
                        decisions,
                        key,
                        SpecializedEnumRepr::ErrBox {
                            ok_variant,
                            ok_field,
                            err_variant,
                            err_field,
                        },
                    );
                } else {
                    remaining_tag_enums.push((key, false));
                }
            }
            PassBCandidate::TypeofUnion {
                key, len, payloads, ..
            } => {
                let mut selected = None;
                if !u.is_vtable_concrete(key) {
                    let count = usize::from(len);
                    let mut entries = [TypeofVariant::null(); MAX_TYPEOF_UNION_VARIANTS];
                    let mut ok = true;
                    for i in 0..count {
                        match payloads[i] {
                            None => entries[i] = TypeofVariant::null(),
                            Some((field_idx, payload_ty)) => {
                                let Some(tag) = classify_typeof_tag(u, payload_ty, decisions)
                                else {
                                    ok = false;
                                    break;
                                };
                                let Some(tv) = TypeofVariant::payload(tag, field_idx) else {
                                    ok = false;
                                    break;
                                };
                                entries[i] = tv;
                            }
                        }
                    }
                    if ok {
                        selected = TypeofUnionRepr::try_new(&entries[..count]);
                    }
                }
                if let Some(repr) = selected {
                    U::set_decision(decisions, key, SpecializedEnumRepr::TypeofUnion(repr));
                } else if let Some(ti) =
                    try_select_tagged_int(u, key, &payloads[..usize::from(len)], decisions)
                {
                    U::set_decision(decisions, key, SpecializedEnumRepr::TaggedInt(ti));
                } else {
                    remaining_tag_enums.push((key, false));
                }
            }
            PassBCandidate::TaggedInt {
                key, len, payloads, ..
            } => {
                if let Some(ti) =
                    try_select_tagged_int(u, key, &payloads[..usize::from(len)], decisions)
                {
                    U::set_decision(decisions, key, SpecializedEnumRepr::TaggedInt(ti));
                } else {
                    remaining_tag_enums.push((key, false));
                }
            }
        }
    }
}

/// Whether a 2-variant 1-ZST + 1-payload enum qualifies for raw-`0`
/// [`SpecializedEnumRepr::ZeroNicheU32`]: rustc's `TagEncoding::Niche` proves `0` is exclusively
/// the `none_variant` niche (`niche_start == 0`, `untagged_variant == some_variant`,
/// `valid_range <= u32::MAX`) and `payload_ty` transparently peels to plain unsigned `u32`
/// (`1..=u32::MAX`, e.g. `Option<NonZeroU32>` or `Option<Newtype(NonZeroU32)>`).
fn is_zero_niche_u32_candidate<U: TypeUniverse>(
    u: &U,
    key: U::Key,
    none_variant: VariantIdx,
    some_variant: VariantIdx,
    some_field: FieldIdx,
    payload_ty: TypeId,
) -> bool {
    let desc = u.desc_by_key(key);
    if desc.layout.size() != Some(4)
        || desc.layout.needs_drop()
        || desc.layout.has_own_drop()
        || desc.js.crosses_transparent_union
        || desc.tag_key().is_some()
        || u.is_unsafe_cell(key)
    {
        return false;
    }
    let TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants,
                tag_layout: EnumTagLayout::Niche(niche),
                ..
            },
        ..
    } = &desc.kind
    else {
        return false;
    };
    if variants.len() != 2
        || none_variant == some_variant
        || niche.untagged_variant != some_variant
        || niche.niche_start != 0
        || niche.valid_range.0 > niche.valid_range.1
        || niche.valid_range.1 > u128::from(u32::MAX)
        || niche.niche_field.first() != Some(&some_field)
    {
        return false;
    }
    is_zero_niche_u32_payload(u, payload_ty)
}

fn is_zero_niche_u32_payload<U: TypeUniverse>(u: &U, mut ty: TypeId) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(key) = u.key_of(ty) else {
            return false;
        };
        let desc = u.desc_by_key(key);
        if desc.boundary() != PinnedBoundary::None
            || desc.boundary_kind() != BoundaryKind::None
            || (desc.js.transparent.is_some() && u.is_host_boundary(key))
            || desc.js.crosses_transparent_union
            || desc.candidate().is_special_repr()
            || desc.layout.needs_drop()
            || desc.layout.has_own_drop()
            || !desc.layout.is_sized()
            || desc.layout.is_zst()
            || u.is_unsafe_cell(key)
        {
            return false;
        }
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        return !desc.js.is_indirect
            && !desc.js.needs_clone
            && matches!(
                desc.kind,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                }
            );
    }
    false
}

/// Attempts to build a [`TaggedIntRepr`] for a closed-world internal `Copy` enum with `2..=16`
/// inhabited variants where every variant is unit or carries one integer/bool/char/C-like-enum
/// (`<= 32`-bit) payload.
fn try_select_tagged_int<U: TypeUniverse>(
    u: &U,
    key: U::Key,
    payloads: &[Option<(FieldIdx, TypeId)>],
    decisions: &U::DecisionMap,
) -> Option<TaggedIntRepr> {
    let desc = u.desc_by_key(key);
    if u.is_vtable_concrete(key)
        || u.is_static_init(key)
        || u.is_unsafe_cell(key)
        || u.is_tagged_int_disqualified(key)
        || desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
        || desc.layout.needs_drop()
        || desc.layout.has_own_drop()
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.js.crosses_transparent_union
        || desc.tag_key().is_some()
        || !(2..=MAX_TAGGED_INT_VARIANTS).contains(&payloads.len())
    {
        return None;
    }
    let mut entries = [TaggedIntVariant::unit(); MAX_TAGGED_INT_VARIANTS];
    for (i, slot) in payloads.iter().enumerate() {
        entries[i] = match *slot {
            None => TaggedIntVariant::unit(),
            Some((field_idx, payload_ty)) => {
                let kind = classify_tagged_int_payload(u, payload_ty, decisions)?;
                TaggedIntVariant::payload(kind, field_idx)?
            }
        };
    }
    TaggedIntRepr::try_new(&entries[..payloads.len()])
}

/// Classifies a single non-ZST payload `ty` into a [`TaggedIntPayloadKind`] (`<= 32`-bit
/// integer, `bool`, `char`, `ZeroNicheU32`, or C-like `<= 32`-bit enum) by peeling transparent
/// newtype/pattern wrappers. Fails closed on `u64`/`i64`/`u128`/`i128`/`f32`/`f64`, references,
/// pointers, `Drop`, `UnsafeCell`, special containers, and host/boundary wrappers.
fn classify_tagged_int_payload<U: TypeUniverse>(
    u: &U,
    mut ty: TypeId,
    decisions: &U::DecisionMap,
) -> Option<TaggedIntPayloadKind> {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let key = u.key_of(ty)?;
        let desc = u.desc_by_key(key);
        if desc.boundary() != PinnedBoundary::None
            || (desc.js.transparent.is_some() && u.is_host_boundary(key))
            || desc.js.crosses_transparent_union
            || desc.candidate().is_special_repr()
            || desc.layout.needs_drop()
            || desc.layout.has_own_drop()
            || !desc.layout.is_sized()
            || desc.layout.is_zst()
            || u.is_unsafe_cell(key)
        {
            return None;
        }
        if let Some(next) = transparent_step(desc) {
            if desc.boundary_kind() != BoundaryKind::None {
                return None;
            }
            ty = next;
            continue;
        }
        match &desc.kind {
            TypeKind::Bool => {
                return (desc.boundary_kind() == BoundaryKind::None
                    && !desc.js.is_indirect
                    && !desc.js.needs_clone)
                    .then_some(TaggedIntPayloadKind::Bool);
            }
            TypeKind::Char => {
                return (desc.boundary_kind() == BoundaryKind::None
                    && !desc.js.is_indirect
                    && !desc.js.needs_clone)
                    .then_some(TaggedIntPayloadKind::Char);
            }
            TypeKind::Integer { signed, width } => {
                if desc.boundary_kind() != BoundaryKind::None
                    || desc.js.is_indirect
                    || desc.js.needs_clone
                {
                    return None;
                }
                return match (signed, width) {
                    (false, IntWidth::W8) => Some(TaggedIntPayloadKind::U8),
                    (true, IntWidth::W8) => Some(TaggedIntPayloadKind::I8),
                    (false, IntWidth::W16) => Some(TaggedIntPayloadKind::U16),
                    (true, IntWidth::W16) => Some(TaggedIntPayloadKind::I16),
                    (false, IntWidth::W32) => Some(TaggedIntPayloadKind::U32),
                    (true, IntWidth::W32) => Some(TaggedIntPayloadKind::I32),
                    (_, IntWidth::W64 | IntWidth::W128) => None,
                };
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                return match u.effective_repr(key, desc, decisions) {
                    Some(EnumRepr::Specialized(SpecializedEnumRepr::ZeroNicheU32 { .. })) => {
                        matches!(
                            desc.boundary_kind(),
                            BoundaryKind::None | BoundaryKind::Option
                        )
                        .then_some(TaggedIntPayloadKind::U32)
                    }
                    Some(EnumRepr::Wire(WireEnumRepr::Number { width, signed })) => {
                        if desc.boundary_kind() != BoundaryKind::None
                            || desc.js.is_indirect
                            || desc.js.needs_clone
                        {
                            return None;
                        }
                        match (signed, width) {
                            (false, IntWidth::W8) => Some(TaggedIntPayloadKind::U8),
                            (true, IntWidth::W8) => Some(TaggedIntPayloadKind::I8),
                            (false, IntWidth::W16) => Some(TaggedIntPayloadKind::U16),
                            (true, IntWidth::W16) => Some(TaggedIntPayloadKind::I16),
                            (false, IntWidth::W32) => Some(TaggedIntPayloadKind::U32),
                            (true, IntWidth::W32) => Some(TaggedIntPayloadKind::I32),
                            (_, IntWidth::W64 | IntWidth::W128) => None,
                        }
                    }
                    Some(EnumRepr::Specialized(SpecializedEnumRepr::IntTag {
                        fieldless: true,
                    })) => {
                        if desc.boundary_kind() != BoundaryKind::None {
                            return None;
                        }
                        if variants.len() <= usize::from(u8::MAX) + 1 {
                            Some(TaggedIntPayloadKind::U8)
                        } else if variants.len() <= usize::from(u16::MAX) + 1 {
                            Some(TaggedIntPayloadKind::U16)
                        } else if variants.len() <= u32::MAX as usize {
                            Some(TaggedIntPayloadKind::U32)
                        } else {
                            None
                        }
                    }
                    Some(
                        EnumRepr::Wire(WireEnumRepr::Tag { .. } | WireEnumRepr::State)
                        | EnumRepr::Specialized(
                            SpecializedEnumRepr::IntTag { fieldless: false }
                            | SpecializedEnumRepr::NullNiche { .. }
                            | SpecializedEnumRepr::SentinelNiche { .. }
                            | SpecializedEnumRepr::ErrBox { .. }
                            | SpecializedEnumRepr::TypeofUnion(_)
                            | SpecializedEnumRepr::TaggedInt(_),
                        ),
                    )
                    | None => None,
                };
            }
            TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt {
                kind: AdtKind::Struct { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => return None,
        }
    }
    None
}

/// Classifies a single non-ZST payload `ty` into its guaranteed JS runtime `typeof` category,
/// failing closed (`None`) whenever the payload could inhabit `null`, `undefined`, `BigInt`, a
/// raw pointer/address, a host value, an unboxed guard, or multiple disjoint JS runtime tags.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive JS runtime typeof domain classifier over all TypeKind and specialized enum variants"
)]
fn classify_typeof_tag<U: TypeUniverse>(
    u: &U,
    mut ty: TypeId,
    decisions: &U::DecisionMap,
) -> Option<TypeofTag> {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let key = u.key_of(ty)?;
        let desc = u.desc_by_key(key);
        if desc.boundary() != PinnedBoundary::None
            || (desc.js.transparent.is_some() && u.is_host_boundary(key))
            || desc.js.crosses_transparent_union
            || !desc.layout.is_sized()
            || desc.layout.is_zst()
        {
            return None;
        }
        // Check `Rc`/`Arc`/`Box` BEFORE peeling their `transparent` newtype-erased pointer field,
        // because raw pointers fail closed while live `Global` smart pointers are never null or
        // dangling (except `Box<ZST>`).
        match desc.candidate() {
            RepresentationCandidate::Rc | RepresentationCandidate::Arc => {
                if desc.abi() != NominalAbi::Rust
                    || desc.allocator() != AllocatorIdentity::Global
                    || desc.boundary_kind() != BoundaryKind::None
                    || desc.js.is_indirect
                    || desc.js.needs_clone
                {
                    return None;
                }
                let TypeKind::Adt { args, .. } = &desc.kind else {
                    return None;
                };
                let &payload_ty = args.first()?;
                let payload_peeled = u.peel(payload_ty);
                let payload_desc = u.get(payload_peeled)?;
                return match &payload_desc.kind {
                    TypeKind::Str => Some(TypeofTag::StringOrObject),
                    TypeKind::Slice(elem) if is_peeled_u16(u, *elem) => {
                        Some(TypeofTag::StringOrObject)
                    }
                    TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never => None,
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Tuple(_)
                    | TypeKind::Array { .. }
                    | TypeKind::Slice(_)
                    | TypeKind::Reference { .. }
                    | TypeKind::RawPointer { .. }
                    | TypeKind::Adt { .. }
                    | TypeKind::Pattern(_)
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Closure { .. }
                    | TypeKind::Coroutine(_)
                    | TypeKind::CoroutineClosure { .. } => Some(TypeofTag::Object),
                };
            }
            RepresentationCandidate::Box => {
                if desc.abi() != NominalAbi::Rust
                    || desc.allocator() != AllocatorIdentity::Global
                    || desc.js.needs_clone
                {
                    return None;
                }
                let TypeKind::Adt { args, .. } = &desc.kind else {
                    return None;
                };
                let &payload_ty = args.first()?;
                if u.is_zst(payload_ty) {
                    // `Box<ZST>` uses a dangling alignment address (JS `number`).
                    return None;
                }
                let payload_peeled = u.peel(payload_ty);
                let payload_desc = u.get(payload_peeled)?;
                return match &payload_desc.kind {
                    TypeKind::Str => Some(TypeofTag::StringOrObject),
                    TypeKind::Slice(elem) if is_peeled_u16(u, *elem) => {
                        Some(TypeofTag::StringOrObject)
                    }
                    TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never => None,
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Tuple(_)
                    | TypeKind::Array { .. }
                    | TypeKind::Slice(_)
                    | TypeKind::Reference { .. }
                    | TypeKind::RawPointer { .. }
                    | TypeKind::Adt { .. }
                    | TypeKind::Pattern(_)
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Closure { .. }
                    | TypeKind::Coroutine(_)
                    | TypeKind::CoroutineClosure { .. } => Some(TypeofTag::Object),
                };
            }
            RepresentationCandidate::RefCellRef
            | RepresentationCandidate::RefCellRefMut
            | RepresentationCandidate::MutexGuard
            | RepresentationCandidate::RwLockReadGuard
            | RepresentationCandidate::RwLockWriteGuard => {
                // `plan::rc_cell` (`cell_form`) can unbox guards directly to their inner carrier.
                return None;
            }
            RepresentationCandidate::None
            | RepresentationCandidate::Vec
            | RepresentationCandidate::String
            | RepresentationCandidate::BTreeMap
            | RepresentationCandidate::StructuralEqEnum
            | RepresentationCandidate::RefCell
            | RepresentationCandidate::Mutex
            | RepresentationCandidate::RwLock => {}
        }
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        match &desc.kind {
            TypeKind::Pattern(base) => {
                ty = *base;
                continue;
            }
            TypeKind::Bool => {
                return (!desc.js.is_indirect && !desc.js.needs_clone)
                    .then_some(TypeofTag::Boolean);
            }
            TypeKind::Char | TypeKind::Float(_) => {
                return (!desc.js.is_indirect && !desc.js.needs_clone).then_some(TypeofTag::Number);
            }
            TypeKind::Integer { width, .. } => {
                return (width.int_repr() == IntRepr::Number
                    && !desc.js.is_indirect
                    && !desc.js.needs_clone)
                    .then_some(TypeofTag::Number);
            }
            TypeKind::Reference { pointee, mutable } => {
                if desc.js.is_indirect || desc.js.needs_clone {
                    return None;
                }
                let pointee_peeled = u.peel(*pointee);
                let pointee_desc = u.get(pointee_peeled)?;
                return match &pointee_desc.kind {
                    TypeKind::Str => Some(if *mutable {
                        TypeofTag::Object
                    } else {
                        TypeofTag::StringOrObject
                    }),
                    TypeKind::Slice(elem) if !*mutable && is_peeled_u16(u, *elem) => {
                        Some(TypeofTag::StringOrObject)
                    }
                    TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never => None,
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Tuple(_)
                    | TypeKind::Array { .. }
                    | TypeKind::Slice(_)
                    | TypeKind::Reference { .. }
                    | TypeKind::RawPointer { .. }
                    | TypeKind::Adt { .. }
                    | TypeKind::Pattern(_)
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Closure { .. }
                    | TypeKind::Coroutine(_)
                    | TypeKind::CoroutineClosure { .. } => {
                        (!u.is_zst(*pointee)).then_some(TypeofTag::Object)
                    }
                };
            }
            TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. } => {
                return desc.js.is_indirect.then_some(TypeofTag::Object);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            } => {
                let boundary_ok = matches!(
                    desc.boundary_kind(),
                    BoundaryKind::None
                        | BoundaryKind::String
                        | BoundaryKind::Vec
                        | BoundaryKind::StdHashMap
                        | BoundaryKind::BTreeMap
                        | BoundaryKind::StdHashSet
                        | BoundaryKind::BTreeSet
                );
                let cand_ok = matches!(
                    desc.candidate(),
                    RepresentationCandidate::None
                        | RepresentationCandidate::String
                        | RepresentationCandidate::Vec
                        | RepresentationCandidate::BTreeMap
                        | RepresentationCandidate::RefCell
                        | RepresentationCandidate::Mutex
                        | RepresentationCandidate::RwLock
                );
                return (desc.js.is_indirect && boundary_ok && cand_ok)
                    .then_some(TypeofTag::Object);
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            } => {
                return match u.effective_repr(key, desc, decisions) {
                    Some(EnumRepr::Wire(WireEnumRepr::Number { width, .. })) => (width.int_repr()
                        == IntRepr::Number
                        && !desc.js.is_indirect
                        && !desc.js.needs_clone)
                        .then_some(TypeofTag::Number),
                    Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: true })) => {
                        (!desc.js.is_indirect && !desc.js.needs_clone).then_some(TypeofTag::String)
                    }
                    Some(EnumRepr::Specialized(
                        SpecializedEnumRepr::IntTag { fieldless: true }
                        | SpecializedEnumRepr::ZeroNicheU32 { .. }
                        | SpecializedEnumRepr::TaggedInt(_),
                    )) => Some(TypeofTag::Number),
                    Some(
                        EnumRepr::Wire(
                            WireEnumRepr::Tag { fieldless: false } | WireEnumRepr::State,
                        )
                        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }),
                    ) => desc.js.is_indirect.then_some(TypeofTag::Object),
                    Some(EnumRepr::Specialized(
                        SpecializedEnumRepr::NullNiche { .. }
                        | SpecializedEnumRepr::SentinelNiche { .. }
                        | SpecializedEnumRepr::ErrBox { .. }
                        | SpecializedEnumRepr::TypeofUnion(_),
                    ))
                    | None => None,
                };
            }
            TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::RawPointer { .. }
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Slice(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Foreign(_) => return None,
        }
    }
    None
}

fn is_peeled_u16<U: TypeUniverse>(u: &U, ty: TypeId) -> bool {
    let peeled = u.peel(ty);
    matches!(
        u.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        })
    )
}

/// Coinductive kind for deep-immutability analysis (`needs_clone = false`).
#[derive(Clone, Copy, Eq, PartialEq)]
enum DeepImmutableKind {
    Enum,
    StructOrTuple,
}

/// Populates `plan.decisions` and coinductively identifies deeply immutable:
/// - `>=2`-variant `IntTag { fieldless: false }` / `ErrBox` enums (`plan.immutable_int_tag_enums`),
/// - internal non-boundary, non-ZST, non-`Drop` structs and tuples (`plan.immutable_structs`),
///
/// so lowering can set `needs_clone = false`, share references instead of shallow-copying, and
/// hoist fieldless enum variants to shared singletons.
fn materialize_plan_and_immutability<U: TypeUniverse>(
    u: &U,
    decisions: &U::DecisionMap,
    plan: &mut EnumReprPlan,
) {
    let mut cands: BTreeMap<TypeId, (U::Key, DeepImmutableKind)> = BTreeMap::new();

    u.for_each_decision(decisions, |key, id, repr| {
        plan.decisions.insert(id, repr);
        if !matches!(
            repr,
            SpecializedEnumRepr::IntTag { fieldless: false } | SpecializedEnumRepr::ErrBox { .. }
        ) || u.is_mutated(key)
            || u.is_unsafe_cell(key)
        {
            return;
        }
        let desc = u.desc_by_key(key);
        if desc.layout.needs_drop() || desc.layout.has_own_drop() || desc.tag_key().is_some() {
            return;
        }
        let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        else {
            return;
        };
        if variants.len() < 2 {
            return;
        }
        cands.insert(id, (key, DeepImmutableKind::Enum));
    });

    u.for_each_key(|key| {
        let id = u.type_id(key);
        let desc = u.desc_by_key(key);
        if !desc.js.needs_clone
            || desc.js.transparent.is_some()
            || desc.js.peeled != id
            || desc.js.crosses_transparent_union
            || desc.js.unsized_tail().is_some()
            || !desc.layout.is_sized()
            || desc.layout.is_zst()
            || desc.layout.needs_drop()
            || desc.layout.has_own_drop()
            || u.is_enum_pinned(key)
            || u.is_mutated(key)
            || u.is_unsafe_cell(key)
            || desc.abi() != NominalAbi::Rust
            || desc.boundary() != PinnedBoundary::None
            || desc.boundary_kind() != BoundaryKind::None
            || desc.candidate().is_special_repr()
            || desc.iterator() != IteratorIdentity::None
            || desc.tag_key().is_some()
            || u.is_uninhabited(id)
        {
            return;
        }
        let is_non_empty_struct_or_tuple = match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => !fields.is_empty(),
            TypeKind::Tuple(elems) => !elems.is_empty(),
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
            | TypeKind::Foreign(_) => false,
        };
        if is_non_empty_struct_or_tuple {
            cands.insert(id, (key, DeepImmutableKind::StructOrTuple));
        }
    });

    // Coinductive greatest-fixed-point pruning: keep only candidates whose every non-ZST field is
    // deeply immutable (either a direct immutable primitive/ref, a niche over one, or another
    // surviving candidate in `cands`).
    let mut changed = true;
    while changed {
        changed = false;
        let to_remove: Vec<TypeId> = cands
            .iter()
            .filter_map(|(&id, &(key, kind))| {
                let desc = u.desc_by_key(key);
                let ok = match kind {
                    DeepImmutableKind::Enum => match &desc.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        } => variants.iter().all(|v| {
                            v.fields.iter().all(|f| {
                                u.is_zst(f.ty)
                                    || effective_deeply_immutable(u, f.ty, decisions, &cands)
                            })
                        }),
                        TypeKind::Adt {
                            kind: AdtKind::Struct { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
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
                        | TypeKind::Foreign(_) => false,
                    },
                    DeepImmutableKind::StructOrTuple => match &desc.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Struct { fields, .. },
                            ..
                        } => fields.iter().all(|f| {
                            u.is_zst(f.ty) || effective_deeply_immutable(u, f.ty, decisions, &cands)
                        }),
                        TypeKind::Tuple(elems) => elems.iter().all(|&et| {
                            u.is_zst(et) || effective_deeply_immutable(u, et, decisions, &cands)
                        }),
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
                        | TypeKind::Foreign(_) => false,
                    },
                };
                (!ok).then_some(id)
            })
            .collect();
        if !to_remove.is_empty() {
            changed = true;
            for id in to_remove {
                cands.remove(&id);
            }
        }
    }

    for (id, (_, kind)) in cands {
        match kind {
            DeepImmutableKind::Enum => {
                plan.immutable_int_tag_enums.insert(id);
            }
            DeepImmutableKind::StructOrTuple => {
                plan.immutable_structs.insert(id);
            }
        }
    }
}

/// Whether `cur` is deeply immutable given the current coinductive candidate set `cands`.
///
/// JS primitive values (`u32`, `f64`, `bool`, `char`, fieldless enums, `NullNiche`/`SentinelNiche`
/// over deeply immutable payloads, non-fat `&T`) are immutable by value even if the same primitive
/// type appears as a field of some other `&mut`-borrowed aggregate, whereas `UnsafeCell` wrappers
/// and `crosses_transparent_union` along any transparent chain are always rejected.
fn effective_deeply_immutable<U: TypeUniverse>(
    u: &U,
    mut cur: TypeId,
    decisions: &U::DecisionMap,
    cands: &BTreeMap<TypeId, (U::Key, DeepImmutableKind)>,
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(cur) {
        let Some(key) = u.key_of(cur) else {
            return false;
        };
        if u.is_unsafe_cell(key) {
            return false;
        }
        let d = u.desc_by_key(key);
        if d.layout.is_zst() {
            return true;
        }
        if d.js.crosses_transparent_union {
            return false;
        }
        if let Some(next) = transparent_step(d) {
            cur = next;
            continue;
        }
        if cands.contains_key(&cur) {
            return true;
        }
        match u.effective_repr(key, d, decisions) {
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::IntTag { fieldless: true }
                | SpecializedEnumRepr::ZeroNicheU32 { .. }
                | SpecializedEnumRepr::TaggedInt(_),
            )) => {
                return true;
            }
            Some(EnumRepr::Wire(
                WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true },
            )) => return !d.js.is_indirect && !d.js.needs_clone,
            Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
                some_variant, ..
            })) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &d.kind
                else {
                    return false;
                };
                let Some(f) = variants.get(some_variant).and_then(|v| v.fields.first()) else {
                    return false;
                };
                cur = f.ty;
                continue;
            }
            Some(EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche {
                some_variant,
                some_field,
                ..
            })) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &d.kind
                else {
                    return false;
                };
                let Some(f) = variants
                    .get(some_variant)
                    .and_then(|v| v.fields.get(some_field))
                else {
                    return false;
                };
                cur = f.ty;
                continue;
            }
            Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu))) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &d.kind
                else {
                    return false;
                };
                return tu.variants().iter().enumerate().all(|(vi, tv)| {
                    let Some(fi) = tv.field_idx() else {
                        return true;
                    };
                    let Some(f) = variants
                        .get(VariantIdx(vi as u32))
                        .and_then(|v| v.fields.get(fi))
                    else {
                        return false;
                    };
                    effective_deeply_immutable(u, f.ty, decisions, cands)
                });
            }
            Some(
                EnumRepr::Specialized(
                    SpecializedEnumRepr::IntTag { fieldless: false }
                    | SpecializedEnumRepr::ErrBox { .. },
                )
                | EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false } | WireEnumRepr::State),
            ) => return false,
            None => {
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

pub(super) fn is_zst_global(ty: TypeId, global: &BTreeMap<TypeId, TypeDescriptor>) -> bool {
    global.is_zst(ty)
}

pub(super) fn single_non_zst_field(
    fields: &IndexVec<FieldIdx, FieldDescriptor>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> Option<(FieldIdx, TypeId)> {
    global.single_non_zst_field(fields)
}

/// Local-table counterpart of [`single_non_zst_field`]: returns `None` if any field descriptor is
/// absent from `local`, or `Some(result)` when all field descriptors were resolved locally.
pub(super) fn single_non_zst_field_local(
    fields: &IndexVec<FieldIdx, FieldDescriptor>,
    local: &mires_object::jir::types::TypeTable,
) -> Option<Option<(FieldIdx, TypeId)>> {
    let mut found = None;
    for (idx, field) in fields.iter_enumerated() {
        let desc = local.get(field.ty)?;
        if desc.layout.is_zst() {
            continue;
        }
        if found.is_some() {
            return Some(None);
        }
        found = Some((idx, field.ty));
    }
    Some(found)
}

/// Whether JS `null` could ever be a valid runtime value of `ty`.
fn may_inhabit_null<U: TypeUniverse>(u: &U, mut ty: TypeId, decisions: &U::DecisionMap) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(key) = u.key_of(ty) else {
            return true;
        };
        let desc = u.desc_by_key(key);
        if desc.boundary() != PinnedBoundary::None {
            return true;
        }
        if desc.js.transparent.is_some() && u.is_host_boundary(key) {
            return true;
        }
        if matches!(
            desc.kind,
            TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never
        ) {
            return true;
        }
        match U::decision_by_key(decisions, key) {
            Some(
                SpecializedEnumRepr::NullNiche { .. } | SpecializedEnumRepr::SentinelNiche { .. },
            ) => {
                return true;
            }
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
                    .get(ok_variant)
                    .and_then(|v| v.fields.get(ok_field))
                    .map(|f| f.ty)
                else {
                    return true;
                };
                ty = ok_ty;
                continue;
            }
            Some(SpecializedEnumRepr::TypeofUnion(tu)) => {
                return tu.has_null();
            }
            Some(
                SpecializedEnumRepr::IntTag { .. }
                | SpecializedEnumRepr::ZeroNicheU32 { .. }
                | SpecializedEnumRepr::TaggedInt(_),
            )
            | None => {}
        }
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        return false;
    }
    true
}

/// Whether every runtime value of `ty` is a JS non-object primitive (`typeof v !== "object"`),
/// so `place.rs::tail_place_dynamic` always classifies a `NullNiche` enum over `ty` as direct
/// (`v === null || typeof v !== "object"`).
fn payload_is_non_object_primitive<U: TypeUniverse>(
    u: &U,
    mut ty: TypeId,
    decisions: &U::DecisionMap,
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(key) = u.key_of(ty) else {
            return false;
        };
        let desc = u.desc_by_key(key);
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        if matches!(
            u.effective_repr(key, desc, decisions),
            Some(
                EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
                    | EnumRepr::Specialized(
                        SpecializedEnumRepr::IntTag { fieldless: true }
                            | SpecializedEnumRepr::ZeroNicheU32 { .. }
                            | SpecializedEnumRepr::TaggedInt(_)
                    )
            )
        ) {
            return true;
        }
        if let Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu))) =
            u.effective_repr(key, desc, decisions)
        {
            return tu.variants().iter().all(|tv| {
                matches!(
                    tv.tag,
                    TypeofTag::Boolean | TypeofTag::Number | TypeofTag::String
                )
            });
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

/// Whether our private module-scope sentinel (`const $sn = {};`) could ever be a valid runtime
/// value of `ty`.
fn may_inhabit_sentinel_none<U: TypeUniverse>(
    u: &U,
    mut ty: TypeId,
    decisions: &U::DecisionMap,
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(key) = u.key_of(ty) else {
            return true;
        };
        let desc = u.desc_by_key(key);
        if matches!(
            desc.kind,
            TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never
        ) {
            return true;
        }
        match u.effective_repr(key, desc, decisions) {
            Some(EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche { .. })) => return true,
            Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
                some_variant, ..
            })) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                else {
                    return true;
                };
                let Some(payload_ty) = variants
                    .get(some_variant)
                    .and_then(|v| v.fields.first())
                    .map(|f| f.ty)
                else {
                    return true;
                };
                ty = payload_ty;
                continue;
            }
            Some(EnumRepr::Specialized(SpecializedEnumRepr::ErrBox {
                ok_variant,
                ok_field,
                ..
            })) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                else {
                    return true;
                };
                let Some(ok_ty) = variants
                    .get(ok_variant)
                    .and_then(|v| v.fields.get(ok_field))
                    .map(|f| f.ty)
                else {
                    return true;
                };
                ty = ok_ty;
                continue;
            }
            Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu))) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                else {
                    return true;
                };
                return tu.variants().iter().enumerate().any(|(vi, tv)| {
                    let Some(fi) = tv.field_idx() else {
                        return false;
                    };
                    let Some(f) = variants
                        .get(VariantIdx(vi as u32))
                        .and_then(|v| v.fields.get(fi))
                    else {
                        return true;
                    };
                    may_inhabit_sentinel_none(u, f.ty, decisions)
                });
            }
            Some(
                EnumRepr::Wire(_)
                | EnumRepr::Specialized(
                    SpecializedEnumRepr::IntTag { .. }
                    | SpecializedEnumRepr::ZeroNicheU32 { .. }
                    | SpecializedEnumRepr::TaggedInt(_),
                ),
            )
            | None => {}
        }
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        return false;
    }
    true
}

/// Whether our private module-scope `ErrBox` constructor (`new $er(...)`) could ever be a valid
/// runtime value of `ty`.
fn may_inhabit_err_box<U: TypeUniverse>(u: &U, mut ty: TypeId, decisions: &U::DecisionMap) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(key) = u.key_of(ty) else {
            return true;
        };
        let desc = u.desc_by_key(key);
        if desc.boundary() != PinnedBoundary::None {
            return true;
        }
        if desc.js.transparent.is_some() && u.is_host_boundary(key) {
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
        match u.effective_repr(key, desc, decisions) {
            Some(EnumRepr::Specialized(SpecializedEnumRepr::ErrBox { .. })) => return true,
            Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
                some_variant, ..
            })) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                else {
                    return true;
                };
                let Some(payload_ty) = variants
                    .get(some_variant)
                    .and_then(|v| v.fields.first())
                    .map(|f| f.ty)
                else {
                    return true;
                };
                ty = payload_ty;
                continue;
            }
            Some(EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche {
                some_variant,
                some_field,
                ..
            })) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                else {
                    return true;
                };
                let Some(payload_ty) = variants
                    .get(some_variant)
                    .and_then(|v| v.fields.get(some_field))
                    .map(|f| f.ty)
                else {
                    return true;
                };
                ty = payload_ty;
                continue;
            }
            Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu))) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                else {
                    return true;
                };
                return tu.variants().iter().enumerate().any(|(vi, tv)| {
                    let Some(fi) = tv.field_idx() else {
                        return false;
                    };
                    let Some(f) = variants
                        .get(VariantIdx(vi as u32))
                        .and_then(|v| v.fields.get(fi))
                    else {
                        return true;
                    };
                    may_inhabit_err_box(u, f.ty, decisions)
                });
            }
            Some(
                EnumRepr::Wire(_)
                | EnumRepr::Specialized(
                    SpecializedEnumRepr::IntTag { .. }
                    | SpecializedEnumRepr::ZeroNicheU32 { .. }
                    | SpecializedEnumRepr::TaggedInt(_),
                ),
            )
            | None => {}
        }
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        return false;
    }
    true
}

/// Whether `ty` lowers to a monomorphic or primitive JS representation so `r instanceof $er` stays
/// monomorphic/bimorphic rather than going megamorphic across many distinct enum variant shapes.
fn ok_payload_is_monomorphic_for_err_box<U: TypeUniverse>(
    u: &U,
    mut ty: TypeId,
    decisions: &U::DecisionMap,
) -> bool {
    const MAX_DEPTH: usize = 32;
    let mut seen = TypeCycleGuard::default();
    let mut depth = 0usize;
    while depth < MAX_DEPTH && seen.insert(ty) {
        depth += 1;
        let Some(key) = u.key_of(ty) else {
            return false;
        };
        let desc = u.desc_by_key(key);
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
                match u.effective_repr(key, desc, decisions) {
                    Some(
                        EnumRepr::Wire(
                            WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true },
                        )
                        | EnumRepr::Specialized(
                            SpecializedEnumRepr::IntTag { fieldless: true }
                            | SpecializedEnumRepr::ZeroNicheU32 { .. }
                            | SpecializedEnumRepr::TaggedInt(_),
                        ),
                    ) => return true,
                    Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
                        some_variant,
                        ..
                    })) => {
                        let Some(payload_ty) = variants
                            .get(some_variant)
                            .and_then(|v| v.fields.first())
                            .map(|f| f.ty)
                        else {
                            return false;
                        };
                        ty = payload_ty;
                        continue;
                    }
                    Some(EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche {
                        some_variant,
                        some_field,
                        ..
                    })) => {
                        let Some(payload_ty) = variants
                            .get(some_variant)
                            .and_then(|v| v.fields.get(some_field))
                            .map(|f| f.ty)
                        else {
                            return false;
                        };
                        ty = payload_ty;
                        continue;
                    }
                    Some(EnumRepr::Specialized(SpecializedEnumRepr::ErrBox {
                        ok_variant,
                        ok_field,
                        ..
                    })) => {
                        let Some(ok_ty) = variants
                            .get(ok_variant)
                            .and_then(|v| v.fields.get(ok_field))
                            .map(|f| f.ty)
                        else {
                            return false;
                        };
                        ty = ok_ty;
                        continue;
                    }
                    Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu))) => {
                        if let Some((obj_v, obj_f)) = tu.object_variant() {
                            let Some(obj_ty) = variants
                                .get(obj_v)
                                .and_then(|v| v.fields.get(obj_f))
                                .map(|f| f.ty)
                            else {
                                return false;
                            };
                            ty = obj_ty;
                            continue;
                        }
                        return true;
                    }
                    Some(EnumRepr::Wire(WireEnumRepr::State)) => return false,
                    Some(
                        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }),
                    )
                    | None => {
                        let inhabited_count = variants
                            .iter()
                            .filter(|v| !v.fields.iter().any(|f| u.is_uninhabited(f.ty)))
                            .count();
                        return inhabited_count <= 1;
                    }
                }
            }
        }
    }
    false
}
