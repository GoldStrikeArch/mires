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
    AdtKind, BoundaryKind, EnumRepr, FieldDescriptor, FieldIdx, IteratorIdentity, NominalAbi,
    PinnedBoundary, SpecializedEnumRepr, TransparentField, TypeDescriptor, TypeKind, VariantIdx,
    WireEnumRepr,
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

/// Candidate 2-variant enum eligible for bottom-up `NullNiche`, `SentinelNiche`, or `ErrBox`
/// selection.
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
}

impl<K: Copy> PassBCandidate<K> {
    fn sort_key(&self) -> (u32, K) {
        match *self {
            Self::Niche { depth, key, .. } | Self::ErrBox { depth, key, .. } => (depth, key),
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
        if u.is_enum_pinned(key)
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
        if !fieldless
            && variants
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
                ..
            } => {
                let is_vtable_concrete = u.is_vtable_concrete(key);
                if some_field == FieldIdx(0)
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
                    U::set_decision(
                        decisions,
                        key,
                        SpecializedEnumRepr::SentinelNiche {
                            none_variant,
                            some_variant,
                            some_field,
                        },
                    );
                } else if !single_inhabited_untagged {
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
        }
    }
}

/// Populates `plan.decisions` and identifies deeply immutable `>=2`-variant
/// `IntTag { fieldless: false }` / `ErrBox` enums so lowering can set `needs_clone = false`
/// and hoist fieldless variants to shared singletons.
fn materialize_plan_and_immutability<U: TypeUniverse>(
    u: &U,
    decisions: &U::DecisionMap,
    plan: &mut EnumReprPlan,
) {
    u.for_each_decision(decisions, |key, id, repr| {
        plan.decisions.insert(id, repr);
        if !matches!(
            repr,
            SpecializedEnumRepr::IntTag { fieldless: false } | SpecializedEnumRepr::ErrBox { .. }
        ) || u.is_mutated(key)
        {
            return;
        }
        let desc = u.desc_by_key(key);
        if desc.layout.needs_drop() || desc.tag_key().is_some() {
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
        let all_payloads_immutable = variants.iter().all(|v| {
            v.fields
                .iter()
                .all(|f| u.is_zst(f.ty) || effective_direct_immutable(u, f.ty, decisions))
        });
        if all_payloads_immutable {
            plan.immutable_int_tag_enums.insert(id);
        }
    });
}

/// JS primitive values (`u32`, `f64`, `bool`, `char`, `IntTag { fieldless: true }`,
/// `NullNiche`/`SentinelNiche` over those, non-fat `&T`) are immutable by value even if the
/// same primitive type appears as a field of some other `&mut`-borrowed struct/enum, whereas
/// `UnsafeCell` wrappers along any transparent chain are always rejected.
fn effective_direct_immutable<U: TypeUniverse>(
    u: &U,
    mut cur: TypeId,
    decisions: &U::DecisionMap,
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
        if let Some(next) = transparent_step(d) {
            cur = next;
            continue;
        }
        match u.effective_repr(key, d, decisions) {
            Some(EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true })) => {
                return true
            }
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
                    | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true })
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
                        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }),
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
