//! Enum layout classification, newtype erasure selection, niche/discriminant/flat-tag/null-niche
//! eligibility solvers, and deep-immutability analysis.

use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::jir::semantic::TypeId;
use rcgjs_object::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldDescriptor, IteratorIdentity, NominalAbi, PinnedBoundary,
    SpecializedEnumRepr, TransparentField, TypeDescriptor, TypeKind, WireEnumRepr,
};

use crate::analysis::type_escape::{
    peel_global, transparent_step, TypeCycleGuard, TypeEscapeAudit, TypeEscapeFlags,
};
use crate::item::{JsName, LinkItem};
use crate::opts::Opts;
use crate::plan::names::NamePool;

use super::EnumReprPlan;

/// Selects eligible internal single-non-ZST-field newtype structs (such as `Rc<T>`, `Arc<T>`,
/// and user wrapper structs) whose layout matches their offset-0 sole non-ZST field and that
/// never cross a boundary or `ConstTree::Aggregate`.
pub(super) fn select_newtype_erasures(
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
    cast_pairs: &[(TypeId, TypeId)],
) -> BTreeMap<TypeId, TransparentField> {
    let mut cands: BTreeMap<TypeId, TransparentField> = BTreeMap::new();
    for (&id, desc) in global_types {
        if audit.intersects(
            id,
            TypeEscapeFlags::ENUM_PINNED | TypeEscapeFlags::NEWTYPE_PINNED,
        ) || desc.abi() != NominalAbi::Rust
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
        let Some((field_idx, inner_ty)) = single_non_zst_field(fields, global_types) else {
            continue;
        };
        let Some(field_desc) = fields.get(field_idx as usize) else {
            continue;
        };
        if field_desc.offset != 0 {
            continue;
        }
        let Some(inner_desc) = global_types.get(&inner_ty) else {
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
            || is_uninhabited_global(inner_ty, global_types)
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

    // Drop any wrapper cycle so topological erasure order is guaranteed acyclic.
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
                    global_types.get(&cur).and_then(transparent_step)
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

    // Enforce lockstep erasure across `PointerCoercion` / `DynUpcast` / `Transmute` pairs
    // between two non-transparent structs (e.g. `CoerceUnsized` `Rc<T> -> Rc<dyn Trait>`),
    // transitively walking pointer pointees, single-non-ZST-field smart-pointer wrappers
    // (`Box`/`Rc`/`Unique`/`NonNull`), and unsized-tail struct fields (e.g.
    // `&HasDrop<Baz<[i32; 4]>> -> &HasDrop<Baz<[i32]>>`, where `Baz<[i32; 4]>` must not be erased
    // when `Baz<[i32]>` stays a non-transparent record).
    let mut expanded_pairs: BTreeSet<(TypeId, TypeId)> = BTreeSet::new();
    let mut pair_worklist: Vec<(TypeId, TypeId)> = Vec::with_capacity(cast_pairs.len());
    for &(a, b) in cast_pairs {
        if expanded_pairs.insert((a, b)) {
            pair_worklist.push((a, b));
        }
    }
    let single_non_zst_field_ty = |ty: TypeId| -> Option<TypeId> {
        let desc = global_types.get(&ty)?;
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        let mut found = None;
        for field in fields {
            if global_types
                .get(&field.ty)
                .is_some_and(|d| d.layout.is_zst())
            {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(field.ty);
        }
        found
    };
    while let Some((a, b)) = pair_worklist.pop() {
        let a_p = peel_global(a, global_types);
        let b_p = peel_global(b, global_types);
        if (a_p, b_p) != (a, b) && expanded_pairs.insert((a_p, b_p)) {
            pair_worklist.push((a_p, b_p));
        }
        let (Some(da), Some(db)) = (global_types.get(&a_p), global_types.get(&b_p)) else {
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
        global_types.get(&ty).is_some_and(|d| {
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
    let mut changed = true;
    while changed {
        changed = false;
        for &(a, b) in &expanded_pairs {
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

    cands
}

/// Candidate 2-variant enum eligible for bottom-up `NullNiche` / `SentinelNiche` selection.
struct NicheCandidate {
    depth: u32,
    id: TypeId,
    none_variant: u32,
    some_variant: u32,
    some_field: u32,
    payload_ty: TypeId,
    /// True when the `none_variant` is uninhabited (e.g. `ControlFlow<Ordering, Infallible>`,
    /// `Result<T, Infallible>`). If niche selection fails (e.g. chunked build with null-inhabiting
    /// payload), such untagged `Variants::Single` enums must stay `EnumRepr::Tag` rather than
    /// falling back to `IntTag`.
    single_inhabited_untagged: bool,
}

/// Computes canonical bottom-up enum representation decisions over `global_types`.
pub(super) fn select_enum_reprs(
    table: &BTreeMap<JsName, LinkItem>,
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
    opts: &Opts,
) -> EnumReprPlan {
    let sentinel_candidate = (!crate::link::is_chunked(opts, table))
        .then(|| NamePool::from_table(table).alloc_suffixed("$sn"))
        .flatten();
    select_enum_reprs_with_sentinel(sentinel_candidate, global_types, audit)
}

/// Computes canonical bottom-up enum representation decisions over `global_types` using a
/// caller-supplied `sentinel_candidate` (`None` when chunk splitting is active or no name is free).
pub(super) fn select_enum_reprs_with_sentinel(
    sentinel_candidate: Option<JsName>,
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
) -> EnumReprPlan {
    let mut plan = EnumReprPlan::default();

    // Collect eligible internal `EnumRepr::Tag` enums.
    let mut candidates: Vec<TypeId> = Vec::new();
    let mut niche_candidates: Vec<NicheCandidate> = Vec::new();
    for (&id, desc) in global_types {
        if audit.is_enum_pinned(id)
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
        let inhabited_indices: Vec<usize> = variants
            .iter()
            .enumerate()
            .filter_map(|(idx, v)| {
                (!v.fields
                    .iter()
                    .any(|f| is_uninhabited_global(f.ty, global_types)))
                .then_some(idx)
            })
            .collect();
        if inhabited_indices.len() == 1 {
            // Single-inhabited-variant 2-variant enum (e.g. `ControlFlow<Ordering, Infallible>`,
            // `Result<T, Infallible>`): unbox the sole inhabited single-non-ZST payload via
            // `NullNiche` / `SentinelNiche` so values never allocate `{ TAG, _0 }` wrappers.
            if !fieldless && variants.len() == 2 {
                let some_idx = inhabited_indices[0];
                let none_idx = 1 - some_idx;
                if let Some((some_field, payload_ty)) =
                    single_non_zst_field(&variants[some_idx].fields, global_types)
                {
                    if !is_zst_global(payload_ty, global_types)
                        && !is_uninhabited_global(payload_ty, global_types)
                    {
                        niche_candidates.push(NicheCandidate {
                            depth: transparent_enum_depth(payload_ty, global_types),
                            id,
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
        if untagged || inhabited_indices.len() < 2 {
            continue;
        }
        candidates.push(id);
    }

    // Pass A: All-ZST-field enums -> `IntTag { fieldless: true }`; 2-variant option-like enums ->
    // Pass B; everything else -> Pass C.
    let mut remaining_tag_enums: Vec<(TypeId, bool)> = Vec::new();
    for id in candidates {
        let desc = &global_types[&id];
        let Some(WireEnumRepr::Tag { fieldless }) = desc.js.enum_repr else {
            continue;
        };
        let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        if !fieldless
            && variants
                .iter()
                .all(|v| v.fields.iter().all(|f| is_zst_global(f.ty, global_types)))
        {
            plan.decisions
                .insert(id, SpecializedEnumRepr::IntTag { fieldless: true });
            continue;
        }
        if !fieldless && variants.len() == 2 {
            let v0_zst = variants[0]
                .fields
                .iter()
                .all(|f| is_zst_global(f.ty, global_types));
            let v1_zst = variants[1]
                .fields
                .iter()
                .all(|f| is_zst_global(f.ty, global_types));
            let niche = if v0_zst {
                single_non_zst_field(&variants[1].fields, global_types).map(
                    |(some_field, payload_ty)| NicheCandidate {
                        depth: transparent_enum_depth(payload_ty, global_types),
                        id,
                        none_variant: 0,
                        some_variant: 1,
                        some_field,
                        payload_ty,
                        single_inhabited_untagged: false,
                    },
                )
            } else if v1_zst {
                single_non_zst_field(&variants[0].fields, global_types).map(
                    |(some_field, payload_ty)| NicheCandidate {
                        depth: transparent_enum_depth(payload_ty, global_types),
                        id,
                        none_variant: 1,
                        some_variant: 0,
                        some_field,
                        payload_ty,
                        single_inhabited_untagged: false,
                    },
                )
            } else {
                None
            };
            if let Some(cand) = niche {
                if !is_zst_global(cand.payload_ty, global_types)
                    && !is_uninhabited_global(cand.payload_ty, global_types)
                {
                    niche_candidates.push(cand);
                    continue;
                }
            }
        }
        remaining_tag_enums.push((id, fieldless));
    }

    // Pass B: NullNiche / SentinelNiche in ascending nesting depth so inner `Option<T>` is decided
    // before `Option<Option<T>>` / `Option<ManuallyDrop<Option<T>>>`.
    niche_candidates.sort_by_key(|c| (c.depth, c.id));
    for cand in niche_candidates {
        let is_vtable_concrete = audit.has(cand.id, TypeEscapeFlags::VTABLE_CONCRETE);
        if cand.some_field == 0
            && !may_inhabit_null(cand.payload_ty, global_types, audit, &plan.decisions)
            && (!is_vtable_concrete
                || payload_is_non_object_primitive(cand.payload_ty, global_types, &plan.decisions))
        {
            plan.decisions.insert(
                cand.id,
                SpecializedEnumRepr::NullNiche {
                    none_variant: cand.none_variant,
                    some_variant: cand.some_variant,
                },
            );
        } else if !is_vtable_concrete
            && sentinel_candidate.is_some()
            && !may_inhabit_sentinel_none(cand.payload_ty, global_types, &plan.decisions)
        {
            plan.decisions.insert(
                cand.id,
                SpecializedEnumRepr::SentinelNiche {
                    none_variant: cand.none_variant,
                    some_variant: cand.some_variant,
                    some_field: cand.some_field,
                },
            );
        } else if !cand.single_inhabited_untagged {
            remaining_tag_enums.push((cand.id, false));
        }
    }
    if plan.sentinel_niche_count() > 0 {
        plan.sentinel_none = sentinel_candidate;
    }

    // Pass C: All remaining internal `WireEnumRepr::Tag` enums -> `SpecializedEnumRepr::IntTag`.
    for (id, fieldless) in remaining_tag_enums {
        plan.decisions
            .insert(id, SpecializedEnumRepr::IntTag { fieldless });
    }

    // Pass D: Identify deeply immutable `>=2`-variant `IntTag { fieldless: false }` enums so
    // lowering can set `needs_clone = false` and hoist fieldless variants to shared singletons.
    collect_immutable_int_tag_enums(&mut plan, global_types, audit);

    plan
}

/// Identifies deeply immutable `>=2`-variant `IntTag { fieldless: false }` enums so lowering can
/// set `needs_clone = false` and hoist fieldless variants to shared singletons.
///
/// JS primitive values (`u32`, `f64`, `bool`, `char`, `IntTag { fieldless: true }`,
/// `NullNiche`/`SentinelNiche` over those, non-fat `&T`) are immutable by value even if the
/// same primitive type appears as a field of some other `&mut`-borrowed struct/enum, whereas
/// `UnsafeCell` wrappers along any transparent chain are always rejected.
fn collect_immutable_int_tag_enums(
    plan: &mut EnumReprPlan,
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
) {
    let effective_direct_immutable = |ty: TypeId| -> bool {
        let mut cur = ty;
        let mut seen = TypeCycleGuard::default();
        while seen.insert(cur) {
            if audit.has(cur, TypeEscapeFlags::UNSAFE_CELL) {
                return false;
            }
            let Some(d) = global_types.get(&cur) else {
                return false;
            };
            if d.layout.is_zst() {
                return true;
            }
            if let Some(next) = transparent_step(d) {
                cur = next;
                continue;
            }
            match effective_repr(cur, d, &plan.decisions) {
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
    };

    for (&id, &repr) in &plan.decisions {
        if !matches!(repr, SpecializedEnumRepr::IntTag { fieldless: false })
            || audit.has(id, TypeEscapeFlags::MUTATED)
        {
            continue;
        }
        let Some(desc) = global_types.get(&id) else {
            continue;
        };
        if desc.layout.needs_drop() || desc.tag_key().is_some() {
            continue;
        }
        let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        if variants.len() < 2 {
            continue;
        }
        let all_payloads_immutable = variants.iter().all(|v| {
            v.fields
                .iter()
                .all(|f| is_zst_global(f.ty, global_types) || effective_direct_immutable(f.ty))
        });
        if all_payloads_immutable {
            plan.immutable_int_tag_enums.insert(id);
        }
    }
}

pub(super) fn is_zst_global(ty: TypeId, global: &BTreeMap<TypeId, TypeDescriptor>) -> bool {
    global.get(&ty).is_some_and(|d| d.layout.is_zst())
}

fn is_uninhabited_global(ty: TypeId, global: &BTreeMap<TypeId, TypeDescriptor>) -> bool {
    is_uninhabited_global_at(ty, global, 0)
}

fn is_uninhabited_global_at(
    ty: TypeId,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    let peeled = peel_global(ty, global);
    match global.get(&peeled).map(|d| &d.kind) {
        Some(TypeKind::Never) => true,
        Some(TypeKind::Pattern(base)) => is_uninhabited_global_at(*base, global, depth + 1),
        Some(TypeKind::Tuple(elements)) => elements
            .iter()
            .any(|e| is_uninhabited_global_at(*e, global, depth + 1)),
        Some(TypeKind::Array { element, length }) => {
            *length > 0 && is_uninhabited_global_at(*element, global, depth + 1)
        }
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) => fields
            .iter()
            .any(|f| is_uninhabited_global_at(f.ty, global, depth + 1)),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) => variants.iter().all(|variant| {
            variant
                .fields
                .iter()
                .any(|f| is_uninhabited_global_at(f.ty, global, depth + 1))
        }),
        _ => false,
    }
}

pub(super) fn single_non_zst_field(
    fields: &[FieldDescriptor],
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> Option<(u32, TypeId)> {
    let mut found = None;
    for (idx, field) in fields.iter().enumerate() {
        if is_zst_global(field.ty, global) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some((idx as u32, field.ty));
    }
    found
}

/// Local-table counterpart of [`single_non_zst_field`]: returns `None` if any field descriptor is
/// absent from `local`, or `Some(result)` when all field descriptors were resolved locally.
pub(super) fn single_non_zst_field_local(
    fields: &[FieldDescriptor],
    local: &rcgjs_object::jir::types::TypeTable,
) -> Option<Option<(u32, TypeId)>> {
    let mut found = None;
    for (idx, field) in fields.iter().enumerate() {
        let desc = local.get(field.ty)?;
        if desc.layout.is_zst() {
            continue;
        }
        if found.is_some() {
            return Some(None);
        }
        found = Some((idx as u32, field.ty));
    }
    Some(found)
}

/// Counts transparent + single-field-enum nesting depth so `Option<T>` is decided before
/// `Option<Option<T>>` / `Option<ManuallyDrop<Option<T>>>`.
fn transparent_enum_depth(mut ty: TypeId, global: &BTreeMap<TypeId, TypeDescriptor>) -> u32 {
    let mut depth = 0u32;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(desc) = global.get(&ty) else {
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
                let next = single_non_zst_field(&variants[0].fields, global)
                    .or_else(|| single_non_zst_field(&variants[1].fields, global))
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

fn effective_repr(
    ty: TypeId,
    desc: &TypeDescriptor,
    decisions: &BTreeMap<TypeId, SpecializedEnumRepr>,
) -> Option<EnumRepr> {
    decisions
        .get(&ty)
        .copied()
        .map(EnumRepr::from)
        .or_else(|| desc.js.enum_repr.map(EnumRepr::from))
}

/// Whether JS `null` could ever be a valid runtime value of `ty`.
fn may_inhabit_null(
    mut ty: TypeId,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
    decisions: &BTreeMap<TypeId, SpecializedEnumRepr>,
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(desc) = global.get(&ty) else {
            return true;
        };
        if desc.boundary() != PinnedBoundary::None {
            return true;
        }
        if desc.js.transparent.is_some() && audit.has(ty, TypeEscapeFlags::HOST_BOUNDARY) {
            return true;
        }
        if matches!(
            desc.kind,
            TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never
        ) {
            return true;
        }
        if matches!(
            decisions.get(&ty),
            Some(SpecializedEnumRepr::NullNiche { .. } | SpecializedEnumRepr::SentinelNiche { .. })
        ) {
            return true;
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
fn payload_is_non_object_primitive(
    mut ty: TypeId,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    decisions: &BTreeMap<TypeId, SpecializedEnumRepr>,
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(desc) = global.get(&ty) else {
            return false;
        };
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        if matches!(
            effective_repr(ty, desc, decisions),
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

/// Whether our private module-scope sentinel (`const $sn = {};`) could ever be a valid runtime
/// value of `ty`.
fn may_inhabit_sentinel_none(
    mut ty: TypeId,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    decisions: &BTreeMap<TypeId, SpecializedEnumRepr>,
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(desc) = global.get(&ty) else {
            return true;
        };
        if matches!(
            desc.kind,
            TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never
        ) {
            return true;
        }
        match effective_repr(ty, desc, decisions) {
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
