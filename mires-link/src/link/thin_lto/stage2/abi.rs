//! Per-partition ABI planning, local screening, ABI rewriting, and post-ABI windowed
//! array/erased-cast analyses for ThinLTO miss partitions.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use mires_jir_ssa::repr::{Carrier, Func, OpKind, RCallee};
use mires_object::index_vec::IndexVec;
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::interns::{Interns, SigId};
use mires_object::jir::semantic::{DirectItemRef, ItemId};
use mires_object::jir::summary::{
    ArgOrigin, ItemClass, MutabilityFacts, PhysicalArgumentFacts, PhysicalBoundaryFacts,
    PhysicalCallFacts, PhysicalSummary, PhysicalValueFacts, SequenceShape,
};
use mires_object::jir::types::{
    AdtKind, FieldDescriptor, FieldKey, IntWidth, JsFacts, JsShape, SigAbi, SpecializedEnumRepr,
    TypeId, TypeKind,
};
use mires_object::object::ItemKind;

use crate::analysis::callgraph;
use crate::analysis::effects::{
    compute_from_local_summaries, extract_local_effects, EffectsOptions, LocalEffectsSummary,
    Purity, Summaries, Summary,
};
use crate::daemon::{
    CachedPartitionAbiSnapshot, ItemAbiSnapshotFacts, PartitionAbiKey, PartitionAbiMemCache,
    RetainedInternsOwner,
};
use crate::fast_hash::LookupMap;
use crate::item::{JsName, LinkItem, LinkJir};
use crate::link::compile::InstalledStrRegion;
use crate::link::partition::cache::exe_fingerprint;
use crate::link::partition::{GroupIdx, PartIdx};
use crate::lower::js::ptr::ErasedCastFacts;
use crate::opts::Opts;
use crate::plan::abi_flat::{
    classify_single_item_abi_candidacy, compute_single_caller_result_profile_hash,
    func_zero_offset_op_count, scan_single_item_abi_facts, verify_caller_zero_offset_unchanged,
    AbiPlan,
};
use crate::plan::pod_flat::PodFlatPlan;
use crate::ptr_key::InternsKey;

use super::super::stage1::ThinLtoPlan;
use super::phase_o::{
    func_op_weight, hash_body_semantic, hash_item_kind, hash_linkage, hash_opt_abi_signature,
    run_partition_tasks, PartitionPreAbi,
};
use super::{
    hash_func_canonical, hash_func_canonical_vec, hash_func_raw, hash_opt_hash, hash_str_lp,
    hash_type_closure, AbiRewrittenFuncMap, ArrayParamMaps, GroupAbi, MissGroupKind, MissMode,
    PartitionWork, PreAbiFuncMap, SpeculativeGroupAbi, ThinLtoLowerEnv, ThinLtoLowerer,
    ThinLtoMissGroup,
};

/// Maximum number of edited owned items in one partition for which incremental
/// [`PartitionAbiMemCache`] snapshot reuse is attempted before falling back to full planning.
const MAX_INCREMENTAL_ABI_CHANGED: usize = 32;

// -------------------------------------------------------------------------------------------
// Step 3b-2: Partition-local flat ABI planning + screening
// -------------------------------------------------------------------------------------------

pub(super) struct PartitionAbiPlanCtx<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) partitions: &'a IndexVec<PartIdx, PartitionWork>,
    pub(super) plan: &'a ThinLtoPlan,
    pub(super) env: &'a ThinLtoLowerEnv<'a>,
    pub(super) has_custom_allocator: bool,
    pub(super) base_abi_excluded: &'a BTreeSet<ItemId>,
    pub(super) committed_native_types: &'a BTreeSet<TypeId>,
    pub(super) part_array_params: &'a [ArrayParamMaps],
    pub(super) host_str: crate::plan::bstr_abi::HostStrMask<'a>,
    pub(super) part_abi_cache: Option<&'a PartitionAbiMemCache>,
    pub(super) opts_digest: Hash128,
}

#[inline]
fn hash_item_id(hasher: &mut Hasher128, id: ItemId) {
    hasher.write(&id.definition.crate_id.to_le_bytes());
    hasher.write(&id.definition.local_hash.to_le_bytes());
    hasher.write(&id.instantiation.to_le_bytes());
}

#[inline]
fn hash_sequence_shape(hasher: &mut Hasher128, shape: SequenceShape) {
    match shape {
        SequenceShape::None => hasher.write(&[0]),
        SequenceShape::Slice => hasher.write(&[1]),
        SequenceShape::FixedArray { len } => {
            hasher.write(&[2]);
            hasher.write(&len.to_le_bytes());
        }
    }
}

#[inline]
fn hash_mutability_facts(hasher: &mut Hasher128, mutability: MutabilityFacts) {
    let tag: u8 = match mutability {
        MutabilityFacts::Immutable => 0,
        MutabilityFacts::MutableReadOnly => 1,
        MutabilityFacts::MutableCopyBack => 2,
    };
    hasher.write(&[tag]);
}

#[inline]
fn hash_arg_origin(hasher: &mut Hasher128, origin: ArgOrigin) {
    match origin {
        ArgOrigin::Parameter(index) => {
            hasher.write(&[0]);
            hasher.write(&index.to_le_bytes());
        }
        ArgOrigin::Constant => hasher.write(&[1]),
        ArgOrigin::Computed => hasher.write(&[2]),
    }
}

fn hash_physical_value_facts(hasher: &mut Hasher128, facts: &PhysicalValueFacts) {
    let PhysicalValueFacts {
        ty,
        field_reads,
        field_writes,
        whole_forwards,
        escapes,
        retained,
        identity_observed,
        address_observed,
        mutability,
        sequence,
    } = *facts;
    hasher.write(&ty.0.to_le_bytes());
    hasher.write(&field_reads.to_le_bytes());
    hasher.write(&field_writes.to_le_bytes());
    hasher.write(&whole_forwards.to_le_bytes());
    hasher.write(&[
        u8::from(escapes),
        u8::from(retained),
        u8::from(identity_observed),
        u8::from(address_observed),
    ]);
    hash_mutability_facts(hasher, mutability);
    hash_sequence_shape(hasher, sequence);
}

fn hash_physical_summary(
    hasher: &mut Hasher128,
    phys: &PhysicalSummary,
    include_semantic_hash: bool,
) {
    let PhysicalSummary {
        format,
        item,
        semantic_hash,
        parameters,
        result,
        calls,
        boundary,
    } = phys;
    hasher.write(&format.to_le_bytes());
    hash_item_id(hasher, *item);
    if include_semantic_hash {
        hasher.write(&semantic_hash.to_bytes());
    }
    hasher.write(&(parameters.len() as u64).to_le_bytes());
    for param in parameters {
        hash_physical_value_facts(hasher, param);
    }
    hash_physical_value_facts(hasher, result);
    hasher.write(&(calls.len() as u64).to_le_bytes());
    for call in calls {
        let PhysicalCallFacts {
            callee,
            arguments,
            result: call_result,
        } = call;
        hash_item_id(hasher, *callee);
        hasher.write(&(arguments.len() as u64).to_le_bytes());
        for arg in arguments {
            let PhysicalArgumentFacts {
                ty,
                origin,
                sequence,
            } = *arg;
            hasher.write(&ty.0.to_le_bytes());
            hash_arg_origin(hasher, origin);
            hash_sequence_shape(hasher, sequence);
        }
        hasher.write(&call_result.0.to_le_bytes());
    }
    let PhysicalBoundaryFacts {
        canonical_wrapper_eligible,
        host,
        indirect,
        virtual_call,
        address_observed,
    } = *boundary;
    hasher.write(&[
        u8::from(canonical_wrapper_eligible),
        u8::from(host),
        u8::from(indirect),
        u8::from(virtual_call),
        u8::from(address_observed),
    ]);
}

#[inline]
fn hash_carrier(hasher: &mut Hasher128, carrier: Carrier) {
    let tag: u8 = match carrier {
        Carrier::Baseline => 0,
        Carrier::FmtKernel => 1,
        Carrier::NativeBox => 2,
        Carrier::NativeMap => 3,
        Carrier::NativeRc => 4,
        Carrier::NativeVec => 5,
        Carrier::SoaVec => 6,
    };
    hasher.write(&[tag]);
}

#[inline]
fn encode_summary_bits(summary: Option<&Summary>) -> u8 {
    let Some(s) = summary else {
        return 0;
    };
    let purity_bits: u8 = match s.purity {
        Purity::Const => 1,
        Purity::Read => 2,
        Purity::Effect => 3,
    };
    purity_bits | (u8::from(s.may_unwind) << 2) | (u8::from(s.may_abort) << 3)
}

#[derive(Clone, Copy)]
enum ItemMetaHashMode {
    /// Full partition-key / fast-key hashing (includes body semantic hash, full `item.refs`, and
    /// full `PhysicalSummary`).
    FullKey,
    /// Incremental caller-only metadata hashing (excludes body semantic hash; skips
    /// `PhysicalSummary` for non-aggregate items and filters `Ok`-func `item.refs` to
    /// `NamePool`-collidable symbols).
    IncrementalMeta {
        include_physical: bool,
        filter_pool_only_refs: bool,
    },
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal ABI metadata and $n1 collision hasher threading pre-scanned collision slice and scratch buffer"
)]
fn hash_item_table_meta_and_collisions(
    hasher: &mut Hasher128,
    table: &BTreeMap<JsName, LinkItem>,
    name: &JsName,
    host_str: crate::plan::bstr_abi::HostStrMask<'_>,
    in_part_funcs: bool,
    include_body_hash: bool,
    n1_names: &[&str],
    clone_prefix: &mut String,
) {
    let mode = if include_body_hash {
        ItemMetaHashMode::FullKey
    } else {
        ItemMetaHashMode::IncrementalMeta {
            include_physical: true,
            filter_pool_only_refs: false,
        }
    };
    hash_item_table_meta_and_collisions_with_mode(
        hasher,
        table,
        name,
        host_str,
        in_part_funcs,
        mode,
        n1_names,
        clone_prefix,
    );
}

/// Returns `true` iff `name` can ever collide with a generated `NamePool` symbol inside
/// `abi_flat` / `bstr_abi` / `zero_offset` (`<source>$n*`, `$se*`, or `$r*` spill slots).
#[inline]
fn is_abi_name_pool_relevant_ref(name: &str) -> bool {
    name.contains("$n") || name.starts_with("$r") || name.starts_with("$se")
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal ABI metadata and $n1 collision hasher with caller-only physical/ref filtering"
)]
fn hash_item_table_meta_and_collisions_with_mode(
    hasher: &mut Hasher128,
    table: &BTreeMap<JsName, LinkItem>,
    name: &JsName,
    host_str: crate::plan::bstr_abi::HostStrMask<'_>,
    in_part_funcs: bool,
    mode: ItemMetaHashMode,
    n1_names: &[&str],
    clone_prefix: &mut String,
) {
    hash_item_table_meta_and_collisions_resolved(
        hasher,
        table.get(name),
        name,
        host_str,
        in_part_funcs,
        mode,
        n1_names,
        clone_prefix,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal ABI metadata and $n1 collision hasher using pre-resolved LinkItem"
)]
fn hash_item_table_meta_and_collisions_resolved(
    hasher: &mut Hasher128,
    item: Option<&LinkItem>,
    name: &JsName,
    host_str: crate::plan::bstr_abi::HostStrMask<'_>,
    in_part_funcs: bool,
    mode: ItemMetaHashMode,
    n1_names: &[&str],
    clone_prefix: &mut String,
) {
    let (include_body_hash, include_physical, filter_pool_only_refs) = match mode {
        ItemMetaHashMode::FullKey => (true, true, false),
        ItemMetaHashMode::IncrementalMeta {
            include_physical,
            filter_pool_only_refs,
        } => (false, include_physical, filter_pool_only_refs),
    };
    hash_str_lp(hasher, name.as_str());
    hasher.write(&[u8::from(host_str.is_host(name)), u8::from(in_part_funcs)]);

    if let Some(item) = item {
        if in_part_funcs {
            // `abi_flat::record_physical_summaries` and `physical_evidence_for_item` literally
            // inspect `has_body_or_header()`, `body_ref()`, and `semantic()` on `part_funcs`
            // entries, so these must be hashed for owned items present in `part_funcs`.
            hasher.write(&[
                1,
                u8::from(item.jir.has_body_or_header()),
                u8::from(item.jir.body_ref().is_some()),
            ]);
            hash_item_kind(hasher, item.kind);
            hash_linkage(hasher, &item.linkage);
            hash_body_semantic(hasher, item.jir.semantic());
        } else {
            // Items absent from `part_funcs` (statics, vtables, allocs, consts, skipped
            // `repr.bodies`) are read ONLY for `item.refs` and `<name>$n1*` collisions by
            // `abi_flat`. Keep their digest 100% decode-state independent across COLD (`Decoded`)
            // and WARM (`Encoded`).
            hasher.write(&[2, u8::from(item.jir.has_body())]);
            hash_item_kind(hasher, item.kind);
            hash_linkage(hasher, &item.linkage);
            if let Some(dg_ty) = item
                .jir
                .summary()
                .and_then(|s| s.thin())
                .and_then(|t| t.drop_glue_ty())
            {
                hasher.write(&[1]);
                hasher.write(&dg_ty.0.to_le_bytes());
            } else {
                hasher.write(&[0]);
            }
        }
        hash_str_lp(hasher, &item.crate_name);
        if filter_pool_only_refs {
            let mut count = 0u64;
            for r in &item.refs {
                if is_abi_name_pool_relevant_ref(r.as_str()) {
                    count += 1;
                    hash_str_lp(hasher, r.as_str());
                }
            }
            hasher.write(&count.to_le_bytes());
        } else {
            hasher.write(&(item.refs.len() as u64).to_le_bytes());
            for r in &item.refs {
                hash_str_lp(hasher, r.as_str());
            }
        }
        if let Some(summary) = item.jir.summary() {
            hasher.write(&[1]);
            hasher.write(&summary.class().0.to_le_bytes());
            let sem_hash = summary.semantic_hash();
            if include_body_hash {
                hash_opt_hash(hasher, sem_hash);
            } else {
                hasher.write(&[u8::from(sem_hash.is_some())]);
            }
            if include_physical {
                if let Some(phys) = summary.physical() {
                    hasher.write(&[1, u8::from(Some(phys.semantic_hash) == sem_hash)]);
                    hash_physical_summary(hasher, phys, include_body_hash);
                } else {
                    hasher.write(&[0]);
                }
            } else {
                hasher.write(&[2]);
            }
        } else {
            hasher.write(&[0]);
        }
    } else {
        hasher.write(&[0]);
    }

    // Hash any global name literally colliding with `<owned>$n1*` (matches `partition_name_pool`).
    if n1_names.is_empty() {
        hasher.write(&0u64.to_le_bytes());
        return;
    }
    clone_prefix.clear();
    clone_prefix.push_str(name.as_str());
    clone_prefix.push_str("$n1");
    let start = n1_names.partition_point(|&existing| existing < clone_prefix.as_str());
    let mut collisions = 0u64;
    for &existing in &n1_names[start..] {
        if !existing.starts_with(clone_prefix.as_str()) {
            break;
        }
        collisions += 1;
        hash_str_lp(hasher, existing);
    }
    hasher.write(&collisions.to_le_bytes());
}

#[inline]
fn hash_resolved_str_local(
    hasher: &mut Hasher128,
    id: mires_object::jir::interns::StrId,
    interns: &Interns,
) {
    match interns.str(id) {
        Some(s) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, s);
        }
        None => hasher.write(&[0]),
    }
}

#[inline]
fn hash_direct_ref_local(hasher: &mut Hasher128, direct: DirectItemRef, interns: &Interns) {
    hash_item_id(hasher, direct.item);
    hash_resolved_str_local(hasher, direct.link_name, interns);
}

fn hash_specialized_enum_repr_local(hasher: &mut Hasher128, spec: SpecializedEnumRepr) {
    match spec {
        SpecializedEnumRepr::NullNiche {
            none_variant,
            some_variant,
        } => {
            hasher.write(&[1]);
            hasher.write(&none_variant.as_u32().to_le_bytes());
            hasher.write(&some_variant.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::IntTag { fieldless } => {
            hasher.write(&[2, u8::from(fieldless)]);
        }
        SpecializedEnumRepr::SentinelNiche {
            none_variant,
            some_variant,
            some_field,
        } => {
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

fn collect_direct_type_children(ty: TypeId, interns: &Interns, out: &mut Vec<TypeId>) {
    let Some(desc) = interns.types.get(ty) else {
        return;
    };
    out.push(desc.js.peeled);
    if let Some(tf) = desc.js.transparent {
        out.push(tf.ty);
    }
    match &desc.js.shape {
        JsShape::UnsizedTail(tf) => out.push(tf.ty),
        JsShape::PositionalFields(fields)
        | JsShape::Coroutine {
            upvar_fields: fields,
        } => {
            for f in fields {
                out.push(f.ty);
            }
        }
        JsShape::Plain | JsShape::Int(_) | JsShape::Pointer(_) | JsShape::Enum(_) => {}
    }
    let push_sig = |sig_id: SigId, out: &mut Vec<TypeId>| {
        if let Some(sig) = interns.sigs.get(sig_id) {
            out.extend(sig.inputs.iter().copied());
            out.push(sig.output);
        }
    };
    match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Opaque
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_) => {}
        TypeKind::Tuple(elems) => out.extend(elems.iter().copied()),
        TypeKind::Array { element, .. }
        | TypeKind::Slice(element)
        | TypeKind::Pattern(element)
        | TypeKind::Reference {
            pointee: element, ..
        }
        | TypeKind::RawPointer {
            pointee: element, ..
        } => out.push(*element),
        TypeKind::Adt { args, kind, .. } => {
            out.extend(args.iter().copied());
            match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for f in fields {
                        out.push(f.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            out.push(f.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            }
        }
        TypeKind::FnDef { sig, .. } | TypeKind::FnPtr { sig } => push_sig(*sig, out),
        TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
            out.extend(upvars.iter().copied());
        }
        TypeKind::Coroutine(coro) => {
            out.extend(coro.upvars.iter().copied());
            for sl in &coro.saved_locals {
                out.push(sl.ty);
            }
        }
    }
}

fn hash_field_descriptors_local(
    hasher: &mut Hasher128,
    fields: &[FieldDescriptor],
    interns: &Interns,
) {
    hasher.write(&(fields.len() as u64).to_le_bytes());
    for field in fields {
        match field.key {
            FieldKey::Name(s) => {
                hasher.write(&[0]);
                hash_resolved_str_local(hasher, s, interns);
            }
            FieldKey::Index(i) => {
                hasher.write(&[1]);
                hasher.write(&i.to_le_bytes());
            }
            FieldKey::Transparent => hasher.write(&[2]),
        }
        hasher.write(&field.ty.0.to_le_bytes());
        hasher.write(&field.offset.to_le_bytes());
    }
}

fn hash_sig_local(hasher: &mut Hasher128, sig_id: SigId, interns: &Interns) {
    match interns.sigs.get(sig_id) {
        Some(sig) => {
            hasher.write(&[1]);
            hasher.write(&(sig.inputs.len() as u64).to_le_bytes());
            for &ty in &sig.inputs {
                hasher.write(&ty.0.to_le_bytes());
            }
            hasher.write(&sig.output.0.to_le_bytes());
            match sig.abi {
                SigAbi::Rust => hasher.write(&[0]),
                SigAbi::RustCall { spread_arity } => {
                    hasher.write(&[1]);
                    match spread_arity {
                        Some(a) => {
                            hasher.write(&[1]);
                            hasher.write(&a.to_le_bytes());
                        }
                        None => hasher.write(&[0]),
                    }
                }
                SigAbi::C => hasher.write(&[2]),
                SigAbi::Other(s) => {
                    hasher.write(&[3]);
                    hash_resolved_str_local(hasher, s, interns);
                }
            }
            hasher.write(&[u8::from(sig.track_caller), u8::from(sig.unwind)]);
        }
        None => hasher.write(&[0]),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive direct primitive byte hasher over every TypeKind variant without postcard allocation"
)]
fn hash_type_local_fields(
    hasher: &mut Hasher128,
    ty: TypeId,
    interns: &Interns,
    opaque_types: Option<&BTreeSet<TypeId>>,
) {
    use crate::link::compile::fn_cache::{
        hash_enum_meta, hash_enum_tag_layout, hash_layout_facts, hash_nominal_abi,
        hash_pinned_boundary, hash_pointer_form, hash_struct_meta, hash_wire_enum_repr,
    };

    let types = &interns.types;
    hasher.write(&ty.0.to_le_bytes());
    hasher.write(&[u8::from(opaque_types.is_some_and(|set| set.contains(&ty)))]);
    match types.specialized_enum_repr(ty) {
        Some(spec) => {
            hasher.write(&[1]);
            hash_specialized_enum_repr_local(hasher, spec);
        }
        None => hasher.write(&[0]),
    }
    let Some(desc) = types.get(ty) else {
        hasher.write(&[0]);
        return;
    };
    hasher.write(&[1]);
    match desc.name {
        Some(n) => {
            hasher.write(&[1]);
            hash_resolved_str_local(hasher, n, interns);
        }
        None => hasher.write(&[0]),
    }
    hash_layout_facts(hasher, desc.layout);
    let JsFacts {
        is_indirect,
        needs_clone,
        crosses_transparent_union,
        transparent,
        peeled,
        byte_element,
        shape,
        is_freeze,
    } = &desc.js;
    hasher.write(&[
        u8::from(*is_indirect),
        u8::from(*needs_clone),
        u8::from(*crosses_transparent_union),
        u8::from(*byte_element),
        u8::from(*is_freeze),
    ]);
    hasher.write(&peeled.0.to_le_bytes());
    if let Some(tf) = transparent {
        hasher.write(&[1]);
        hasher.write(&tf.field.as_u32().to_le_bytes());
        hasher.write(&tf.ty.0.to_le_bytes());
    } else {
        hasher.write(&[0]);
    }
    match shape {
        JsShape::Plain => hasher.write(&[0]),
        JsShape::Int(int) => {
            hasher.write(&[1, u8::from(int.signed), int.width as u8]);
        }
        JsShape::Pointer(form) => {
            hasher.write(&[2]);
            hash_pointer_form(hasher, *form);
        }
        JsShape::Enum(repr) => {
            hasher.write(&[3]);
            hash_wire_enum_repr(hasher, *repr);
        }
        JsShape::UnsizedTail(tf) => {
            hasher.write(&[4]);
            hasher.write(&tf.field.as_u32().to_le_bytes());
            hasher.write(&tf.ty.0.to_le_bytes());
        }
        JsShape::PositionalFields(fields) => {
            hasher.write(&[5]);
            hash_field_descriptors_local(hasher, fields.as_slice(), interns);
        }
        JsShape::Coroutine { upvar_fields } => {
            hasher.write(&[6]);
            hash_field_descriptors_local(hasher, upvar_fields.as_slice(), interns);
        }
    }
    match &desc.kind {
        TypeKind::Bool => hasher.write(&[0]),
        TypeKind::Char => hasher.write(&[1]),
        TypeKind::Integer { signed, width } => {
            hasher.write(&[2, u8::from(*signed), *width as u8]);
        }
        TypeKind::Float(w) => hasher.write(&[3, *w as u8]),
        TypeKind::Str => hasher.write(&[4]),
        TypeKind::Never => hasher.write(&[5]),
        TypeKind::Tuple(elems) => {
            hasher.write(&[6]);
            hasher.write(&(elems.len() as u64).to_le_bytes());
            for &el in elems {
                hasher.write(&el.0.to_le_bytes());
            }
        }
        TypeKind::Array { element, length } => {
            hasher.write(&[7]);
            hasher.write(&element.0.to_le_bytes());
            hasher.write(&length.to_le_bytes());
        }
        TypeKind::Slice(element) => {
            hasher.write(&[8]);
            hasher.write(&element.0.to_le_bytes());
        }
        TypeKind::Reference { pointee, mutable } => {
            hasher.write(&[9, u8::from(*mutable)]);
            hasher.write(&pointee.0.to_le_bytes());
        }
        TypeKind::RawPointer { pointee, mutable } => {
            hasher.write(&[10, u8::from(*mutable)]);
            hasher.write(&pointee.0.to_le_bytes());
        }
        TypeKind::Adt {
            def,
            args,
            abi,
            boundary,
            kind,
        } => {
            hasher.write(&[11]);
            hasher.write(&def.crate_id.to_le_bytes());
            hasher.write(&def.local_hash.to_le_bytes());
            hasher.write(&(args.len() as u64).to_le_bytes());
            for &arg in args {
                hasher.write(&arg.0.to_le_bytes());
            }
            hash_nominal_abi(hasher, *abi);
            hash_pinned_boundary(hasher, *boundary);
            match kind {
                AdtKind::Struct { name, fields, meta } => {
                    hasher.write(&[0]);
                    hash_resolved_str_local(hasher, *name, interns);
                    hash_field_descriptors_local(hasher, fields.as_slice(), interns);
                    hash_struct_meta(hasher, meta);
                }
                AdtKind::Union {
                    name,
                    fields,
                    opaque,
                } => {
                    hasher.write(&[1, u8::from(*opaque)]);
                    hash_resolved_str_local(hasher, *name, interns);
                    hash_field_descriptors_local(hasher, fields.as_slice(), interns);
                }
                AdtKind::Enum {
                    variants,
                    tag_layout,
                    result_ok_variant,
                    tag_key,
                    meta,
                } => {
                    hasher.write(&[2]);
                    hasher.write(&(variants.len() as u64).to_le_bytes());
                    for var in variants {
                        hash_resolved_str_local(hasher, var.name, interns);
                        hasher.write(&var.logical_discr.to_le_bytes());
                        hash_field_descriptors_local(hasher, var.fields.as_slice(), interns);
                    }
                    hash_enum_tag_layout(hasher, tag_layout);
                    match result_ok_variant {
                        Some(v) => {
                            hasher.write(&[1]);
                            hasher.write(&v.as_u32().to_le_bytes());
                        }
                        None => hasher.write(&[0]),
                    }
                    hash_enum_meta(hasher, meta);
                    match tag_key {
                        Some(k) => {
                            hasher.write(&[1]);
                            hash_resolved_str_local(hasher, *k, interns);
                        }
                        None => hasher.write(&[0]),
                    }
                }
                AdtKind::Opaque => hasher.write(&[3]),
            }
        }
        TypeKind::Pattern(inner) => {
            hasher.write(&[12]);
            hasher.write(&inner.0.to_le_bytes());
        }
        TypeKind::Opaque => hasher.write(&[13]),
        TypeKind::FnDef { def, sig, instance } => {
            hasher.write(&[14]);
            hasher.write(&def.crate_id.to_le_bytes());
            hasher.write(&def.local_hash.to_le_bytes());
            hash_sig_local(hasher, *sig, interns);
            match instance {
                Some(dir) => {
                    hasher.write(&[1]);
                    hash_direct_ref_local(hasher, *dir, interns);
                }
                None => hasher.write(&[0]),
            }
        }
        TypeKind::FnPtr { sig } => {
            hasher.write(&[15]);
            hash_sig_local(hasher, *sig, interns);
        }
        TypeKind::Dynamic { principal, auto } => {
            hasher.write(&[16]);
            match principal {
                Some(key) => {
                    hasher.write(&[1]);
                    hasher.write(&key.def.crate_id.to_le_bytes());
                    hasher.write(&key.def.local_hash.to_le_bytes());
                    hasher.write(&key.args_hash.to_le_bytes());
                }
                None => hasher.write(&[0]),
            }
            hasher.write(&(auto.len() as u64).to_le_bytes());
            for a in auto {
                hasher.write(&a.crate_id.to_le_bytes());
                hasher.write(&a.local_hash.to_le_bytes());
            }
        }
        TypeKind::Closure {
            def,
            upvars,
            fn_pointer_shim,
        } => {
            hasher.write(&[17]);
            hasher.write(&def.crate_id.to_le_bytes());
            hasher.write(&def.local_hash.to_le_bytes());
            hasher.write(&(upvars.len() as u64).to_le_bytes());
            for &u in upvars {
                hasher.write(&u.0.to_le_bytes());
            }
            match fn_pointer_shim {
                Some(dir) => {
                    hasher.write(&[1]);
                    hash_direct_ref_local(hasher, *dir, interns);
                }
                None => hasher.write(&[0]),
            }
        }
        TypeKind::Coroutine(coro) => {
            hasher.write(&[18]);
            hasher.write(&coro.def.crate_id.to_le_bytes());
            hasher.write(&coro.def.local_hash.to_le_bytes());
            hasher.write(&(coro.upvars.len() as u64).to_le_bytes());
            for &u in &coro.upvars {
                hasher.write(&u.0.to_le_bytes());
            }
            hasher.write(&(coro.saved_locals.len() as u64).to_le_bytes());
            for sl in &coro.saved_locals {
                hash_resolved_str_local(hasher, sl.key, interns);
                hasher.write(&sl.ty.0.to_le_bytes());
            }
            hasher.write(&(coro.states.len() as u64).to_le_bytes());
            for st in &coro.states {
                hasher.write(&(st.len() as u64).to_le_bytes());
                for id in st {
                    hasher.write(&id.0.to_le_bytes());
                }
            }
        }
        TypeKind::CoroutineClosure { def, upvars } => {
            hasher.write(&[19]);
            hasher.write(&def.crate_id.to_le_bytes());
            hasher.write(&def.local_hash.to_le_bytes());
            hasher.write(&(upvars.len() as u64).to_le_bytes());
            for &u in upvars {
                hasher.write(&u.0.to_le_bytes());
            }
        }
        TypeKind::Foreign(def) => {
            hasher.write(&[20]);
            hasher.write(&def.crate_id.to_le_bytes());
            hasher.write(&def.local_hash.to_le_bytes());
        }
    }
}

/// Computes deterministic per-`TypeId` transitive closure digests for every `TypeId` in `roots`
/// inside `interns` in O(V + E) time via bottom-up Tarjan SCC Merkle hashing (falling back to
/// `hash_type_closure` ONLY on cyclic recursive-type SCCs).
fn compute_type_closure_digests_for_interns(
    interns: &Interns,
    roots: &BTreeSet<TypeId>,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> LookupMap<TypeId, Hash128> {
    if roots.is_empty() {
        return LookupMap::default();
    }
    let types = &interns.types;
    let mut header_h = Hasher128::new();
    header_h.write(b"mires.daemon.part_abi.ty_merkle.v1\0");
    match types.sentinel_none() {
        Some(s) => {
            header_h.write(&[1]);
            hash_str_lp(&mut header_h, s);
        }
        None => header_h.write(&[0]),
    }
    match types.err_box_ctor() {
        Some(s) => {
            header_h.write(&[1]);
            hash_str_lp(&mut header_h, s);
        }
        None => header_h.write(&[0]),
    }
    let u32_ty = types.iter().find_map(|d| {
        matches!(
            d.kind,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            }
        )
        .then_some(d.id)
    });
    match u32_ty {
        Some(ty) => {
            header_h.write(&[1]);
            header_h.write(&ty.0.to_le_bytes());
        }
        None => header_h.write(&[0]),
    }
    let table_header_digest = header_h.finish();

    // 1. Discover the reachable TypeId subgraph in one O(V + E) BFS.
    let mut nodes: Vec<TypeId> = Vec::with_capacity(roots.len() * 2);
    let mut idx_of: LookupMap<TypeId, usize> = LookupMap::with_capacity(roots.len() * 2);
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(roots.len());
    for &root in roots {
        if !idx_of.contains_key(&root) {
            let idx = nodes.len();
            nodes.push(root);
            idx_of.insert(root, idx);
            queue.push_back(idx);
        }
    }
    let mut children: Vec<Vec<usize>> = Vec::new();
    let mut raw_children: Vec<TypeId> = Vec::new();
    while let Some(u) = queue.pop_front() {
        raw_children.clear();
        collect_direct_type_children(nodes[u], interns, &mut raw_children);
        let mut child_indices = Vec::with_capacity(raw_children.len());
        for &child_ty in &raw_children {
            let child_idx = if let Some(&existing) = idx_of.get(&child_ty) {
                existing
            } else {
                let next = nodes.len();
                nodes.push(child_ty);
                idx_of.insert(child_ty, next);
                queue.push_back(next);
                next
            };
            child_indices.push(child_idx);
        }
        children.push(child_indices);
    }

    // 2. Precompute per-node local field digests ONCE (parallelized for large type graphs),
    //    then combine bottom-up in Tarjan SCC order. Cyclic SCCs run a zero-alloc local BFS
    //    within the SCC referencing already-finalized outgoing SCC digests.
    let hash_local_one = |&ty: &TypeId| -> Hash128 {
        let mut h = Hasher128::new();
        hash_type_local_fields(&mut h, ty, interns, opaque_types);
        h.finish()
    };
    let local_digests: Vec<Hash128> = if nodes.len() >= 256 && crate::par::num_threads() > 1 {
        crate::par::map(&nodes, hash_local_one)
    } else {
        nodes.iter().map(hash_local_one).collect()
    };

    let sccs = crate::analysis::graph::tarjan_scc(nodes.len(), |i| children[i].iter().copied());
    let mut scc_id: Vec<u32> = vec![0; nodes.len()];
    for (idx, scc) in sccs.iter().enumerate() {
        for &u in scc {
            scc_id[u] = idx as u32;
        }
    }

    let mut digests: Vec<Hash128> = vec![Hash128::default(); nodes.len()];
    let mut stamp: Vec<u32> = Vec::new();
    let mut order_id: Vec<u32> = Vec::new();
    let mut bfs_queue: VecDeque<usize> = VecDeque::new();
    let mut bfs_gen: u32 = 0;

    for (cur_scc_idx, scc) in sccs.into_iter().enumerate() {
        let is_cyclic = scc.len() > 1 || scc.first().is_some_and(|&u| children[u].contains(&u));
        if is_cyclic {
            if stamp.is_empty() {
                stamp.resize(nodes.len(), 0);
                order_id.resize(nodes.len(), 0);
            }
            let cur_scc_u32 = cur_scc_idx as u32;
            for u in scc {
                bfs_gen = bfs_gen.wrapping_add(1);
                if bfs_gen == 0 {
                    stamp.fill(0);
                    bfs_gen = 1;
                }
                bfs_queue.clear();
                stamp[u] = bfs_gen;
                order_id[u] = 0;
                let mut next_ord: u32 = 1;
                bfs_queue.push_back(u);

                let mut th = Hasher128::new();
                th.write(&[1]);
                th.write(&table_header_digest.to_bytes());
                while let Some(v) = bfs_queue.pop_front() {
                    th.write(&local_digests[v].to_bytes());
                    th.write(&(children[v].len() as u64).to_le_bytes());
                    for &c in &children[v] {
                        if scc_id[c] == cur_scc_u32 {
                            if stamp[c] != bfs_gen {
                                stamp[c] = bfs_gen;
                                order_id[c] = next_ord;
                                next_ord += 1;
                                bfs_queue.push_back(c);
                            }
                            th.write(&[0]);
                            th.write(&order_id[c].to_le_bytes());
                        } else {
                            th.write(&[1]);
                            th.write(&digests[c].to_bytes());
                        }
                    }
                }
                digests[u] = th.finish();
            }
        } else {
            let u = scc[0];
            let mut th = Hasher128::new();
            th.write(&[0]);
            th.write(&table_header_digest.to_bytes());
            th.write(&local_digests[u].to_bytes());
            th.write(&(children[u].len() as u64).to_le_bytes());
            for &c in &children[u] {
                th.write(&digests[c].to_bytes());
            }
            digests[u] = th.finish();
        }
    }

    let mut out = LookupMap::with_capacity(roots.len());
    for &root in roots {
        if let Some(&idx) = idx_of.get(&root) {
            out.insert(root, digests[idx]);
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "hashes all non-body ABI-relevant metadata, signature, and candidacy facts for one item"
)]
fn compute_item_meta_and_sig_hash(
    table: &BTreeMap<JsName, LinkItem>,
    part_funcs: &PreAbiFuncMap,
    name: &JsName,
    allow_sentinel: bool,
    allow_by_value_ref: bool,
    op_policy: crate::analysis::reach::InterceptedOpPolicy,
    opaque_types: Option<&BTreeSet<TypeId>>,
    abi_excluded: &BTreeSet<ItemId>,
    host_str: crate::plan::bstr_abi::HostStrMask<'_>,
    n1_names: &[&str],
    clone_prefix: &mut String,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.part_abi_meta.v3\0");
    let part_entry = part_funcs.get(name);
    let item = table.get(name);

    // Pre-classify `Ok` functions so non-aggregate callers skip hashing `PhysicalSummary` (which
    // `abi_flat::record_physical_summaries` never inspects when `!aggregate`) and filter
    // `item.refs` to only `NamePool`-collidable symbols (`scan_single_item_abi_facts` already
    // covers intra-partition `unmodeled_refs` and `named_by_unlowered_in_scope` skips `Ok` funcs).
    let ok_candidacy: Option<(bool, bool, bool)> = match part_entry {
        Some(Ok(vf)) => item.and_then(|it| it.jir.interns()).map(|interns| {
            classify_single_item_abi_candidacy(
                item,
                vf.as_func(),
                interns,
                allow_sentinel,
                allow_by_value_ref,
                op_policy,
                opaque_types,
            )
        }),
        _ => None,
    };
    let is_ok_entry = matches!(part_entry, Some(Ok(_)));
    let summary_aggregate = item
        .and_then(|it| it.jir.summary())
        .is_some_and(|s| s.class().contains(ItemClass::AGGREGATE));
    let include_physical = match ok_candidacy {
        Some((_, is_agg, _)) => summary_aggregate || is_agg,
        None => true,
    };

    hash_item_table_meta_and_collisions_with_mode(
        &mut hasher,
        table,
        name,
        host_str,
        part_entry.is_some(),
        ItemMetaHashMode::IncrementalMeta {
            include_physical,
            filter_pool_only_refs: is_ok_entry,
        },
        n1_names,
        clone_prefix,
    );
    match part_entry {
        None => hasher.write(&[0]),
        Some(Err(decline)) => {
            hasher.write(&[1]);
            hash_str_lp(&mut hasher, decline.code());
        }
        Some(Ok(vf)) => {
            let func = vf.as_func();
            hasher.write(&[2, u8::from(abi_excluded.contains(&func.item))]);
            hash_item_id(&mut hasher, func.item);
            hash_opt_abi_signature(&mut hasher, Some(func.sig.abi));
            hasher.write(&(func.sig.arguments.len() as u64).to_le_bytes());
            for ty in &func.sig.arguments {
                hasher.write(&ty.0.to_le_bytes());
            }
            hasher.write(&func.sig.result.0.to_le_bytes());
            hasher.write(&(func.params().len() as u64).to_le_bytes());
            for &param in func.params() {
                let def = func.values[param];
                hasher.write(&def.ty.0.to_le_bytes());
                hash_carrier(&mut hasher, def.carrier);
            }
            hasher.write(&[u8::from(func.blocks.is_empty())]);
            if let (Some(interns), Some((is_cand, is_agg, ret_baseline))) =
                (item.and_then(|it| it.jir.interns()), ok_candidacy)
            {
                let mut sig_ty_roots: BTreeSet<TypeId> = BTreeSet::new();
                sig_ty_roots.extend(func.sig.arguments.iter().copied());
                sig_ty_roots.insert(func.sig.result);
                for &param in func.params() {
                    sig_ty_roots.insert(func.values[param].ty);
                }
                hash_type_closure(&mut hasher, &sig_ty_roots, interns, opaque_types);
                hasher.write(&[
                    1,
                    u8::from(is_cand),
                    u8::from(is_agg),
                    u8::from(ret_baseline),
                ]);
            } else {
                hasher.write(&[0]);
            }
        }
    }
    hasher.finish()
}

fn extract_interns_owner(item: &LinkItem) -> Option<RetainedInternsOwner> {
    match &item.jir {
        LinkJir::Decoded {
            linked_interns: Some(arc),
            ..
        }
        | LinkJir::Encoded {
            linked_interns: Some(arc),
            ..
        }
        | LinkJir::EvictedFn {
            linked_interns: Some(arc),
            ..
        }
        | LinkJir::SummaryOnly {
            linked_interns: Some(arc),
            ..
        } => Some(RetainedInternsOwner::Interns(Arc::clone(arc))),
        LinkJir::Decoded {
            object: Some(obj),
            linked_interns: None,
            ..
        }
        | LinkJir::Encoded {
            object: obj,
            linked_interns: None,
            ..
        }
        | LinkJir::EvictedFn {
            object: obj,
            linked_interns: None,
            ..
        } => Some(RetainedInternsOwner::Object(Arc::clone(obj))),
        _ => None,
    }
}

fn hash_opaque_types_key(opaque_types: Option<&BTreeSet<TypeId>>) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.part_abi.opaque.v1\0");
    if let Some(opaque) = opaque_types {
        hasher.write(&[1]);
        hasher.write(&(opaque.len() as u64).to_le_bytes());
        for &ty in opaque {
            hasher.write(&ty.0.to_le_bytes());
        }
    } else {
        hasher.write(&[0]);
    }
    hasher.finish()
}

struct PartitionAbiHashInputs {
    full_key: PartitionAbiKey,
    env_key: Hash128,
    /// Per-item canonical digest aligned 1-to-1 with `work.slice.items`.
    item_hashes: Vec<Hash128>,
    /// True iff `part_funcs` contains no keys outside `work.slice.items`.
    owned_only_funcs: bool,
    /// Precomputed raw-IR fast key fused during `compute_partition_abi_partials` when
    /// `owned_only_funcs` is true and every `Ok` item has an ABA-safe `RetainedInternsOwner`.
    fast_key: Option<PartitionAbiKey>,
    fast_interns_pool: Vec<RetainedInternsOwner>,
}

type AbiPartialItem<'a> = (Hash128, Option<(InternsKey<'a>, Vec<TypeId>)>);
type AbiInternsTypeRoots<'a> =
    BTreeMap<InternsKey<'a>, (&'a Interns, Option<RetainedInternsOwner>, BTreeSet<TypeId>)>;

struct PartitionAbiPartials<'a> {
    env_key: Hash128,
    owned_only_funcs: bool,
    partials: Vec<AbiPartialItem<'a>>,
    roots_by_interns: AbiInternsTypeRoots<'a>,
    fast_key: Option<PartitionAbiKey>,
    fast_interns_pool: Vec<RetainedInternsOwner>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes partition-level ABI environment key shared by fast-path and canonical hashing"
)]
fn compute_partition_abi_env_key(
    table: &BTreeMap<JsName, LinkItem>,
    work: &PartitionWork,
    part_funcs: &PreAbiFuncMap,
    plan: &ThinLtoPlan,
    opts_digest: Hash128,
    is_chunked: bool,
    optimized: bool,
    has_custom_allocator: bool,
    op_policy: crate::analysis::reach::InterceptedOpPolicy,
    opaque_types: Option<&BTreeSet<TypeId>>,
    whole_effects: Option<&Summaries>,
) -> Option<(Hash128, bool)> {
    let items = &work.slice.items;
    let mut env_hasher = Hasher128::new();
    env_hasher.write(b"mires.daemon.part_abi.v6\0");
    env_hasher.write(&exe_fingerprint().to_bytes());
    env_hasher.write(&opts_digest.to_bytes());
    env_hasher.write(&[
        u8::from(crate::opt::witness::enabled()),
        u8::from(is_chunked),
        u8::from(optimized),
        u8::from(has_custom_allocator),
        u8::from(plan.track_panic_unwind()),
        u8::from(op_policy.typed_heap()),
        u8::from(op_policy.rc_alloc_slice()),
        u8::from(op_policy.native_string()),
        u8::from(op_policy.native_vec()),
        u8::from(op_policy.all_global_vecs_are_native()),
        u8::from(op_policy.fat_str()),
        u8::from(op_policy.skip_fast_str_hooks()),
        u8::from(op_policy.native_rc()),
    ]);
    hash_str_lp(&mut env_hasher, &plan.spill_prefix);
    hash_str_lp(&mut env_hasher, plan.sentinel_err.as_str());

    if let Some(opaque) = opaque_types {
        env_hasher.write(&[1]);
        env_hasher.write(&(opaque.len() as u64).to_le_bytes());
        for &ty in opaque {
            env_hasher.write(&ty.0.to_le_bytes());
        }
    } else {
        env_hasher.write(&[0]);
    }

    env_hasher.write(&(work.slice.local_only_callees.len() as u64).to_le_bytes());
    for local in &work.slice.local_only_callees {
        hash_str_lp(&mut env_hasher, local.as_str());
    }

    env_hasher.write(&(items.len() as u64).to_le_bytes());
    for name in items {
        hash_str_lp(&mut env_hasher, name.as_str());
    }

    let owned_set: BTreeSet<&JsName> = if part_funcs.len() == items.len() {
        BTreeSet::new()
    } else {
        items.iter().collect()
    };
    let mut owned_only_funcs = true;
    let mut extra_count = 0u64;
    if part_funcs.len() != items.len() {
        let mut extra_ty_roots: BTreeSet<TypeId> = BTreeSet::new();
        for (name, res) in part_funcs {
            if owned_set.contains(name) {
                continue;
            }
            owned_only_funcs = false;
            extra_count += 1;
            hash_str_lp(&mut env_hasher, name.as_str());
            match res {
                Err(decline) => {
                    env_hasher.write(&[1]);
                    hash_str_lp(&mut env_hasher, decline.code());
                }
                Ok(vf) => {
                    let interns = table.get(name).and_then(|it| it.jir.interns())?;
                    env_hasher.write(&[2]);
                    extra_ty_roots.clear();
                    hash_func_canonical(
                        &mut env_hasher,
                        vf.as_func(),
                        interns,
                        false,
                        &mut extra_ty_roots,
                    );
                    hash_type_closure(&mut env_hasher, &extra_ty_roots, interns, opaque_types);
                }
            }
        }
    }
    env_hasher.write(&extra_count.to_le_bytes());

    if let Some(whole) = whole_effects {
        env_hasher.write(&[1]);
        let mut queried: BTreeSet<&str> = BTreeSet::new();
        for name in part_funcs.keys() {
            queried.insert(name.as_str());
        }
        for (name, res) in part_funcs {
            let (Ok(vf), Some(interns)) = (res, table.get(name).and_then(|it| it.jir.interns()))
            else {
                continue;
            };
            for block in &vf.as_func().blocks {
                for op in block.all_ops() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } = &op.kind
                    {
                        if let Some(sym) = interns.str(*link_name) {
                            queried.insert(sym);
                        }
                    }
                }
            }
        }
        env_hasher.write(&(queried.len() as u64).to_le_bytes());
        for sym in queried {
            hash_str_lp(&mut env_hasher, sym);
            let summary = match table.get_key_value(sym) {
                Some((k, _)) => whole.usable(k),
                None => whole.usable(&JsName::new(sym.to_owned())),
            };
            env_hasher.write(&[encode_summary_bits(summary)]);
        }
    } else {
        env_hasher.write(&[0]);
    }

    Some((env_hasher.finish(), owned_only_funcs))
}

/// Computes an exhaustive raw-IR partition key valid strictly when every `Ok` item's immutable
/// `Interns` owner matches `fast_interns_pool` via ABA-free `Arc::ptr_eq`.
///
/// - In probe mode (`match_pool = Some(prev_pool)`): returns `None` immediately on the first `Ok`
///   item whose `RetainedInternsOwner` does not match `prev_pool`.
/// - In build mode (`match_pool = None`): builds the deduplicated `fast_interns_pool` in canonical
///   `items` order alongside the `fast_key`.
#[expect(
    clippy::too_many_arguments,
    reason = "computes or probes ABA-free raw-IR fast key for unchanged-partition ABI cache hits"
)]
fn compute_partition_abi_fast_key_with_pool(
    table: &BTreeMap<JsName, LinkItem>,
    items: &[JsName],
    part_funcs: &PreAbiFuncMap,
    env_key: Hash128,
    abi_excluded: &BTreeSet<ItemId>,
    host_str: crate::plan::bstr_abi::HostStrMask<'_>,
    n1_names: &[&str],
    match_pool: Option<&[RetainedInternsOwner]>,
) -> Option<(PartitionAbiKey, Vec<RetainedInternsOwner>)> {
    let mut built_pool: Vec<RetainedInternsOwner> = Vec::new();
    type ResolvedAbiFastItem<'b> = (
        Option<&'b LinkItem>,
        Option<
            &'b Result<
                crate::jir::repr::VerifiedFunc<crate::jir::repr::PreAbi>,
                crate::jir::decline::Decline,
            >,
        >,
        u32,
    );
    let mut resolved: Vec<ResolvedAbiFastItem<'_>> = Vec::with_capacity(items.len());
    for name in items {
        let part_entry = part_funcs.get(name);
        let item = table.get(name);
        if let Some(Ok(_)) = part_entry {
            let item_ref = item?;
            let owner = extract_interns_owner(item_ref)?;
            let idx = if let Some(prev_pool) = match_pool {
                prev_pool
                    .iter()
                    .position(|existing| existing.same_owner(&owner))? as u32
            } else if let Some(pos) = built_pool
                .iter()
                .position(|existing| existing.same_owner(&owner))
            {
                pos as u32
            } else {
                let next = built_pool.len() as u32;
                built_pool.push(owner);
                next
            };
            resolved.push((item, part_entry, idx));
        } else {
            resolved.push((item, part_entry, u32::MAX));
        }
    }

    let hash_range = |range: std::ops::Range<usize>| -> Vec<Hash128> {
        let mut out = Vec::with_capacity(range.len());
        let mut clone_prefix = String::new();
        for idx in range {
            let name = &items[idx];
            let (item, part_entry, pool_idx) = resolved[idx];
            let mut ih = Hasher128::new();
            hash_item_table_meta_and_collisions_resolved(
                &mut ih,
                item,
                name,
                host_str,
                part_entry.is_some(),
                ItemMetaHashMode::FullKey,
                n1_names,
                &mut clone_prefix,
            );
            match part_entry {
                None => ih.write(&[0]),
                Some(Err(decline)) => {
                    ih.write(&[1]);
                    hash_str_lp(&mut ih, decline.code());
                }
                Some(Ok(vf)) => {
                    ih.write(&[2, u8::from(abi_excluded.contains(&vf.item))]);
                    ih.write(&pool_idx.to_le_bytes());
                    hash_func_raw(&mut ih, vf.as_func());
                }
            }
            out.push(ih.finish());
        }
        out
    };

    let n_threads = crate::par::num_threads();
    let item_fast_hashes: Vec<Hash128> = if items.len() >= 128 && n_threads > 1 {
        let n_chunks = (n_threads * 2).min(items.len().div_ceil(64));
        let chunk_size = items.len().div_ceil(n_chunks);
        let ranges: Vec<std::ops::Range<usize>> = (0..items.len())
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(items.len()))
            .collect();
        crate::par::map(&ranges, |range| hash_range(range.clone()))
            .into_iter()
            .flatten()
            .collect()
    } else {
        hash_range(0..items.len())
    };

    let mut full_hasher = Hasher128::new();
    full_hasher.write(b"mires.daemon.part_abi.fast.v1\0");
    full_hasher.write(&env_key.to_bytes());
    for h in &item_fast_hashes {
        full_hasher.write(&h.to_bytes());
    }
    Some((PartitionAbiKey::from_hash(full_hasher.finish()), built_pool))
}

#[expect(
    clippy::too_many_arguments,
    reason = "stage-1 partial canonical hashing fused with raw fast-key hashing in one pass"
)]
fn compute_partition_abi_partials<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    items: &[JsName],
    part_funcs: &PreAbiFuncMap,
    env_key: Hash128,
    owned_only_funcs: bool,
    abi_excluded: &BTreeSet<ItemId>,
    host_str: crate::plan::bstr_abi::HostStrMask<'_>,
    n1_names: &[&str],
) -> Option<PartitionAbiPartials<'a>> {
    let mut fast_pool: Vec<RetainedInternsOwner> = Vec::new();
    let mut fast_pool_ok = owned_only_funcs;
    type ResolvedAbiPartialItem<'b, 'c> = (
        Option<&'b LinkItem>,
        Option<
            &'c Result<
                crate::jir::repr::VerifiedFunc<crate::jir::repr::PreAbi>,
                crate::jir::decline::Decline,
            >,
        >,
        u32,
    );
    let mut resolved: Vec<ResolvedAbiPartialItem<'a, '_>> = Vec::with_capacity(items.len());
    for name in items {
        let part_entry = part_funcs.get(name);
        let item = table.get(name);
        let mut pool_idx = u32::MAX;
        if let Some(Ok(_)) = part_entry {
            let item_ref = item?;
            if fast_pool_ok {
                if let Some(owner) = extract_interns_owner(item_ref) {
                    if let Some(pos) = fast_pool
                        .iter()
                        .position(|existing| existing.same_owner(&owner))
                    {
                        pool_idx = pos as u32;
                    } else {
                        pool_idx = fast_pool.len() as u32;
                        fast_pool.push(owner);
                    }
                } else {
                    fast_pool_ok = false;
                    fast_pool.clear();
                }
            }
        }
        resolved.push((item, part_entry, pool_idx));
    }

    type ChunkPartials<'a> = (
        Vec<AbiPartialItem<'a>>,
        Vec<Hash128>,
        AbiInternsTypeRoots<'a>,
    );

    let hash_range = |range: std::ops::Range<usize>| -> Option<ChunkPartials<'a>> {
        let mut partials: Vec<AbiPartialItem<'a>> = Vec::with_capacity(range.len());
        let mut fast_hashes: Vec<Hash128> = if fast_pool_ok {
            Vec::with_capacity(range.len())
        } else {
            Vec::new()
        };
        let mut roots_by_interns: AbiInternsTypeRoots<'a> = BTreeMap::new();
        let mut item_ty_roots: Vec<TypeId> = Vec::with_capacity(64);
        let mut clone_prefix = String::new();
        for idx in range {
            let name = &items[idx];
            let (item, part_entry, pool_idx) = resolved[idx];
            let mut ih = Hasher128::new();
            hash_item_table_meta_and_collisions_resolved(
                &mut ih,
                item,
                name,
                host_str,
                part_entry.is_some(),
                ItemMetaHashMode::FullKey,
                n1_names,
                &mut clone_prefix,
            );
            let mut fast_ih = fast_pool_ok.then(|| ih.clone());
            let ty_ref = match part_entry {
                None => {
                    ih.write(&[0]);
                    if let Some(fh) = fast_ih.as_mut() {
                        fh.write(&[0]);
                    }
                    None
                }
                Some(Err(decline)) => {
                    ih.write(&[1]);
                    hash_str_lp(&mut ih, decline.code());
                    if let Some(fh) = fast_ih.as_mut() {
                        fh.write(&[1]);
                        hash_str_lp(fh, decline.code());
                    }
                    None
                }
                Some(Ok(vf)) => {
                    let item_ref = item?;
                    let interns = item_ref.jir.interns()?;
                    let excluded = u8::from(abi_excluded.contains(&vf.item));
                    ih.write(&[2, excluded]);
                    item_ty_roots.clear();
                    hash_func_canonical_vec(
                        &mut ih,
                        vf.as_func(),
                        interns,
                        false,
                        &mut item_ty_roots,
                    );
                    if let Some(fh) = fast_ih.as_mut() {
                        fh.write(&[2, excluded]);
                        fh.write(&pool_idx.to_le_bytes());
                        hash_func_raw(fh, vf.as_func());
                    }
                    item_ty_roots.sort_unstable();
                    item_ty_roots.dedup();
                    let ik = InternsKey::of(interns);
                    let tys: Vec<TypeId> = item_ty_roots.clone();
                    let entry = roots_by_interns.entry(ik).or_insert_with(|| {
                        (interns, extract_interns_owner(item_ref), BTreeSet::new())
                    });
                    entry.2.extend(tys.iter().copied());
                    Some((ik, tys))
                }
            };
            partials.push((ih.finish(), ty_ref));
            if let Some(fh) = fast_ih {
                fast_hashes.push(fh.finish());
            }
        }
        Some((partials, fast_hashes, roots_by_interns))
    };

    let n_threads = crate::par::num_threads();
    let (partials, item_fast_hashes, merged_roots): (
        Vec<AbiPartialItem<'a>>,
        Vec<Hash128>,
        AbiInternsTypeRoots<'a>,
    ) = if items.len() >= 128 && n_threads > 1 {
        let n_chunks = (n_threads * 2).min(items.len().div_ceil(64));
        let chunk_size = items.len().div_ceil(n_chunks);
        let ranges: Vec<std::ops::Range<usize>> = (0..items.len())
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(items.len()))
            .collect();
        let chunk_results = crate::par::map(&ranges, |range| hash_range(range.clone()));
        let mut all_partials = Vec::with_capacity(items.len());
        let mut all_fast = if fast_pool_ok {
            Vec::with_capacity(items.len())
        } else {
            Vec::new()
        };
        let mut all_roots: AbiInternsTypeRoots<'a> = BTreeMap::new();
        for chunk in chunk_results {
            let (p, f, r) = chunk?;
            all_partials.extend(p);
            all_fast.extend(f);
            for (ik, (interns, owner, tys)) in r {
                all_roots
                    .entry(ik)
                    .or_insert_with(|| (interns, owner, BTreeSet::new()))
                    .2
                    .extend(tys);
            }
        }
        (all_partials, all_fast, all_roots)
    } else {
        hash_range(0..items.len())?
    };

    let (fast_key, fast_interns_pool) = if fast_pool_ok {
        let mut full_hasher = Hasher128::new();
        full_hasher.write(b"mires.daemon.part_abi.fast.v1\0");
        full_hasher.write(&env_key.to_bytes());
        for h in &item_fast_hashes {
            full_hasher.write(&h.to_bytes());
        }
        (
            Some(PartitionAbiKey::from_hash(full_hasher.finish())),
            fast_pool,
        )
    } else {
        (None, Vec::new())
    };

    Some(PartitionAbiPartials {
        env_key,
        owned_only_funcs,
        partials,
        roots_by_interns: merged_roots,
        fast_key,
        fast_interns_pool,
    })
}

fn finalize_partition_abi_inputs<'a>(
    partials: PartitionAbiPartials<'a>,
    shared_ty_digests: &BTreeMap<InternsKey<'a>, Arc<LookupMap<TypeId, Hash128>>>,
) -> PartitionAbiHashInputs {
    let mut item_hashes: Vec<Hash128> = Vec::with_capacity(partials.partials.len());
    for (base_h, ty_ref) in partials.partials {
        if let Some((ik, tys)) = ty_ref {
            let mut ih = Hasher128::new();
            ih.write(&base_h.to_bytes());
            ih.write(&(tys.len() as u64).to_le_bytes());
            let map = &shared_ty_digests[&ik];
            for ty in tys {
                let ty_h = map
                    .get(&ty)
                    .copied()
                    .expect("invariant: every collected item TypeId was digested");
                ih.write(&ty_h.to_bytes());
            }
            item_hashes.push(ih.finish());
        } else {
            item_hashes.push(base_h);
        }
    }

    let mut full_hasher = Hasher128::new();
    full_hasher.write(&partials.env_key.to_bytes());
    for h in &item_hashes {
        full_hasher.write(&h.to_bytes());
    }
    let full_key = PartitionAbiKey::from_hash(full_hasher.finish());

    PartitionAbiHashInputs {
        full_key,
        env_key: partials.env_key,
        item_hashes,
        owned_only_funcs: partials.owned_only_funcs,
        fast_key: partials.fast_key,
        fast_interns_pool: partials.fast_interns_pool,
    }
}

/// Computes deterministic per-`InternsKey` TypeId Merkle closure digests ONCE across all pending
/// partitions, reusing ABA-free `RetainedInternsOwner` digests from `part_abi_cache` when present.
fn compute_shared_type_digests<'a>(
    merged_roots: AbiInternsTypeRoots<'a>,
    opaque_types: Option<&BTreeSet<TypeId>>,
    opaque_hash: Hash128,
    part_abi_cache: Option<&PartitionAbiMemCache>,
) -> BTreeMap<InternsKey<'a>, Arc<LookupMap<TypeId, Hash128>>> {
    let interns_list: Vec<(
        InternsKey<'a>,
        &'a Interns,
        Option<RetainedInternsOwner>,
        BTreeSet<TypeId>,
    )> = merged_roots
        .into_iter()
        .map(|(ik, (ins, owner, tys))| (ik, ins, owner, tys))
        .collect();

    let compute_one = |&(ik, ins, ref owner, ref tys): &(
        InternsKey<'a>,
        &'a Interns,
        Option<RetainedInternsOwner>,
        BTreeSet<TypeId>,
    )| {
        if let (Some(cache), Some(owner)) = (part_abi_cache, owner.as_ref()) {
            if let Some(cached) = cache.lookup_type_digests(owner, opaque_hash) {
                let missing: BTreeSet<TypeId> = tys
                    .iter()
                    .copied()
                    .filter(|ty| !cached.contains_key(ty))
                    .collect();
                if missing.is_empty() {
                    return (ik, cached);
                }
                let fresh = compute_type_closure_digests_for_interns(ins, &missing, opaque_types);
                let merged = cache.merge_type_digests(owner.clone(), opaque_hash, fresh);
                return (ik, merged);
            }
            let fresh = compute_type_closure_digests_for_interns(ins, tys, opaque_types);
            let stored = cache.merge_type_digests(owner.clone(), opaque_hash, fresh);
            return (ik, stored);
        }
        (
            ik,
            Arc::new(compute_type_closure_digests_for_interns(
                ins,
                tys,
                opaque_types,
            )),
        )
    };

    if interns_list.len() > 1 && crate::par::num_threads() > 1 {
        crate::par::map(&interns_list, compute_one)
            .into_iter()
            .collect()
    } else {
        interns_list.iter().map(compute_one).collect()
    }
}

/// Computes `part_effects` and per-item `LocalEffectsSummary`s for `part_funcs`, reusing cached
/// `LocalEffectsSummary`s for unchanged items whenever a matching `prev` snapshot is available.
fn compute_partition_effects_with_locals(
    table: &BTreeMap<JsName, LinkItem>,
    work: &PartitionWork,
    part_funcs: &PreAbiFuncMap,
    effects_opts: EffectsOptions,
    prev_reuse: Option<(&CachedPartitionAbiSnapshot, &[Hash128])>,
) -> (Summaries, BTreeMap<JsName, LocalEffectsSummary>) {
    let ok_items: Vec<(&JsName, &Func, Option<&Interns>)> = part_funcs
        .iter()
        .filter_map(|(name, res)| {
            let func = res.as_ref().ok()?.as_func();
            let interns = table.get(name).and_then(|item| item.jir.interns());
            Some((name, func, interns))
        })
        .collect();
    let has_declined = part_funcs.len() != ok_items.len();

    let cur_hash_by_name: Option<LookupMap<&str, Hash128>> = prev_reuse.map(|(_, hashes)| {
        let mut map = LookupMap::with_capacity(work.slice.items.len());
        for (name, &h) in work.slice.items.iter().zip(hashes.iter()) {
            map.insert(name.as_str(), h);
        }
        map
    });

    let mut locals_vec: Vec<Option<LocalEffectsSummary>> = vec![None; ok_items.len()];
    let mut to_extract: Vec<usize> = Vec::new();
    if let (Some((prev, _)), Some(cur_hashes)) = (prev_reuse, cur_hash_by_name.as_ref()) {
        for (idx, &(name, _, _)) in ok_items.iter().enumerate() {
            let unchanged = cur_hashes
                .get(name.as_str())
                .is_some_and(|h| prev.item_hashes.get(name) == Some(h));
            if unchanged {
                if let Some(cached_le) = prev
                    .item_facts
                    .get(name)
                    .and_then(|f| f.local_effects.as_ref())
                {
                    locals_vec[idx] = Some(cached_le.clone());
                    continue;
                }
            }
            to_extract.push(idx);
        }
    } else {
        to_extract.extend(0..ok_items.len());
    }

    if to_extract.len() > 64 && crate::par::num_threads() > 1 {
        let extracted = crate::par::map(&to_extract, |&idx| {
            let (_, func, interns) = ok_items[idx];
            extract_local_effects(func, interns, effects_opts)
        });
        for (idx, le) in to_extract.into_iter().zip(extracted) {
            locals_vec[idx] = Some(le);
        }
    } else {
        for idx in to_extract {
            let (_, func, interns) = ok_items[idx];
            locals_vec[idx] = Some(extract_local_effects(func, interns, effects_opts));
        }
    }

    let final_locals: Vec<LocalEffectsSummary> = locals_vec
        .into_iter()
        .map(|slot| slot.expect("invariant: every Ok item received a LocalEffectsSummary"))
        .collect();
    let ordered: Vec<(&JsName, &LocalEffectsSummary)> = ok_items
        .iter()
        .zip(final_locals.iter())
        .map(|(&(name, _, _), local)| (name, local))
        .collect();
    let summaries = compute_from_local_summaries(&ordered, has_declined);
    let locals_map: BTreeMap<JsName, LocalEffectsSummary> = ok_items
        .into_iter()
        .zip(final_locals)
        .map(|((name, _, _), local)| (name.clone(), local))
        .collect();
    (summaries, locals_map)
}

enum IncrementalAbiOutcome {
    Hit {
        plan: Box<AbiPlan>,
        updated_snapshot: Arc<CachedPartitionAbiSnapshot>,
    },
    Miss {
        /// Optional `part_effects` + `locals` already computed during the effects check, reused
        /// by the full re-plan so zero work is wasted.
        precomputed_effects: Option<(Summaries, BTreeMap<JsName, LocalEffectsSummary>)>,
    },
}

/// Hashes `(direct_calls, loop_calls)` of `func` matching `abi_screen::compute_hot_items` so
/// caller-only incremental ABI reuse proves `hot_items` is unchanged across the entire partition.
fn compute_item_hot_calls_hash(func: &Func, interns: &Interns) -> Hash128 {
    let looping = crate::opt::cfg::Cfg::of(func).looping_blocks();
    let mut direct_calls: BTreeSet<&str> = BTreeSet::new();
    let mut loop_calls: BTreeSet<&str> = BTreeSet::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        let in_loop = looping.get(block_id.0 as usize).copied().unwrap_or(false);
        for op in block.all_ops() {
            let link_name = match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => *link_name,
                OpKind::Drop {
                    glue: mires_object::jir::semantic::DropGlue::Direct(target),
                    ..
                } => target.link_name,
                _ => continue,
            };
            if let Some(callee_str) = interns.str(link_name) {
                direct_calls.insert(callee_str);
                if in_loop {
                    loop_calls.insert(callee_str);
                }
            }
        }
    }
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.part_abi_hot.v1\0");
    hasher.write(&(direct_calls.len() as u64).to_le_bytes());
    for s in direct_calls {
        hash_str_lp(&mut hasher, s);
    }
    hasher.write(&(loop_calls.len() as u64).to_le_bytes());
    for s in loop_calls {
        hash_str_lp(&mut hasher, s);
    }
    hasher.finish()
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "verifies O(|changed|) incremental ABI reuse invariants (including caller-only edits) against cached partition snapshot"
)]
fn try_incremental_partition_abi_reuse(
    table: &BTreeMap<JsName, LinkItem>,
    work: &PartitionWork,
    part_funcs: &PreAbiFuncMap,
    env: &ThinLtoLowerEnv<'_>,
    runner: &dyn ThinLtoLowerer,
    cur: &PartitionAbiHashInputs,
    prev: &CachedPartitionAbiSnapshot,
    allow_sentinel: bool,
    allow_by_value_ref: bool,
    op_policy: crate::analysis::reach::InterceptedOpPolicy,
    opaque_types: Option<&BTreeSet<TypeId>>,
    abi_excluded: &BTreeSet<ItemId>,
    host_str: crate::plan::bstr_abi::HostStrMask<'_>,
    effects_opts: EffectsOptions,
    whole_effects: Option<&Summaries>,
    n1_names: &[&str],
) -> IncrementalAbiOutcome {
    if !cur.owned_only_funcs || prev.env_key != cur.env_key {
        crate::daemon::record_daemon_profile_hit("daemon.part_abi_inc_miss.env_key");
        return IncrementalAbiOutcome::Miss {
            precomputed_effects: None,
        };
    }

    let items = &work.slice.items;
    let mut changed_indices: Vec<usize> = Vec::new();
    for (idx, name) in items.iter().enumerate() {
        let Some(&prev_hash) = prev.item_hashes.get(name) else {
            crate::daemon::record_daemon_profile_hit("daemon.part_abi_inc_miss.missing_item");
            return IncrementalAbiOutcome::Miss {
                precomputed_effects: None,
            };
        };
        if prev_hash != cur.item_hashes[idx] {
            changed_indices.push(idx);
            if changed_indices.len() > MAX_INCREMENTAL_ABI_CHANGED {
                crate::daemon::record_daemon_profile_hit(
                    "daemon.part_abi_inc_miss.too_many_changed",
                );
                return IncrementalAbiOutcome::Miss {
                    precomputed_effects: None,
                };
            }
        }
    }

    if changed_indices.is_empty() {
        let (fast_key, fast_interns_pool) = match compute_partition_abi_fast_key_with_pool(
            table,
            items,
            part_funcs,
            cur.env_key,
            abi_excluded,
            host_str,
            n1_names,
            None,
        ) {
            Some((k, pool)) => (Some(k), pool),
            None => (None, Vec::new()),
        };
        let updated_snapshot = Arc::new(CachedPartitionAbiSnapshot {
            env_key: cur.env_key,
            plan: Arc::clone(&prev.plan),
            candidate: Arc::clone(&prev.candidate),
            item_hashes: prev.item_hashes.clone(),
            item_facts: prev.item_facts.clone(),
            planned_or_candidate_names: Arc::clone(&prev.planned_or_candidate_names),
            planned_or_candidate_item_ids: Arc::clone(&prev.planned_or_candidate_item_ids),
            caller_check: Arc::clone(&prev.caller_check),
            fast_interns_pool,
            fast_key,
        });
        return IncrementalAbiOutcome::Hit {
            plan: Box::new((*prev.plan).clone()),
            updated_snapshot,
        };
    }

    // Fast pre-check: reject immediately if any changed item is itself a flattened target, clone
    // source, ABI candidate, `SliceSort*`, `bstr_abi` candidate, or `site_retargeted_caller`, or
    // flipped Ok/Err. Caller-only items calling flattened callees proceed to targeted checks.
    for &idx in &changed_indices {
        let name = &items[idx];
        if prev.planned_or_candidate_names.contains(name) {
            crate::daemon::record_daemon_profile_hit("daemon.part_abi_inc_miss.planned_or_cand");
            return IncrementalAbiOutcome::Miss {
                precomputed_effects: None,
            };
        }
        let Some(prev_fact) = prev.item_facts.get(name) else {
            crate::daemon::record_daemon_profile_hit("daemon.part_abi_inc_miss.is_ok");
            return IncrementalAbiOutcome::Miss {
                precomputed_effects: None,
            };
        };
        let cur_is_ok = part_funcs.get(name).is_some_and(Result::is_ok);
        if prev_fact.is_ok != cur_is_ok {
            crate::daemon::record_daemon_profile_hit("daemon.part_abi_inc_miss.is_ok");
            return IncrementalAbiOutcome::Miss {
                precomputed_effects: None,
            };
        }
    }

    // Build `by_name` lookup for `scan_single_item_abi_facts` on the changed items.
    let mut by_name: LookupMap<&str, ItemId> = LookupMap::with_capacity(items.len());
    for name in items {
        if let Some(Ok(vf)) = part_funcs.get(name) {
            by_name.insert(name.as_str(), vf.item);
        }
    }

    let mut clone_prefix = String::new();
    let mut changed_local_effects: BTreeMap<JsName, Option<LocalEffectsSummary>> = BTreeMap::new();
    let mut changed_zo_ops: BTreeMap<JsName, usize> = BTreeMap::new();
    let mut total_prev_zo_ops = 0usize;
    let mut total_cur_zo_ops = 0usize;
    let mut any_local_effects_changed = false;

    for &idx in &changed_indices {
        let name = &items[idx];
        let prev_fact = &prev.item_facts[name];
        let cur_meta_hash = compute_item_meta_and_sig_hash(
            table,
            part_funcs,
            name,
            allow_sentinel,
            allow_by_value_ref,
            op_policy,
            opaque_types,
            abi_excluded,
            host_str,
            n1_names,
            &mut clone_prefix,
        );
        if cur_meta_hash != prev_fact.meta_and_sig_hash {
            crate::daemon::record_daemon_profile_hit("daemon.part_abi_inc_miss.meta_sig");
            return IncrementalAbiOutcome::Miss {
                precomputed_effects: None,
            };
        }
        if let Some(Ok(vf)) = part_funcs.get(name) {
            let item = table.get(name);
            let Some(interns) = item.and_then(|it| it.jir.interns()) else {
                crate::daemon::record_daemon_profile_hit("daemon.part_abi_inc_miss.no_interns");
                return IncrementalAbiOutcome::Miss {
                    precomputed_effects: None,
                };
            };
            let types = &interns.types;
            let (cur_scan_hash, cur_callees) =
                scan_single_item_abi_facts(name, item, vf.as_func(), Some(interns), &by_name);
            if cur_scan_hash != prev_fact.scan_facts_hash {
                crate::daemon::record_daemon_profile_hit("daemon.part_abi_inc_miss.scan_facts");
                return IncrementalAbiOutcome::Miss {
                    precomputed_effects: None,
                };
            }
            let cur_hot_hash = compute_item_hot_calls_hash(vf.as_func(), interns);
            if cur_hot_hash != prev_fact.hot_calls_hash {
                crate::daemon::record_daemon_profile_hit("daemon.part_abi_inc_miss.hot_calls");
                return IncrementalAbiOutcome::Miss {
                    precomputed_effects: None,
                };
            }
            let cur_zo_ops = func_zero_offset_op_count(vf.as_func());
            total_prev_zo_ops = total_prev_zo_ops.saturating_add(prev_fact.zero_offset_ops);
            total_cur_zo_ops = total_cur_zo_ops.saturating_add(cur_zo_ops);
            changed_zo_ops.insert(name.clone(), cur_zo_ops);

            // If this caller invokes any planned/candidate item, verify bstr_abi, flat-result
            // caller uses, MutRef TypeTable agreement, and zero-offset GFP/mixed-clone invariants.
            if cur_callees
                .iter()
                .any(|id| prev.planned_or_candidate_item_ids.contains(id))
            {
                if cur_callees
                    .iter()
                    .any(|id| prev.caller_check.bstr_candidate_item_ids.contains(id))
                {
                    crate::daemon::record_daemon_profile_hit(
                        "daemon.part_abi_inc_miss.bstr_callee",
                    );
                    return IncrementalAbiOutcome::Miss {
                        precomputed_effects: None,
                    };
                }
                let cur_caller_profile = compute_single_caller_result_profile_hash(
                    table,
                    item,
                    vf.as_func(),
                    interns,
                    allow_sentinel,
                    opaque_types,
                    &cur_callees,
                    &prev.caller_check,
                );
                if cur_caller_profile != prev_fact.caller_result_hash {
                    crate::daemon::record_daemon_profile_hit(
                        "daemon.part_abi_inc_miss.caller_profile",
                    );
                    return IncrementalAbiOutcome::Miss {
                        precomputed_effects: None,
                    };
                }
            }
            if let Some(zo_state) = prev.caller_check.zero_offset_state.as_ref() {
                if !verify_caller_zero_offset_unchanged(
                    zo_state,
                    name,
                    vf.as_func(),
                    types,
                    prev_fact.zero_offset_ops,
                    cur_zo_ops,
                ) {
                    crate::daemon::record_daemon_profile_hit(
                        "daemon.part_abi_inc_miss.zero_offset",
                    );
                    return IncrementalAbiOutcome::Miss {
                        precomputed_effects: None,
                    };
                }
            }

            let cur_le = extract_local_effects(vf.as_func(), Some(interns), effects_opts);
            if prev_fact.local_effects.as_ref() != Some(&cur_le) {
                any_local_effects_changed = true;
            }
            changed_local_effects.insert(name.clone(), Some(cur_le));
        } else {
            changed_local_effects.insert(name.clone(), None);
        }
    }

    // Also verify aggregate `mixed_budget_ops` across ALL changed items together when multiple
    // callers are edited in one batch.
    if changed_indices.len() > 1 {
        if let Some(zo_state) = prev.caller_check.zero_offset_state.as_ref() {
            if let Some((prev_total, prev_max)) = zo_state.mixed_budget_ops {
                let new_total = prev_total
                    .saturating_sub(total_prev_zo_ops)
                    .saturating_add(total_cur_zo_ops);
                let new_max = (new_total / 16).clamp(320, 4_096);
                if new_max != prev_max {
                    crate::daemon::record_daemon_profile_hit(
                        "daemon.part_abi_inc_miss.zero_offset_budget",
                    );
                    return IncrementalAbiOutcome::Miss {
                        precomputed_effects: None,
                    };
                }
            }
        }
    }

    let mut precomputed_effects: Option<(Summaries, BTreeMap<JsName, LocalEffectsSummary>)> = None;
    if whole_effects.is_none() && any_local_effects_changed {
        // Re-solve partition effects incrementally (~0.2 ms) using cached `LocalEffectsSummary`s
        // for all unchanged items and verify every item's summary matches `prev`.
        let mut ordered_locals: Vec<(&JsName, &LocalEffectsSummary)> =
            Vec::with_capacity(part_funcs.len());
        let mut ok_count = 0usize;
        for (name, res) in part_funcs {
            if res.is_err() {
                continue;
            }
            ok_count += 1;
            let le = if let Some(updated) = changed_local_effects.get(name) {
                updated.as_ref()
            } else {
                prev.item_facts
                    .get(name)
                    .and_then(|f| f.local_effects.as_ref())
            };
            let Some(le) = le else {
                crate::daemon::record_daemon_profile_hit("daemon.part_abi_inc_miss.effects");
                return IncrementalAbiOutcome::Miss {
                    precomputed_effects: None,
                };
            };
            ordered_locals.push((name, le));
        }
        let has_declined = part_funcs.len() != ok_count;
        let part_effects = compute_from_local_summaries(&ordered_locals, has_declined);
        let all_summaries_match = items.iter().all(|name| {
            let cur_bits = encode_summary_bits(part_effects.usable(name));
            prev.item_facts
                .get(name)
                .is_some_and(|f| f.summary_bits == cur_bits)
        });
        let locals_map: BTreeMap<JsName, LocalEffectsSummary> = ordered_locals
            .into_iter()
            .map(|(n, le)| (n.clone(), le.clone()))
            .collect();
        if !all_summaries_match {
            crate::daemon::record_daemon_profile_hit("daemon.part_abi_inc_miss.effects");
            return IncrementalAbiOutcome::Miss {
                precomputed_effects: Some((part_effects, locals_map)),
            };
        }
        precomputed_effects = Some((part_effects, locals_map));
    }

    // If any edited caller-only function is touched by one or more economic groups of
    // `prev.candidate`, re-screen ONLY those affected economic groups against the new bodies and
    // verify every affected item's selection status and rejection `AbiReason` are unchanged.
    if !prev.candidate.is_empty() {
        let changed_names: BTreeSet<&JsName> =
            changed_indices.iter().map(|&idx| &items[idx]).collect();
        let any_touched_by_candidate = changed_names
            .iter()
            .any(|w| prev.candidate.touches(w) || !prev.candidate.call_retargets(w).is_empty());
        if any_touched_by_candidate {
            let groups = prev.candidate.economic_groups();
            let mut included_groups = vec![false; groups.len()];
            let mut affected_items: BTreeSet<ItemId> = BTreeSet::new();
            for (g_idx, group) in groups.iter().enumerate() {
                let group_touched = group.iter().any(|&item| {
                    prev.candidate
                        .item_callers(item)
                        .is_some_and(|cs| changed_names.iter().any(|w| cs.contains(*w)))
                        || changed_names
                            .iter()
                            .any(|w| prev.candidate.call_retargets(w).contains_key(&item))
                });
                if group_touched {
                    included_groups[g_idx] = true;
                    affected_items.extend(group);
                }
            }
            // Close `affected_items` under shared `source_name` across groups so multi-clone
            // sources evaluate `with_economic_selection` over the exact same `by_source` set.
            if !affected_items.is_empty() {
                let mut affected_sources: BTreeSet<&JsName> = affected_items
                    .iter()
                    .filter_map(|&item| prev.candidate.source_name(item))
                    .collect();
                loop {
                    let mut grew = false;
                    for (g_idx, group) in groups.iter().enumerate() {
                        if included_groups[g_idx] {
                            continue;
                        }
                        if group.iter().any(|&item| {
                            prev.candidate
                                .source_name(item)
                                .is_some_and(|src| affected_sources.contains(src))
                        }) {
                            included_groups[g_idx] = true;
                            for &item in group {
                                affected_items.insert(item);
                                if let Some(src) = prev.candidate.source_name(item) {
                                    affected_sources.insert(src);
                                }
                            }
                            grew = true;
                        }
                    }
                    if !grew {
                        break;
                    }
                }
            }
            if !affected_items.is_empty() {
                let affected_subplan = prev.candidate.subset_with_decisions(&affected_items);
                let rescreened =
                    runner.screen_partition_abi(table, part_funcs, env, &affected_subplan);
                let verdicts_match = affected_items.iter().all(|&item| {
                    let prev_sel = prev.plan.call_signature(item).is_some();
                    let cur_sel = rescreened.call_signature(item).is_some();
                    if prev_sel != cur_sel {
                        return false;
                    }
                    if let Some(src) = prev.candidate.source_name(item) {
                        if rescreened.decision(src) != prev.plan.decision(src) {
                            return false;
                        }
                    }
                    true
                });
                if !verdicts_match {
                    crate::daemon::record_daemon_profile_hit("daemon.part_abi_inc_miss.screen");
                    return IncrementalAbiOutcome::Miss {
                        precomputed_effects,
                    };
                }
            }
        }
    }

    // 100% bit-exact incremental ABI hit: clone O(1) `Arc` snapshot maps and update only `changed`.
    let mut new_item_hashes = prev.item_hashes.clone();
    let mut new_item_facts = prev.item_facts.clone();
    for &idx in &changed_indices {
        let name = &items[idx];
        new_item_hashes.insert(name.clone(), cur.item_hashes[idx]);
        if let Some(fact_arc) = new_item_facts.get_mut(name) {
            let updated_le = changed_local_effects.remove(name);
            let updated_ops = changed_zo_ops.remove(name);
            if updated_le.is_some() || updated_ops.is_some() {
                let mut fact = (**fact_arc).clone();
                if let Some(le) = updated_le {
                    fact.local_effects = le;
                }
                if let Some(ops) = updated_ops {
                    fact.zero_offset_ops = ops;
                }
                *fact_arc = Arc::new(fact);
            }
        }
    }
    let updated_caller_check = if total_cur_zo_ops != total_prev_zo_ops {
        if let Some(zo) = prev.caller_check.zero_offset_state.as_ref() {
            if let Some((prev_total, prev_max)) = zo.mixed_budget_ops {
                let mut next = (*prev.caller_check).clone();
                if let Some(next_zo) = next.zero_offset_state.as_mut() {
                    let new_total = prev_total
                        .saturating_sub(total_prev_zo_ops)
                        .saturating_add(total_cur_zo_ops);
                    next_zo.mixed_budget_ops = Some((new_total, prev_max));
                }
                Arc::new(next)
            } else {
                Arc::clone(&prev.caller_check)
            }
        } else {
            Arc::clone(&prev.caller_check)
        }
    } else {
        Arc::clone(&prev.caller_check)
    };
    let updated_snapshot = Arc::new(CachedPartitionAbiSnapshot {
        env_key: cur.env_key,
        plan: Arc::clone(&prev.plan),
        candidate: Arc::clone(&prev.candidate),
        item_hashes: new_item_hashes,
        item_facts: new_item_facts,
        planned_or_candidate_names: Arc::clone(&prev.planned_or_candidate_names),
        planned_or_candidate_item_ids: Arc::clone(&prev.planned_or_candidate_item_ids),
        caller_check: updated_caller_check,
        fast_interns_pool: cur.fast_interns_pool.clone(),
        fast_key: cur.fast_key,
    });
    IncrementalAbiOutcome::Hit {
        plan: Box::new((*prev.plan).clone()),
        updated_snapshot,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "builds a complete incremental ABI snapshot after a cold miss"
)]
fn build_partition_abi_snapshot(
    table: &BTreeMap<JsName, LinkItem>,
    work: &PartitionWork,
    part_funcs: &PreAbiFuncMap,
    cur: &PartitionAbiHashInputs,
    candidate: AbiPlan,
    screened: &AbiPlan,
    mut meta: crate::plan::abi_flat::PartitionAbiPlanMeta,
    part_effects: &Summaries,
    mut local_effects: BTreeMap<JsName, LocalEffectsSummary>,
    allow_sentinel: bool,
    allow_by_value_ref: bool,
    op_policy: crate::analysis::reach::InterceptedOpPolicy,
    opaque_types: Option<&BTreeSet<TypeId>>,
    abi_excluded: &BTreeSet<ItemId>,
    host_str: crate::plan::bstr_abi::HostStrMask<'_>,
    n1_names: &[&str],
) -> CachedPartitionAbiSnapshot {
    let items = &work.slice.items;
    let compute_per_item =
        |name: &JsName, clone_prefix: &mut String| -> (Hash128, Hash128, usize) {
            let meta_h = compute_item_meta_and_sig_hash(
                table,
                part_funcs,
                name,
                allow_sentinel,
                allow_by_value_ref,
                op_policy,
                opaque_types,
                abi_excluded,
                host_str,
                n1_names,
                clone_prefix,
            );
            let (hot_h, zo_ops) = match (
                part_funcs.get(name),
                table.get(name).and_then(|it| it.jir.interns()),
            ) {
                (Some(Ok(vf)), Some(interns)) => (
                    compute_item_hot_calls_hash(vf.as_func(), interns),
                    func_zero_offset_op_count(vf.as_func()),
                ),
                _ => (Hash128::default(), 0),
            };
            (meta_h, hot_h, zo_ops)
        };
    let per_item_meta: Vec<(Hash128, Hash128, usize)> =
        if items.len() >= 64 && crate::par::num_threads() > 1 {
            let n_chunks = (crate::par::num_threads() * 2).min(items.len().div_ceil(32));
            let chunk_size = items.len().div_ceil(n_chunks);
            let ranges: Vec<std::ops::Range<usize>> = (0..items.len())
                .step_by(chunk_size)
                .map(|start| start..(start + chunk_size).min(items.len()))
                .collect();
            crate::par::map(&ranges, |range| {
                let mut clone_prefix = String::new();
                items[range.clone()]
                    .iter()
                    .map(|name| compute_per_item(name, &mut clone_prefix))
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect()
        } else {
            let mut clone_prefix = String::new();
            items
                .iter()
                .map(|name| compute_per_item(name, &mut clone_prefix))
                .collect()
        };

    let mut item_hashes: BTreeMap<JsName, Hash128> = BTreeMap::new();
    let mut item_facts: BTreeMap<JsName, Arc<ItemAbiSnapshotFacts>> = BTreeMap::new();
    let mut scan_facts = meta.item_scan_facts;
    for (idx, name) in items.iter().enumerate() {
        item_hashes.insert(name.clone(), cur.item_hashes[idx]);
        let (scan_facts_hash, direct_callee_ids) = scan_facts
            .remove(name)
            .unwrap_or((Hash128::default(), Vec::new()));
        let is_ok = part_funcs.get(name).is_some_and(Result::is_ok);
        let (meta_and_sig_hash, hot_calls_hash, zero_offset_ops) = per_item_meta[idx];
        item_facts.insert(
            name.clone(),
            Arc::new(ItemAbiSnapshotFacts {
                meta_and_sig_hash,
                scan_facts_hash,
                hot_calls_hash,
                zero_offset_ops,
                caller_result_hash: meta.caller_result_hashes.remove(name),
                direct_callee_ids,
                summary_bits: encode_summary_bits(part_effects.usable(name)),
                local_effects: local_effects.remove(name),
                is_ok,
            }),
        );
    }

    CachedPartitionAbiSnapshot {
        env_key: cur.env_key,
        plan: Arc::new(screened.clone()),
        candidate: Arc::new(candidate),
        item_hashes,
        item_facts,
        planned_or_candidate_names: Arc::new(meta.planned_or_candidate_names),
        planned_or_candidate_item_ids: Arc::new(meta.planned_or_candidate_item_ids),
        caller_check: Arc::new(meta.caller_check),
        fast_interns_pool: cur.fast_interns_pool.clone(),
        fast_key: cur.fast_key,
    }
}

struct PendingAbiPartials<'a> {
    pos: usize,
    local_excluded: Option<BTreeSet<ItemId>>,
    prev_snapshot: Option<Arc<CachedPartitionAbiSnapshot>>,
    partials: Option<PartitionAbiPartials<'a>>,
}

struct FinalizedAbiSlot {
    pos: usize,
    local_excluded: Option<BTreeSet<ItemId>>,
    prev_snapshot: Option<Arc<CachedPartitionAbiSnapshot>>,
    hash_inputs: Option<PartitionAbiHashInputs>,
}

struct PendingAbiRunCtx<'a> {
    plan_ctx: &'a PartitionAbiPlanCtx<'a>,
    part_pre_abi: &'a [PartitionPreAbi],
    runner: &'a dyn ThinLtoLowerer,
    allow_sentinel: bool,
    optimized: bool,
    op_policy: crate::analysis::reach::InterceptedOpPolicy,
    effects_opts: EffectsOptions,
    whole_effects: Option<&'a Summaries>,
    opaque_types: Option<&'a BTreeSet<TypeId>>,
    n1_names: &'a [&'a str],
}

fn run_pending_partition_abi(
    run_ctx: &PendingAbiRunCtx<'_>,
    slot: &FinalizedAbiSlot,
) -> (usize, AbiPlan) {
    let pos = slot.pos;
    let plan_ctx = run_ctx.plan_ctx;
    let entry = &run_ctx.part_pre_abi[pos];
    let part_funcs = &entry.funcs;
    let work = &plan_ctx.partitions[entry.part_idx];
    let abi_excluded = slot
        .local_excluded
        .as_ref()
        .unwrap_or(plan_ctx.base_abi_excluded);

    if let (Some(cache), Some(inputs)) = (plan_ctx.part_abi_cache, slot.hash_inputs.as_ref()) {
        if let Some(cached) = cache.get(inputs.full_key) {
            let _prof = crate::profile::scope("abi_flat.hit_restore");
            return (pos, (*cached).clone());
        }
    }

    let mut precomputed_effects: Option<(Summaries, BTreeMap<JsName, LocalEffectsSummary>)> = None;
    if let (Some(cache), Some(inputs), Some(prev)) = (
        plan_ctx.part_abi_cache,
        slot.hash_inputs.as_ref(),
        slot.prev_snapshot.as_deref(),
    ) {
        let outcome = {
            let _prof = crate::profile::scope("abi_flat.inc_run");
            try_incremental_partition_abi_reuse(
                plan_ctx.table,
                work,
                part_funcs,
                plan_ctx.env,
                run_ctx.runner,
                inputs,
                prev,
                run_ctx.allow_sentinel,
                run_ctx.optimized,
                run_ctx.op_policy,
                run_ctx.opaque_types,
                abi_excluded,
                plan_ctx.host_str,
                run_ctx.effects_opts,
                run_ctx.whole_effects,
                run_ctx.n1_names,
            )
        };
        match outcome {
            IncrementalAbiOutcome::Hit {
                plan: reused_plan,
                updated_snapshot,
            } => {
                cache.record_incremental_hit();
                cache.insert_with_snapshot(
                    work.slice.partition.clone(),
                    inputs.full_key,
                    updated_snapshot,
                );
                return (pos, *reused_plan);
            }
            IncrementalAbiOutcome::Miss {
                precomputed_effects: effects_opt,
            } => {
                precomputed_effects = effects_opt;
            }
        }
    }

    let (owned_effects, local_effects, candidate, plan_meta, screened) = {
        let _prof = crate::profile::scope("abi_flat.full_plan");
        let part_owned: BTreeSet<JsName> = work.slice.items.iter().cloned().collect();
        let (owned_effects, local_effects) = if run_ctx.whole_effects.is_some() {
            (None, BTreeMap::new())
        } else {
            let (pe, le) = match precomputed_effects {
                Some(pair) => pair,
                None => {
                    let prev_reuse = slot
                        .prev_snapshot
                        .as_deref()
                        .zip(slot.hash_inputs.as_ref())
                        .filter(|(prev, inputs)| prev.env_key == inputs.env_key)
                        .map(|(prev, inputs)| (prev, inputs.item_hashes.as_slice()));
                    compute_partition_effects_with_locals(
                        plan_ctx.table,
                        work,
                        part_funcs,
                        run_ctx.effects_opts,
                        prev_reuse,
                    )
                }
            };
            (Some(pe), le)
        };
        let active_effects = run_ctx
            .whole_effects
            .or(owned_effects.as_ref())
            .expect("invariant: whole or partition-local effects present");

        let plan_input = AbiPlan::input(
            plan_ctx.table,
            part_funcs,
            plan_ctx.env.opts,
            abi_excluded,
            run_ctx.op_policy,
        )
        .with_opaque_types(run_ctx.opaque_types)
        .with_precomputed_effects(Some(active_effects))
        .with_host_str(plan_ctx.host_str);
        let plan_scope = AbiPlan::partition_scope(
            &part_owned,
            &work.slice.local_only_callees,
            &plan_ctx.plan.spill_prefix,
            &plan_ctx.plan.sentinel_err,
        );

        let (candidate, plan_meta) = if slot.hash_inputs.is_some() {
            let mut meta = AbiPlan::plan_partition_local_with_meta(plan_input, plan_scope);
            let candidate = std::mem::take(&mut meta.candidate);
            (candidate, Some(meta))
        } else {
            (AbiPlan::plan_partition_local(plan_input, plan_scope), None)
        };
        let screened = if candidate.is_empty() {
            candidate.clone()
        } else {
            run_ctx.runner.screen_partition_abi(
                plan_ctx.table,
                part_funcs,
                plan_ctx.env,
                &candidate,
            )
        };
        (owned_effects, local_effects, candidate, plan_meta, screened)
    };
    if let (Some(cache), Some(inputs)) = (plan_ctx.part_abi_cache, slot.hash_inputs.as_ref()) {
        let _prof = crate::profile::scope("abi_flat.cache_build");
        if let Some(meta) = plan_meta {
            let active_effects = run_ctx
                .whole_effects
                .or(owned_effects.as_ref())
                .expect("invariant: whole or partition-local effects present");
            let snapshot = build_partition_abi_snapshot(
                plan_ctx.table,
                work,
                part_funcs,
                inputs,
                candidate,
                &screened,
                meta,
                active_effects,
                local_effects,
                run_ctx.allow_sentinel,
                run_ctx.optimized,
                run_ctx.op_policy,
                run_ctx.opaque_types,
                abi_excluded,
                plan_ctx.host_str,
                run_ctx.n1_names,
            );
            cache.insert_with_snapshot(
                work.slice.partition.clone(),
                inputs.full_key,
                Arc::new(snapshot),
            );
        } else {
            cache.insert(inputs.full_key, Arc::new(screened.clone()));
        }
    }
    (pos, screened)
}

fn is_plain_scalar_abi_ty(ty: TypeId, interns: &Interns) -> bool {
    let Some(desc) = interns.types.get(ty) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Bool | TypeKind::Char | TypeKind::Float(_) | TypeKind::Never => true,
        TypeKind::Integer { width, .. } => {
            matches!(width, IntWidth::W8 | IntWidth::W16 | IntWidth::W32)
        }
        TypeKind::Tuple(elems) => elems.is_empty(),
        _ => false,
    }
}

/// Conservative check for whether a function signature has any non-scalar parameter, return, or
/// spread ABI that `abi_flat` could flatten across a partition boundary.
fn func_may_benefit_from_abi_flat(func: &Func, interns: Option<&Interns>) -> bool {
    let Some(interns) = interns else {
        return true;
    };
    if func.sig.abi.spread.is_some() {
        return true;
    }
    if !is_plain_scalar_abi_ty(func.sig.result, interns) {
        return true;
    }
    func.sig
        .arguments
        .iter()
        .any(|&arg_ty| !is_plain_scalar_abi_ty(arg_ty, interns))
}

/// Returns true iff at least one item in some miss partition directly references a decoded
/// ABI-flattenable function owned by a different miss partition.
///
/// When false, whole-program `abi_flat` is mathematically identical to per-partition `abi_flat`,
/// letting self-contained multi-crate links keep full [`PartitionAbiMemCache`] warm/incremental
/// hits while cross-partition aggregate/ref call graphs run whole-program cross-partition
/// flattening.
fn has_cross_partition_abi_flattenable_edge(
    table: &BTreeMap<JsName, LinkItem>,
    partitions: &IndexVec<PartIdx, PartitionWork>,
    part_pre_abi: &[PartitionPreAbi],
) -> bool {
    if part_pre_abi.len() < 2 {
        return false;
    }
    let mut callee_owner: LookupMap<&str, usize> = LookupMap::default();
    for (pos, entry) in part_pre_abi.iter().enumerate() {
        for (name, res) in &entry.funcs {
            if let Ok(vf) = res {
                let interns = table.get(name).and_then(|item| item.jir.interns());
                if func_may_benefit_from_abi_flat(vf.as_func(), interns) {
                    callee_owner.insert(name.as_str(), pos);
                }
            }
        }
    }
    if callee_owner.is_empty() {
        return false;
    }
    for (pos, entry) in part_pre_abi.iter().enumerate() {
        let work = &partitions[entry.part_idx];
        for item_name in &work.slice.items {
            let Some(item) = table.get(item_name) else {
                continue;
            };
            for dep in &item.refs {
                if callee_owner
                    .get(dep.as_str())
                    .is_some_and(|&owner_pos| owner_pos != pos)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Result of Phase B2 ABI planning across miss partitions: either disjoint per-partition
/// plans (incremental / single-partition mode) or one whole-program cross-partition plan
/// under all-or-nothing `WholeProgramB1`.
pub(super) enum PlannedMissAbis {
    PerPartition(Vec<AbiPlan>),
    WholeProgram(Box<AbiPlan>),
}

#[expect(
    clippy::too_many_lines,
    reason = "orchestrates parallel partition ABI planning, whole-program cross-partition ABI planning under WholeProgramB1, cache lookup, effect hashing, and screening"
)]
pub(super) fn plan_and_screen_miss_partitions(
    ctx: &PartitionAbiPlanCtx<'_>,
    part_pre_abi: &[PartitionPreAbi],
    runner: &dyn ThinLtoLowerer,
) -> PlannedMissAbis {
    let PartitionAbiPlanCtx {
        table,
        live,
        partitions,
        plan,
        env,
        has_custom_allocator,
        base_abi_excluded,
        committed_native_types,
        part_array_params,
        host_str,
        part_abi_cache,
        opts_digest,
    } = *ctx;
    let is_chunked = crate::link::is_chunked(env.opts, table);
    let optimized = env.opts.is_optimized();
    let allow_sentinel = optimized && !is_chunked;
    let op_policy = crate::analysis::reach::InterceptedOpPolicy::from_heap(env.heap, env.fat_str);
    let encode_utf16_abi_opaque = !env.heap.utf16_str_enabled()
        && !env.fat_str
        && (env.heap.native_string_enabled()
            || !matches!(host_str, crate::plan::bstr_abi::HostStrMask::None));
    let effects_opts = EffectsOptions {
        has_custom_allocator,
        has_unwinding_panic: plan.track_panic_unwind(),
    };
    let n1_names: Vec<&str> = if part_abi_cache.is_some() {
        table
            .keys()
            .map(JsName::as_str)
            .filter(|k| k.contains("$n1"))
            .collect()
    } else {
        Vec::new()
    };
    let opaque_types: Option<BTreeSet<TypeId>> = if committed_native_types.is_empty()
        && plan.pod_flat.is_empty()
        && env.flat_i64_array.is_empty()
        && env.flat_fields.is_empty()
        && env.heap.split_i64_fields().is_empty()
        && !env.heap.utf16_str_enabled()
        && !encode_utf16_abi_opaque
    {
        None
    } else {
        let mut set = committed_native_types.clone();
        set.extend(plan.pod_flat.types());
        set.extend(env.flat_i64_array.types());
        set.extend(env.flat_fields.types());
        set.extend(env.heap.split_i64_fields().iter().map(|&(ty, _)| ty));
        if env.heap.utf16_str_enabled() {
            crate::analysis::utf16_str::collect_abi_opaque_types(
                live.iter().filter_map(|name| table.get(name)),
                &mut set,
            );
        } else if encode_utf16_abi_opaque {
            crate::analysis::utf16_str::collect_encode_utf16_abi_opaque_types(
                live.iter().filter_map(|name| table.get(name)),
                &mut set,
            );
        }
        Some(set)
    };

    let str_join_excluded: BTreeSet<ItemId> = if env.heap.native_string_enabled() && !env.fat_str {
        let mut set = BTreeSet::new();
        crate::analysis::host_str_region::collect_str_join_abi_excluded_ids(
            live.iter().filter_map(|name| table.get(name)),
            &mut set,
        );
        set
    } else {
        BTreeSet::new()
    };

    // Under all-or-nothing WholeProgramB1 (where every offered partition is present and every
    // partition cache key hashes `program_b1_key`), compute one shared cross-partition
    // `EffectsSummaries` over all `part_pre_abi` funcs so cross-partition read-only callees
    // (e.g. sort comparators calling into another crate/module partition) preserve `Purity::Read`.
    // Outside WholeProgramB1 (incremental / PartitionOnly), compute strictly partition-local
    // effects so cached partition outputs never depend on which sibling partitions missed.
    let whole_effects = compute_whole_program_miss_effects(
        table,
        partitions,
        plan.b1_plan.is_whole_program(),
        plan.track_panic_unwind(),
        part_pre_abi,
        has_custom_allocator,
    );

    // Under multi-partition all-or-nothing `WholeProgramB1` (every offered partition present,
    // zero hit partitions spliced, every `.part` cache entry keyed atomically on
    // `(program_b1_key, b1_state_digest)`), run one whole-program cross-partition `AbiPlan`
    // whenever any cross-partition call targets an ABI-flattenable function so hot cross-partition
    // callees retain flat ABI clones and in-place flattening parity with monolithic builds.
    // Self-contained partitions (or scalar-only cross-crate calls) stay on the per-partition
    // `PartitionAbiMemCache` path.
    if whole_effects.is_some()
        && part_pre_abi.len() > 1
        && has_cross_partition_abi_flattenable_edge(table, partitions, part_pre_abi)
    {
        let mut all_owned: BTreeSet<JsName> = BTreeSet::new();
        let mut all_offered: BTreeSet<JsName> = BTreeSet::new();
        let mut all_func_refs: BTreeMap<JsName, Result<&Func, crate::jir::decline::Decline>> =
            BTreeMap::new();
        let mut all_excluded: BTreeSet<ItemId> = base_abi_excluded.clone();
        all_excluded.extend(str_join_excluded.iter().copied());
        let mut any_ok = false;

        for (pos, entry) in part_pre_abi.iter().enumerate() {
            let work = &partitions[entry.part_idx];
            all_owned.extend(work.slice.items.iter().cloned());
            all_offered.extend(work.offered_items.iter().cloned());
            if let Some((_, windowed)) = part_array_params.get(pos) {
                for name in windowed.keys() {
                    if let Some(Ok(func)) = entry.funcs.get(name) {
                        all_excluded.insert(func.item);
                    }
                }
            }
            for (name, res) in &entry.funcs {
                match res {
                    Ok(vf) => {
                        any_ok = true;
                        all_func_refs.insert(name.clone(), Ok(vf.as_func()));
                    }
                    Err(d) => {
                        all_func_refs.insert(name.clone(), Err(d.clone()));
                    }
                }
            }
        }
        if !any_ok {
            return PlannedMissAbis::WholeProgram(Box::default());
        }

        let extra_roots: BTreeSet<&str> = env.opts.roots().iter().map(String::as_str).collect();
        let mut externally_referenced: BTreeSet<&str> = BTreeSet::new();
        for name in live {
            if all_owned.contains(name) {
                continue;
            }
            if let Some(item) = table.get(name) {
                for dep in &item.refs {
                    externally_referenced.insert(dep.as_str());
                }
            }
        }
        let mut all_local_only: BTreeSet<JsName> = BTreeSet::new();
        if !plan.any_missing_summary() {
            for name in &all_offered {
                if let Some(item) = table.get(name) {
                    if item.kind == ItemKind::Fn
                        && item.linkage.is_internal()
                        && item.synthesized.is_none()
                        && !extra_roots.contains(name.as_str())
                        && !externally_referenced.contains(name.as_str())
                        && all_func_refs.get(name).is_some_and(Result::is_ok)
                    {
                        all_local_only.insert(name.clone());
                    }
                }
            }
        }

        let plan_input = AbiPlan::input(table, &all_func_refs, env.opts, &all_excluded, op_policy)
            .with_opaque_types(opaque_types.as_ref())
            .with_precomputed_effects(whole_effects.as_ref())
            .with_host_str(host_str);
        let plan_scope = AbiPlan::partition_scope(
            &all_owned,
            &all_local_only,
            &plan.spill_prefix,
            &plan.sentinel_err,
        );
        let candidate = AbiPlan::plan_partition_local(plan_input, plan_scope);
        let screened = if candidate.is_empty() {
            candidate
        } else {
            let mut all_verified: PreAbiFuncMap = BTreeMap::new();
            for entry in part_pre_abi {
                for (name, res) in &entry.funcs {
                    all_verified.insert(name.clone(), res.clone());
                }
            }
            runner.screen_partition_abi(table, &all_verified, env, &candidate)
        };
        return PlannedMissAbis::WholeProgram(Box::new(screened));
    }

    let opaque_hash = hash_opaque_types_key(opaque_types.as_ref());

    enum PrepSlot<'a> {
        Resolved(AbiPlan),
        Pending(PendingAbiPartials<'a>),
    }

    // Step 1: Parallel unchanged-partition fast-path probe (`Arc::ptr_eq` + raw IR hash) and
    // stage-1 canonical partial hashing for remaining partitions.
    let prepare_one = |pos: usize| -> PrepSlot<'_> {
        let entry = &part_pre_abi[pos];
        let part_funcs = &entry.funcs;
        if !part_funcs.values().any(Result::is_ok) {
            return PrepSlot::Resolved(AbiPlan::default());
        }
        let work = &partitions[entry.part_idx];
        let part_windowed = part_array_params.get(pos).map(|(_, w)| w);
        let has_extra_excluded =
            !str_join_excluded.is_empty() || part_windowed.is_some_and(|w| !w.is_empty());
        let local_excluded: Option<BTreeSet<ItemId>> = has_extra_excluded.then(|| {
            let mut set = base_abi_excluded.clone();
            set.extend(str_join_excluded.iter().copied());
            if let Some(w) = part_windowed {
                for name in w.keys() {
                    if let Some(Ok(func)) = part_funcs.get(name) {
                        set.insert(func.item);
                    }
                }
            }
            set
        });
        let abi_excluded = local_excluded.as_ref().unwrap_or(base_abi_excluded);

        let Some(cache) = part_abi_cache else {
            return PrepSlot::Pending(PendingAbiPartials {
                pos,
                local_excluded,
                prev_snapshot: None,
                partials: None,
            });
        };

        let _prof = crate::profile::scope("abi_flat.keys");
        let prev_snapshot = cache.get_latest_for_partition(&work.slice.partition);
        let Some((env_key, owned_only_funcs)) = compute_partition_abi_env_key(
            table,
            work,
            part_funcs,
            plan,
            opts_digest,
            is_chunked,
            optimized,
            has_custom_allocator,
            op_policy,
            opaque_types.as_ref(),
            whole_effects.as_ref(),
        ) else {
            return PrepSlot::Pending(PendingAbiPartials {
                pos,
                local_excluded,
                prev_snapshot,
                partials: None,
            });
        };

        // O(1)-owner unchanged-partition fast path: when `env_key` matches `prev` and every `Ok`
        // item's `RetainedInternsOwner` matches `prev.fast_interns_pool` via ABA-free
        // `Arc::ptr_eq`, verify raw IR hash directly without `hash_func_canonical` or Tarjan SCC
        // type-closure hashing.
        if owned_only_funcs {
            if let Some(prev) = prev_snapshot.as_deref() {
                if prev.env_key == env_key {
                    if let Some(prev_fast_key) = prev.fast_key {
                        let fast_hit = compute_partition_abi_fast_key_with_pool(
                            table,
                            &work.slice.items,
                            part_funcs,
                            env_key,
                            abi_excluded,
                            host_str,
                            &n1_names,
                            Some(&prev.fast_interns_pool),
                        )
                        .is_some_and(|(cur_fast_key, _)| cur_fast_key == prev_fast_key);
                        if fast_hit {
                            cache.record_fast_hit();
                            return PrepSlot::Resolved((*prev.plan).clone());
                        }
                    }
                }
            }
        }

        let partials = compute_partition_abi_partials(
            table,
            &work.slice.items,
            part_funcs,
            env_key,
            owned_only_funcs,
            abi_excluded,
            host_str,
            &n1_names,
        );
        PrepSlot::Pending(PendingAbiPartials {
            pos,
            local_excluded,
            prev_snapshot,
            partials,
        })
    };

    let prep_weights: Vec<usize> = part_pre_abi
        .iter()
        .map(|entry| {
            entry
                .funcs
                .values()
                .flatten()
                .map(|func| func_op_weight(func))
                .fold(0usize, usize::saturating_add)
        })
        .collect();
    let prep_slots = run_partition_tasks(&prep_weights, prepare_one);

    let mut final_plans: Vec<Option<AbiPlan>> = (0..part_pre_abi.len()).map(|_| None).collect();
    let mut pending_items: Vec<PendingAbiPartials<'_>> = Vec::new();
    let mut union_roots: AbiInternsTypeRoots<'_> = BTreeMap::new();

    for (pos, slot) in prep_slots.into_iter().enumerate() {
        match slot {
            PrepSlot::Resolved(plan) => {
                final_plans[pos] = Some(plan);
            }
            PrepSlot::Pending(mut pending) => {
                if let Some(p) = pending.partials.as_mut() {
                    for (ik, (ins, owner, tys)) in std::mem::take(&mut p.roots_by_interns) {
                        union_roots
                            .entry(ik)
                            .or_insert_with(|| (ins, owner, BTreeSet::new()))
                            .2
                            .extend(tys);
                    }
                }
                pending_items.push(pending);
            }
        }
    }

    if pending_items.is_empty() {
        return PlannedMissAbis::PerPartition(
            final_plans
                .into_iter()
                .map(|p| p.expect("invariant: every partition slot resolved"))
                .collect(),
        );
    }

    // Step 2: Compute TypeId Merkle closure digests ONCE per unique `InternsKey` across ALL
    // pending partitions (reusing ABA-free `RetainedInternsOwner` digests from `part_abi_cache`).
    let shared_ty_digests: BTreeMap<InternsKey<'_>, Arc<LookupMap<TypeId, Hash128>>> =
        if !union_roots.is_empty() {
            let _prof = crate::profile::scope("abi_flat.keys");
            compute_shared_type_digests(
                union_roots,
                opaque_types.as_ref(),
                opaque_hash,
                part_abi_cache,
            )
        } else {
            BTreeMap::new()
        };

    // Step 3: Finalize keys, probe cache / incremental reuse, or run full ABI plan in parallel.
    let pending_weights: Vec<usize> = pending_items.iter().map(|p| prep_weights[p.pos]).collect();
    let pending_slots: Vec<FinalizedAbiSlot> = pending_items
        .into_iter()
        .map(|p| FinalizedAbiSlot {
            pos: p.pos,
            local_excluded: p.local_excluded,
            prev_snapshot: p.prev_snapshot,
            hash_inputs: p
                .partials
                .map(|part| finalize_partition_abi_inputs(part, &shared_ty_digests)),
        })
        .collect();

    let run_ctx = PendingAbiRunCtx {
        plan_ctx: ctx,
        part_pre_abi,
        runner,
        allow_sentinel,
        optimized,
        op_policy,
        effects_opts,
        whole_effects: whole_effects.as_ref(),
        opaque_types: opaque_types.as_ref(),
        n1_names: &n1_names,
    };

    for (pos, abi_plan) in run_partition_tasks(&pending_weights, |slot_idx| {
        run_pending_partition_abi(&run_ctx, &pending_slots[slot_idx])
    }) {
        final_plans[pos] = Some(abi_plan);
    }

    PlannedMissAbis::PerPartition(
        final_plans
            .into_iter()
            .map(|p| p.expect("invariant: every partition slot resolved"))
            .collect(),
    )
}

/// Computes a shared whole-program [`crate::analysis::effects::Summaries`] across all decoded
/// miss partitions when `is_whole_program` holds and every offered partition is present in
/// `part_pre_abi` (zero hit partitions). Returns `None` in incremental / `PartitionOnly` mode so
/// partition-local ABI decisions stay 100% cache-deterministic.
fn compute_whole_program_miss_effects(
    table: &BTreeMap<JsName, LinkItem>,
    partitions: &IndexVec<PartIdx, PartitionWork>,
    is_whole_program: bool,
    has_unwinding_panic: bool,
    part_pre_abi: &[PartitionPreAbi],
    has_custom_allocator: bool,
) -> Option<crate::analysis::effects::Summaries> {
    if !is_whole_program {
        return None;
    }
    let present: BTreeSet<PartIdx> = part_pre_abi.iter().map(|e| e.part_idx).collect();
    let all_offered_present = partitions
        .iter_enumerated()
        .all(|(pid, work)| work.offered_items.is_empty() || present.contains(&pid));
    if !all_offered_present {
        return None;
    }
    let mut all_funcs: BTreeMap<JsName, Result<&Func, crate::jir::decline::Decline>> =
        BTreeMap::new();
    let mut all_interns: BTreeMap<JsName, &Interns> = BTreeMap::new();
    for entry in part_pre_abi {
        for (name, res) in &entry.funcs {
            match res {
                Ok(vf) => {
                    all_funcs.insert(name.clone(), Ok(vf.as_func()));
                    if let Some(interns) = table.get(name).and_then(|item| item.jir.interns()) {
                        all_interns.insert(name.clone(), interns);
                    }
                }
                Err(d) => {
                    all_funcs.insert(name.clone(), Err(d.clone()));
                }
            }
        }
    }
    let graph = callgraph::build(&all_funcs, &all_interns);
    Some(crate::analysis::effects::compute_with_options(
        &all_funcs,
        &all_interns,
        &graph,
        crate::analysis::effects::EffectsOptions {
            has_custom_allocator,
            has_unwinding_panic,
        },
    ))
}

pub(super) struct PostAbiWindowedCfg<'a> {
    pub(super) miss_mode: MissMode,
    pub(super) opts: &'a Opts,
    pub(super) raw_byte_derefs: bool,
    pub(super) pod_flat: &'a PodFlatPlan,
}

pub(super) fn collect_changed_windowed_targets(
    pre_abi: &BTreeMap<JsName, u64>,
    post_abi: &BTreeMap<JsName, u64>,
) -> BTreeSet<JsName> {
    let mut changed = BTreeSet::new();
    for (name, &mask) in post_abi {
        if pre_abi.get(name).copied() != Some(mask) {
            changed.insert(name.clone());
        }
    }
    for (name, &mask) in pre_abi {
        if post_abi.get(name).copied() != Some(mask) {
            changed.insert(name.clone());
        }
    }
    changed
}

pub(super) fn func_calls_any_target(
    func: &Func,
    interns: &Interns,
    retargets: &crate::lower::CallRetargets,
    targets: &BTreeSet<JsName>,
) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                ..
            } = &op.kind
            {
                if let Some(retargeted) = retargets.get(item) {
                    if targets.contains(retargeted) {
                        return true;
                    }
                }
                if let Some(sym) = interns.str(*link_name) {
                    if targets.contains(sym) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

pub(super) fn collect_windowed_fallback_funcs<'a, S, R>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &AbiRewrittenFuncMap,
    changed: &BTreeSet<JsName>,
    skip_name: S,
    retargets_for: R,
) -> AbiRewrittenFuncMap
where
    S: Fn(&JsName) -> bool,
    R: Fn(&JsName) -> Cow<'a, crate::lower::CallRetargets>,
{
    if changed.is_empty() {
        return BTreeMap::new();
    }
    let mut out: AbiRewrittenFuncMap = BTreeMap::new();
    for (name, res) in funcs {
        if skip_name(name) {
            continue;
        }
        let affected = if changed.contains(name) {
            true
        } else if let (Ok(vf), Some(interns)) =
            (res, table.get(name).and_then(|it| it.jir.interns()))
        {
            let retargets = retargets_for(name);
            func_calls_any_target(vf.as_func(), interns, &retargets, changed)
        } else {
            false
        };
        if affected {
            out.insert(name.clone(), res.clone());
        }
    }
    out
}

pub(super) struct WholeProgramWindowedInput<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) rewritten_funcs: &'a AbiRewrittenFuncMap,
    pub(super) miss_groups: &'a IndexVec<GroupIdx, ThinLtoMissGroup>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) repr_bodies: &'a BTreeMap<JsName, crate::plan::native_types::NativeBody>,
    pub(super) pod_flat: &'a PodFlatPlan,
    pub(super) str_region: &'a InstalledStrRegion,
    pub(super) pre_abi_windowed: &'a BTreeMap<JsName, u64>,
}

pub(super) fn compute_whole_program_post_abi_windowed(
    input: WholeProgramWindowedInput<'_>,
) -> (BTreeMap<JsName, u64>, AbiRewrittenFuncMap) {
    let WholeProgramWindowedInput {
        table,
        rewritten_funcs,
        miss_groups,
        live,
        repr_bodies,
        pod_flat,
        str_region,
        pre_abi_windowed,
    } = input;
    let mut item_to_group: BTreeMap<&JsName, GroupIdx> = BTreeMap::new();
    for (g_idx, group) in miss_groups.iter_enumerated() {
        for name in group.offered_items.iter().chain(group.abi.clones().iter()) {
            item_to_group.insert(name, g_idx);
        }
    }
    let post_abi_live: BTreeSet<JsName> = live
        .iter()
        .filter(|name| !repr_bodies.contains_key(*name))
        .cloned()
        .collect();
    let retargets_for = |caller: &JsName| -> Cow<'_, crate::lower::CallRetargets> {
        let abi_plan = item_to_group
            .get(caller)
            .and_then(|&g| miss_groups[g].abi.plan());
        let str_repr = str_region.str_repr_for(caller, abi_plan);
        let plan_retargets = abi_plan.map_or(crate::lower::EMPTY_CALL_RETARGETS, |abi| {
            abi.call_retargets(caller)
        });
        match str_region.merged_retargets_for(str_repr, plan_retargets) {
            Some(merged) => Cow::Owned(merged),
            None => Cow::Borrowed(plan_retargets),
        }
    };
    let post_abi_windowed =
        crate::analysis::heap::compute_windowed_chunk_slice_params_post_abi_with(
            table,
            rewritten_funcs,
            &post_abi_live,
            Some(pod_flat),
            |name, item| {
                let &g_idx = item_to_group.get(name)?;
                miss_groups[g_idx].abi.plan()?.target_signature(name, item)
            },
            retargets_for,
        );
    let changed = collect_changed_windowed_targets(pre_abi_windowed, &post_abi_windowed);
    let fallback = collect_windowed_fallback_funcs(
        table,
        rewritten_funcs,
        &changed,
        |name| repr_bodies.contains_key(name),
        retargets_for,
    );
    (post_abi_windowed, fallback)
}

pub(super) fn compute_post_abi_erased_cast_facts(
    table: &BTreeMap<JsName, LinkItem>,
    rewritten_funcs: &AbiRewrittenFuncMap,
    repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
) -> Option<ErasedCastFacts> {
    if !opts.is_optimized() {
        return None;
    }
    let mut all_funcs: Vec<(&Func, &Interns)> = Vec::new();
    let mut allow_non_arith_zst = true;
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn || repr_bodies.contains_key(name) {
            continue;
        }
        if let Some(Ok(func)) = rewritten_funcs.get(name) {
            let interns = item.jir.interns()?;
            all_funcs.push((func.as_func(), interns));
        } else if item.js.is_empty() || item.js.contains("__rt.thin(") {
            return None;
        } else {
            allow_non_arith_zst = false;
        }
    }
    Some(crate::lower::js::ptr::compute_erased_cast_facts(
        &all_funcs,
        allow_non_arith_zst,
    ))
}

pub(super) struct PartitionAbiInstallCtx<'a> {
    pub(super) partitions: &'a IndexVec<PartIdx, PartitionWork>,
    pub(super) win_cfg: PostAbiWindowedCfg<'a>,
}

pub(super) struct PartitionAbiInstallWork {
    pub(super) part_pre_abi: Vec<PartitionPreAbi>,
    pub(super) part_abis: PlannedMissAbis,
    pub(super) part_array_params: Vec<ArrayParamMaps>,
    pub(super) extra_miss_offered: Vec<JsName>,
    pub(super) extra_pre_abi: PreAbiFuncMap,
}

/// Installs per-partition or whole-program cross-partition ABI clones on the main thread, saves
/// PreAbi backups of rewritten items for fail-closed fallback, and advances `PreAbi -> AbiRewritten`.
#[expect(
    clippy::too_many_lines,
    reason = "handles both disjoint per-partition ABI install and whole-program cross-partition ABI install with atomic rollback backups"
)]
pub(super) fn install_and_rewrite_partition_abis(
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    ctx: &PartitionAbiInstallCtx<'_>,
    work: PartitionAbiInstallWork,
) -> (AbiRewrittenFuncMap, IndexVec<GroupIdx, ThinLtoMissGroup>) {
    let partitions = ctx.partitions;
    let win_cfg = &ctx.win_cfg;
    let PartitionAbiInstallWork {
        part_pre_abi,
        part_abis,
        mut part_array_params,
        extra_miss_offered,
        extra_pre_abi,
    } = work;
    let mut rewritten_funcs: AbiRewrittenFuncMap = BTreeMap::new();
    let mut miss_groups: IndexVec<GroupIdx, ThinLtoMissGroup> =
        IndexVec::with_capacity(part_pre_abi.len() + usize::from(!extra_miss_offered.is_empty()));
    let mut array_params_iter = part_array_params.drain(..);
    match part_abis {
        PlannedMissAbis::WholeProgram(whole_abi) if !whole_abi.is_empty() => {
            let n_parts = part_pre_abi.len();
            let mut part_indices: Vec<PartIdx> = Vec::with_capacity(n_parts);
            let mut owner_pos: BTreeMap<JsName, usize> = BTreeMap::new();
            let mut all_funcs: PreAbiFuncMap = BTreeMap::new();
            for (pos, PartitionPreAbi { part_idx, funcs }) in part_pre_abi.into_iter().enumerate() {
                part_indices.push(part_idx);
                for (name, res) in funcs {
                    owner_pos.insert(name.clone(), pos);
                    all_funcs.insert(name, res);
                }
            }
            let mut pre_abi_touched: PreAbiFuncMap = BTreeMap::new();
            for (name, res) in &all_funcs {
                let needs_backup = whole_abi.touches(name)
                    || whole_abi.target_names().any(|t| t == name)
                    || whole_abi.site_retargeted_callers().any(|c| c == name);
                if needs_backup {
                    pre_abi_touched.insert(name.clone(), res.clone());
                }
            }
            let abi_clones = whole_abi.clone_items(table);
            whole_abi.install_clones(table, &mut all_funcs);
            let ok_before: Vec<JsName> = all_funcs
                .iter()
                .filter(|(_, res)| res.is_ok())
                .map(|(name, _)| name.clone())
                .collect();
            let mut all_rewritten = whole_abi.rewrite_verified(all_funcs, table);
            let rewrite_failed = ok_before
                .iter()
                .any(|name| all_rewritten.get(name).is_some_and(Result::is_err));
            if rewrite_failed {
                let noop = AbiPlan::default()
                    .noop_witness()
                    .expect("invariant: default AbiPlan is a no-op");
                for clone in &abi_clones {
                    table.remove(clone);
                    all_rewritten.remove(clone);
                }
                for (name, pre_res) in pre_abi_touched {
                    all_rewritten.insert(name, pre_res.map(|f| noop.advance_unchanged(f)));
                }
                rewritten_funcs.extend(all_rewritten);
                for part_idx in part_indices {
                    let (id_free_array_params, windowed_chunk_slice_params) =
                        array_params_iter.next().unwrap_or_default();
                    let work = &partitions[part_idx];
                    miss_groups.push(ThinLtoMissGroup {
                        kind: MissGroupKind::CachedPartition(part_idx),
                        offered_items: work.offered_items.clone(),
                        abi: GroupAbi::Baseline,
                        id_free_array_params,
                        windowed_chunk_slice_params,
                    });
                }
            } else {
                for clone in &abi_clones {
                    defined.insert(clone.clone());
                    live.insert(clone.clone());
                }
                for spill in whole_abi.spill_names() {
                    defined.insert(spill.clone());
                    live.insert(spill.clone());
                }
                if let Some(se) = whole_abi.sentinel_err_name() {
                    defined.insert(se.clone());
                    live.insert(se.clone());
                }
                let mut group_clones: Vec<Vec<JsName>> = vec![Vec::new(); n_parts];
                for clone in abi_clones {
                    let pos = whole_abi
                        .clones()
                        .get(&clone)
                        .and_then(|src| owner_pos.get(src))
                        .copied()
                        .unwrap_or(0);
                    group_clones[pos].push(clone);
                }
                let mut group_pre_abi_touched: Vec<PreAbiFuncMap> =
                    (0..n_parts).map(|_| BTreeMap::new()).collect();
                for (name, res) in pre_abi_touched {
                    let pos = owner_pos.get(&name).copied().unwrap_or(0);
                    group_pre_abi_touched[pos].insert(name, res);
                }
                rewritten_funcs.extend(all_rewritten);
                for (pos, part_idx) in part_indices.into_iter().enumerate() {
                    let (id_free_array_params, windowed_chunk_slice_params) =
                        array_params_iter.next().unwrap_or_default();
                    let work = &partitions[part_idx];
                    miss_groups.push(ThinLtoMissGroup {
                        kind: MissGroupKind::CachedPartition(part_idx),
                        offered_items: work.offered_items.clone(),
                        abi: GroupAbi::Speculative(Box::new(SpeculativeGroupAbi {
                            plan: (*whole_abi).clone(),
                            clones: std::mem::take(&mut group_clones[pos]),
                            pre_abi_touched: std::mem::take(&mut group_pre_abi_touched[pos]),
                            pre_abi_windowed_chunk_slice_params: BTreeMap::new(),
                            windowed_fallback_touched: BTreeMap::new(),
                            cross_partition: true,
                        })),
                        id_free_array_params,
                        windowed_chunk_slice_params,
                    });
                }
            }
        }
        PlannedMissAbis::WholeProgram(_) => {
            for PartitionPreAbi {
                part_idx,
                funcs: part_funcs,
            } in part_pre_abi
            {
                let (id_free_array_params, windowed_chunk_slice_params) =
                    array_params_iter.next().unwrap_or_default();
                let work = &partitions[part_idx];
                rewritten_funcs.extend(AbiPlan::default().rewrite_verified(part_funcs, table));
                miss_groups.push(ThinLtoMissGroup {
                    kind: MissGroupKind::CachedPartition(part_idx),
                    offered_items: work.offered_items.clone(),
                    abi: GroupAbi::Baseline,
                    id_free_array_params,
                    windowed_chunk_slice_params,
                });
            }
        }
        PlannedMissAbis::PerPartition(per_part_abis) => {
            for (
                PartitionPreAbi {
                    part_idx,
                    funcs: mut part_funcs,
                },
                part_abi,
            ) in part_pre_abi.into_iter().zip(per_part_abis)
            {
                let (id_free_array_params, mut windowed_chunk_slice_params) =
                    array_params_iter.next().unwrap_or_default();
                let work = &partitions[part_idx];
                if !part_abi.is_empty() {
                    let mut pre_abi_touched: PreAbiFuncMap = BTreeMap::new();
                    for (name, res) in &part_funcs {
                        let needs_backup = part_abi.touches(name)
                            || part_abi.target_names().any(|t| t == name)
                            || part_abi.site_retargeted_callers().any(|c| c == name);
                        if needs_backup {
                            pre_abi_touched.insert(name.clone(), res.clone());
                        }
                    }
                    let abi_clones = part_abi.clone_items(table);
                    part_abi.install_clones(table, &mut part_funcs);
                    let ok_before: Vec<JsName> = part_funcs
                        .iter()
                        .filter(|(_, res)| res.is_ok())
                        .map(|(name, _)| name.clone())
                        .collect();
                    let mut part_rewritten = part_abi.rewrite_verified(part_funcs, table);
                    let rewrite_failed = ok_before
                        .iter()
                        .any(|name| part_rewritten.get(name).is_some_and(Result::is_err));
                    let group_abi = if rewrite_failed {
                        // Fail closed immediately: undo clones and restore untouched baseline IR for P.
                        let noop = AbiPlan::default()
                            .noop_witness()
                            .expect("invariant: default AbiPlan is a no-op");
                        for clone in &abi_clones {
                            table.remove(clone);
                            part_rewritten.remove(clone);
                        }
                        for (name, pre_res) in pre_abi_touched {
                            part_rewritten.insert(name, pre_res.map(|f| noop.advance_unchanged(f)));
                        }
                        GroupAbi::Baseline
                    } else {
                        for clone in &abi_clones {
                            defined.insert(clone.clone());
                            live.insert(clone.clone());
                        }
                        for spill in part_abi.spill_names() {
                            defined.insert(spill.clone());
                            live.insert(spill.clone());
                        }
                        if let Some(se) = part_abi.sentinel_err_name() {
                            defined.insert(se.clone());
                            live.insert(se.clone());
                        }
                        let mut pre_abi_windowed_chunk_slice_params = BTreeMap::new();
                        let mut windowed_fallback_touched = BTreeMap::new();
                        if !win_cfg.miss_mode.is_whole_program()
                            && win_cfg.opts.is_optimized()
                            && !win_cfg.raw_byte_derefs
                        {
                            let part_scope: BTreeSet<JsName> =
                                part_rewritten.keys().cloned().collect();
                            let post_abi_windowed =
                                crate::analysis::heap::compute_windowed_chunk_slice_params_post_abi(
                                    table,
                                    &part_rewritten,
                                    &part_scope,
                                    Some(win_cfg.pod_flat),
                                    &part_abi,
                                    |caller| Cow::Borrowed(part_abi.call_retargets(caller)),
                                );
                            let changed = collect_changed_windowed_targets(
                                &windowed_chunk_slice_params,
                                &post_abi_windowed,
                            );
                            if !changed.is_empty() {
                                let clone_set: BTreeSet<&JsName> = abi_clones.iter().collect();
                                windowed_fallback_touched = collect_windowed_fallback_funcs(
                                    table,
                                    &part_rewritten,
                                    &changed,
                                    |name| {
                                        pre_abi_touched.contains_key(name)
                                            || clone_set.contains(name)
                                    },
                                    |caller| Cow::Borrowed(part_abi.call_retargets(caller)),
                                );
                            }
                            pre_abi_windowed_chunk_slice_params = windowed_chunk_slice_params;
                            windowed_chunk_slice_params = post_abi_windowed;
                        }
                        GroupAbi::Speculative(Box::new(SpeculativeGroupAbi {
                            plan: part_abi,
                            clones: abi_clones,
                            pre_abi_touched,
                            pre_abi_windowed_chunk_slice_params,
                            windowed_fallback_touched,
                            cross_partition: false,
                        }))
                    };
                    rewritten_funcs.extend(part_rewritten);
                    miss_groups.push(ThinLtoMissGroup {
                        kind: MissGroupKind::CachedPartition(part_idx),
                        offered_items: work.offered_items.clone(),
                        abi: group_abi,
                        id_free_array_params,
                        windowed_chunk_slice_params,
                    });
                } else {
                    rewritten_funcs.extend(AbiPlan::default().rewrite_verified(part_funcs, table));
                    miss_groups.push(ThinLtoMissGroup {
                        kind: MissGroupKind::CachedPartition(part_idx),
                        offered_items: work.offered_items.clone(),
                        abi: GroupAbi::Baseline,
                        id_free_array_params,
                        windowed_chunk_slice_params,
                    });
                }
            }
        }
    }
    if !extra_miss_offered.is_empty() {
        rewritten_funcs.extend(AbiPlan::default().rewrite_verified(extra_pre_abi, table));
        miss_groups.push(ThinLtoMissGroup {
            kind: MissGroupKind::ExtraUncached,
            offered_items: extra_miss_offered,
            abi: GroupAbi::Baseline,
            id_free_array_params: BTreeMap::new(),
            windowed_chunk_slice_params: BTreeMap::new(),
        });
    }
    (rewritten_funcs, miss_groups)
}

#[cfg(test)]
mod whole_effects_tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_jir_ssa::repr::{FuncBuilder, PreAbi, RTerm};
    use mires_object::index_vec::Idx;
    use mires_object::item::{LinkJir, Linkage};
    use mires_object::jir::hash::Hash128;
    use mires_object::jir::interns::StrId;
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, CallSemantic, DefinitionId, FnBody,
        InlineHint, Signature, Terminator,
    };
    use mires_object::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeKind,
    };

    use super::*;
    use crate::analysis::effects::Purity;
    use crate::link::partition::cache::FullKey;
    use crate::link::partition::PartitionId;
    use crate::link::thin_lto::stage1::ThinLtoPartitionSlice;

    #[test]
    fn compute_whole_program_miss_effects_merges_cross_partition_read_and_gates_on_completeness() {
        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        let helper_sym = interns.intern_str("ext_read_helper");
        let caller_sym = interns.intern_str("sort_cmp_caller");
        let id_helper = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 11,
            },
            instantiation: 11,
        };
        let id_caller = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 22,
            },
            instantiation: 22,
        };
        let sig1 = Signature {
            arguments: vec![u32_ty],
            result: u32_ty,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        };
        let helper_fn = {
            let mut b = FuncBuilder::new(id_helper, sig1.clone());
            let x = b.param(u32_ty, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verified helper")
        };
        let caller_fn = {
            let mut b = FuncBuilder::new(id_caller, sig1.clone());
            let x = b.param(u32_ty, OriginId(0));
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_helper,
                        link_name: helper_sym,
                    },
                    args: vec![x],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                u32_ty,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verified caller")
        };

        let shared = Arc::new(interns);
        let mk_link_item = |name: &str, id: ItemId, refs: &[&str]| {
            let body = Body::Function(FnBody {
                item: id,
                locals: IndexVec::new(),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: sig1.clone(),
            });
            let hash = crate::jir::summary::semantic_hash(&body, &shared);
            let physical = PhysicalSummary::of(&body, &shared.types, hash);
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
                .with_hashes(hash, hash)
                .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
                .with_physical(physical)
                .with_linkage(Linkage::internal())
                .with_class(ItemClass::AGGREGATE);
            LinkItem {
                kind: ItemKind::Fn,
                name: JsName::from(name),
                js: String::new(),
                refs: refs.iter().map(|r| JsName::from(*r)).collect(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: crate::item::ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    summary,
                    body,
                    OriginTable::empty(StrId(0)),
                    Arc::clone(&shared),
                ),
            }
        };

        let helper_name = JsName::from("ext_read_helper");
        let caller_name = JsName::from("sort_cmp_caller");
        let table = BTreeMap::from([
            (
                helper_name.clone(),
                mk_link_item("ext_read_helper", id_helper, &[]),
            ),
            (
                caller_name.clone(),
                mk_link_item("sort_cmp_caller", id_caller, &["ext_read_helper"]),
            ),
        ]);

        let mk_work = |bucket: u32, name: &JsName| PartitionWork {
            slice: ThinLtoPartitionSlice {
                partition: PartitionId {
                    crate_name: format!("c{bucket}"),
                    bucket,
                },
                items: vec![name.clone()],
                inline_imports: BTreeSet::new(),
                imported_sole_callers: BTreeMap::new(),
                external_deps: BTreeSet::new(),
                relevant_cha: BTreeMap::new(),
                local_only_callees: BTreeSet::new(),
                narrow_key: FullKey::from_hash(Hash128 {
                    lo: u64::from(bucket),
                    hi: 0,
                }),
                full_key: FullKey::from_hash(Hash128 {
                    lo: u64::from(bucket),
                    hi: 0,
                }),
            },
            offered_items: vec![name.clone()],
        };
        let partitions: IndexVec<PartIdx, PartitionWork> =
            IndexVec::from(vec![mk_work(0, &helper_name), mk_work(1, &caller_name)]);

        let p0 = PartitionPreAbi {
            part_idx: PartIdx::new(0),
            funcs: BTreeMap::from([(helper_name, Ok(helper_fn))]),
        };
        let p1 = PartitionPreAbi {
            part_idx: PartIdx::new(1),
            funcs: BTreeMap::from([(caller_name, Ok(caller_fn))]),
        };

        // 1. Positive: WholeProgram + all offered partitions present resolves cross-partition
        //    callee purity (`sort_cmp_caller` calling `ext_read_helper` stays `<= Purity::Read`).
        let both = [p0, p1];
        let whole =
            compute_whole_program_miss_effects(&table, &partitions, true, false, &both, false)
                .expect(
                    "all offered partitions present in WholeProgram mode must build shared effects",
                );
        assert!(
            whole
                .callee(&shared, helper_sym)
                .is_some_and(|s| s.purity <= Purity::Read),
            "cross-partition read helper must resolve to <= Purity::Read"
        );
        assert!(
            whole
                .callee(&shared, caller_sym)
                .is_some_and(|s| s.purity <= Purity::Read),
            "caller invoking cross-partition read helper must stay <= Purity::Read, got {:?}",
            whole.callee(&shared, caller_sym)
        );

        // 2. Fail-closed: incremental partial miss (Partition 0 hit, only Partition 1 in
        //    `part_pre_abi`) must return `None` so cached partition outputs stay deterministic.
        assert!(
            compute_whole_program_miss_effects(&table, &partitions, true, false, &both[1..], false)
                .is_none(),
            "partial miss must fail closed to partition-local effects"
        );

        // 3. Fail-closed: `PartitionOnly` (`is_whole_program == false`) must always return `None`.
        assert!(
            compute_whole_program_miss_effects(&table, &partitions, false, false, &both, false)
                .is_none(),
            "PartitionOnly mode must fail closed to partition-local effects"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::num::NonZeroU64;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use mires_object::index_vec::IndexVec;
    use mires_object::item::{
        write_object, ItemKind, JirItem, JsItem, JsItemPayload, Linkage, ObjectIdentity,
    };
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, Origin, OriginId, OriginKind, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, AggregateKind, BasicBlock, BinaryOp, BlockId, Body, BodySemantic, Call,
        CallSemantic, Callee, Constant, DefinitionId, DirectItemRef, FnBody, InlineHint, ItemId,
        Local, LocalId, LocalRole, Operand, OperandKind, Place, Projection, Rvalue, Signature,
        Statement, StatementKind, Terminator, Unwind,
    };
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, StructMeta, TypeDescriptor, TypeId, TypeKind,
        VariantIdx,
    };
    use mires_object::opts::{Opts, Profile, RawOpts};

    use crate::daemon::LinkCaches;
    use crate::item::JsName;
    use crate::manifest::{Manifest, MANIFEST_VERSION};

    const U32: TypeId = TypeId(10);
    const PAIR: TypeId = TypeId(11);

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-part-abi-inc-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).expect("clean stale temp dir");
        }
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn fn_id(local_hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 75,
                local_hash,
            },
            instantiation: u128::from(local_hash),
        }
    }

    fn copy_local(l: u32, ty: TypeId) -> Operand {
        Operand {
            kind: OperandKind::Copy(Place {
                local: LocalId(l),
                projection: Vec::new(),
                ty,
            }),
            ty,
        }
    }

    fn const_u32(v: u32) -> Operand {
        Operand {
            kind: OperandKind::Constant(Constant::Scalar {
                bits: u128::from(v),
                width: IntWidth::W32,
            }),
            ty: U32,
        }
    }

    fn mk_origins(path_id: mires_object::jir::interns::StrId, body: &Body) -> OriginTable {
        let stmt_count: usize = body
            .function_blocks()
            .iter()
            .map(|b| b.statements.len())
            .sum();
        let mk = |kind| Origin {
            kind,
            source: None,
            local_name: None,
            inline_stack: Vec::new(),
        };
        OriginTable {
            origins: IndexVec::from(vec![
                mk(OriginKind::Statement),
                mk(OriginKind::Terminator),
                mk(OriginKind::Local),
            ]),
            statements: vec![OriginId(0); stmt_count],
            terminators: IndexVec::from(vec![OriginId(1); body.function_blocks().len()]),
            locals: IndexVec::from(vec![OriginId(2); body.function_locals().len()]),
            item_path: path_id,
            root: None,
        }
    }

    fn build_abi_test_obj(
        unrelated_add: u32,
        pair_sum_bonus: u32,
        unrelated_calls_pair_caller: bool,
    ) -> Vec<u8> {
        build_abi_test_obj_with_caller_edit(
            unrelated_add,
            pair_sum_bonus,
            1,
            unrelated_calls_pair_caller,
            false,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "test fixture builder assembling a 3-function JIR object for ABI reuse tests"
    )]
    fn build_abi_test_obj_with_caller_edit(
        unrelated_add: u32,
        pair_sum_bonus: u32,
        pair_caller_add: u32,
        unrelated_calls_pair_caller: bool,
        pair_caller_loops: bool,
    ) -> Vec<u8> {
        let mut ins = Interns::new();
        ins.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(U32)
            },
        });
        let pair_name = ins.intern_str("Pair");
        let fa = ins.intern_str("a");
        let fb = ins.intern_str("b");
        let mut fields = IndexVec::with_capacity(2);
        fields.push(FieldDescriptor {
            key: FieldKey::Name(fa),
            ty: U32,
            offset: 0,
        });
        fields.push(FieldDescriptor {
            key: FieldKey::Name(fb),
            ty: U32,
            offset: 4,
        });
        let pair_def = DefinitionId {
            crate_id: 75,
            local_hash: 900,
        };
        ins.intern_type(TypeDescriptor {
            id: PAIR,
            name: Some(pair_name),
            kind: TypeKind::Adt {
                def: pair_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: pair_name,
                    fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(PAIR)
            },
        });

        let pair_sum_link = ins.intern_str("pair_sum$h1");
        let pair_caller_link = ins.intern_str("pair_caller");

        // 1. `pair_sum(p: Pair) -> u32`: `InlineHint::Never`, flat-ABI aggregate candidate!
        let ps_path = ins.intern_str("crate_abi_inc::pair_sum");
        let ps_body = Body::Function(FnBody {
            item: fn_id(1),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: PAIR,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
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
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(1),
                                        projection: vec![Projection::Field {
                                            field: FieldIdx(0),
                                            ty: U32,
                                        }],
                                        ty: U32,
                                    }),
                                    ty: U32,
                                },
                                right: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(1),
                                        projection: vec![Projection::Field {
                                            field: FieldIdx(1),
                                            ty: U32,
                                        }],
                                        ty: U32,
                                    }),
                                    ty: U32,
                                },
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(2, U32),
                                right: const_u32(pair_sum_bonus),
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![PAIR],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let ps_origins = mk_origins(ps_path, &ps_body);
        let pair_sum_item = JsItem::new_jir(
            JsName::new("pair_sum$h1".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_abi_inc::pair_sum".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: ps_body,
                origins: ps_origins,
            }),
        );

        // 2. `pair_caller(x: u32) -> u32`: constructs `Pair { a: x, b: x + pair_caller_add }`
        //    and calls `pair_sum` (optionally inside a self-loop to flip `hot_calls_hash`).
        let pc_path = ins.intern_str("crate_abi_inc::pair_caller");
        let pc_blocks = if pair_caller_loops {
            IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Goto(BlockId(1)),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(2),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy_local(1, U32),
                                    right: const_u32(pair_caller_add),
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(3),
                                    projection: Vec::new(),
                                    ty: PAIR,
                                },
                                value: Rvalue::Aggregate {
                                    kind: AggregateKind::Adt {
                                        definition: pair_def,
                                        variant: VariantIdx(0),
                                        active_field: None,
                                    },
                                    result: PAIR,
                                    operands: vec![copy_local(1, U32), copy_local(2, U32)],
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_id(1),
                            link_name: pair_sum_link,
                        }),
                        arguments: vec![copy_local(3, PAIR)],
                        destination: Place {
                            local: LocalId(4),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId(2)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Switch {
                        discriminant: copy_local(4, U32),
                        targets: vec![(0, BlockId(3))],
                        otherwise: BlockId(1),
                    },
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(copy_local(4, U32)),
                        },
                    }],
                    terminator: Terminator::Return,
                },
            ])
        } else {
            IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(2),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy_local(1, U32),
                                    right: const_u32(pair_caller_add),
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(3),
                                    projection: Vec::new(),
                                    ty: PAIR,
                                },
                                value: Rvalue::Aggregate {
                                    kind: AggregateKind::Adt {
                                        definition: pair_def,
                                        variant: VariantIdx(0),
                                        active_field: None,
                                    },
                                    result: PAIR,
                                    operands: vec![copy_local(1, U32), copy_local(2, U32)],
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_id(1),
                            link_name: pair_sum_link,
                        }),
                        arguments: vec![copy_local(3, PAIR)],
                        destination: Place {
                            local: LocalId(4),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(copy_local(4, U32)),
                        },
                    }],
                    terminator: Terminator::Return,
                },
            ])
        };
        let pc_body = Body::Function(FnBody {
            item: fn_id(2),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: PAIR,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
            ]),
            blocks: pc_blocks,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let pc_origins = mk_origins(pc_path, &pc_body);
        let pair_caller_item = JsItem::new_jir(
            JsName::new("pair_caller".to_owned()),
            ItemKind::Fn,
            BTreeSet::from([JsName::new("pair_sum$h1".to_owned())]),
            Vec::new(),
            Linkage::exported(JsName::new("pair_caller".to_owned())),
            "crate_abi_inc::pair_caller".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: pc_body,
                origins: pc_origins,
            }),
        );

        // 3. `unrelated_fn(x: u32) -> u32`: non-candidate exported function.
        let uf_path = ins.intern_str("crate_abi_inc::unrelated_fn");
        let (uf_locals, uf_blocks, uf_refs) = if unrelated_calls_pair_caller {
            (
                IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    },
                ]),
                IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: fn_id(2),
                                link_name: pair_caller_link,
                            }),
                            arguments: vec![copy_local(1, U32)],
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            target: Some(BlockId(1)),
                            unwind: Unwind::Continue,
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        }),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy_local(2, U32),
                                    right: const_u32(unrelated_add),
                                },
                            },
                        }],
                        terminator: Terminator::Return,
                    },
                ]),
                BTreeSet::from([JsName::new("pair_caller".to_owned())]),
            )
        } else {
            (
                IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                ]),
                IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(1, U32),
                                right: const_u32(unrelated_add),
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
                BTreeSet::new(),
            )
        };
        let uf_body = Body::Function(FnBody {
            item: fn_id(3),
            locals: uf_locals,
            blocks: uf_blocks,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let uf_origins = mk_origins(uf_path, &uf_body);
        let unrelated_item = JsItem::new_jir(
            JsName::new("unrelated_fn".to_owned()),
            ItemKind::Fn,
            uf_refs,
            Vec::new(),
            Linkage::exported(JsName::new("unrelated_fn".to_owned())),
            "crate_abi_inc::unrelated_fn".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: uf_body,
                origins: uf_origins,
            }),
        );

        write_object(
            &[pair_sum_item, pair_caller_item, unrelated_item],
            "crate_abi_inc",
            &ObjectIdentity::default(),
            ins,
            &BTreeMap::new(),
        )
    }

    #[test]
    fn part_abi_mem_cache_incremental_reuse_matches_uncached_and_fails_closed() {
        let dir = temp_dir("inc_reuse");
        let obj_path = dir.join("abi_inc.o");
        let cache_dir = dir.join("cache");
        let make_opts = |cdir: Option<PathBuf>| -> Opts {
            let mut raw = RawOpts::default();
            raw.apply_profile(Profile::ReleaseSpeed);
            raw.runtime = mires_object::opts::RuntimeMode::None;
            raw.cache_dir = cdir;
            raw.validate().expect("valid opts")
        };
        let opts = make_opts(Some(cache_dir));
        let uncached_opts = make_opts(None);

        let link_with = |out_name: &str, o: &Opts, caches: Option<&LinkCaches>| -> String {
            let out_js = dir.join(out_name);
            let manifest = Manifest {
                version: MANIFEST_VERSION,
                crate_name: "crate_abi_inc".to_owned(),
                objects: vec![obj_path.clone()],
                sources: Vec::new(),
                crate_type: "cdylib".to_owned(),
                output: Some(out_js.clone()),
                rlibs: Vec::new(),
                opts: o.clone(),
            };
            assert_eq!(crate::link::run_with_caches(&manifest, None, caches), 0);
            fs::read_to_string(&out_js).expect("read js")
        };

        let caches = LinkCaches::new();

        // v1 cold build: populates `PartitionAbiMemCache` snapshot.
        fs::write(&obj_path, build_abi_test_obj(131, 0, false)).expect("write v1");
        let cold_v1 = link_with("cold_v1.js", &opts, Some(&caches));
        let uncached_v1 = link_with("uncached_v1.js", &uncached_opts, None);
        assert_eq!(cold_v1, uncached_v1);
        assert_eq!(caches.part_abis.incremental_hits(), 0);

        // v2 edit: change only `unrelated_fn` constant (131 -> 137) -> incremental ABI hit!
        fs::write(&obj_path, build_abi_test_obj(137, 0, false)).expect("write v2");
        let warm_v2 = link_with("warm_v2.js", &opts, Some(&caches));
        let uncached_v2 = link_with("uncached_v2.js", &uncached_opts, None);
        assert_eq!(
            warm_v2, uncached_v2,
            "incremental PartitionAbiMemCache reuse must be bit-exact"
        );
        assert!(warm_v2.contains("137"));
        let inc_hits_v2 = caches.part_abis.incremental_hits();
        assert!(
            inc_hits_v2 > 0,
            "expected incremental PartitionAbiMemCache hit on unrelated edit, got {inc_hits_v2}"
        );

        // v3 edit: edit ABI-sensitive `pair_sum` -> MUST fail closed and recompute ABI!
        fs::write(&obj_path, build_abi_test_obj(137, 5, false)).expect("write v3");
        let warm_v3 = link_with("warm_v3.js", &opts, Some(&caches));
        let uncached_v3 = link_with("uncached_v3.js", &uncached_opts, None);
        assert_eq!(
            warm_v3, uncached_v3,
            "editing ABI-sensitive candidate must fail closed and match uncached"
        );
        assert_eq!(
            caches.part_abis.incremental_hits(),
            inc_hits_v2,
            "editing sensitive candidate must not record an incremental ABI hit"
        );

        // v4 edit: `unrelated_fn` now adds a call to `pair_caller` (scan facts change!) ->
        // MUST fail closed and match uncached!
        fs::write(&obj_path, build_abi_test_obj(137, 5, true)).expect("write v4");
        let warm_v4 = link_with("warm_v4.js", &opts, Some(&caches));
        let uncached_v4 = link_with("uncached_v4.js", &uncached_opts, None);
        assert_eq!(
            warm_v4, uncached_v4,
            "adding call edge in edited function must fail closed and match uncached"
        );
        assert_eq!(
            caches.part_abis.incremental_hits(),
            inc_hits_v2,
            "changing scan_facts_hash must not record an incremental ABI hit"
        );

        fs::remove_dir_all(&dir).expect("clean dir");
    }

    #[test]
    fn part_abi_mem_cache_caller_only_edit_of_flattened_callee_hits_and_fails_closed() {
        let dir = temp_dir("caller_only_reuse");
        let obj_path = dir.join("abi_caller_only.o");
        let cache_dir = dir.join("cache");
        let make_opts = |cdir: Option<PathBuf>| -> Opts {
            let mut raw = RawOpts::default();
            raw.apply_profile(Profile::ReleaseSpeed);
            raw.runtime = mires_object::opts::RuntimeMode::None;
            raw.cache_dir = cdir;
            raw.validate().expect("valid opts")
        };
        let opts = make_opts(Some(cache_dir));
        let uncached_opts = make_opts(None);

        let link_with = |out_name: &str, o: &Opts, caches: Option<&LinkCaches>| -> String {
            let out_js = dir.join(out_name);
            let manifest = Manifest {
                version: MANIFEST_VERSION,
                crate_name: "crate_abi_inc".to_owned(),
                objects: vec![obj_path.clone()],
                sources: Vec::new(),
                crate_type: "cdylib".to_owned(),
                output: Some(out_js.clone()),
                rlibs: Vec::new(),
                opts: o.clone(),
            };
            assert_eq!(crate::link::run_with_caches(&manifest, None, caches), 0);
            fs::read_to_string(&out_js).expect("read js")
        };

        let caches = LinkCaches::new();

        // v1 cold build: `pair_sum$h1` is flattened and `pair_caller` is a caller-only function
        // in `plan.touched_names()` calling `pair_sum$h1`.
        fs::write(
            &obj_path,
            build_abi_test_obj_with_caller_edit(131, 0, 1, false, false),
        )
        .expect("write v1");
        let cold_v1 = link_with("cold_v1.js", &opts, Some(&caches));
        let uncached_v1 = link_with("uncached_v1.js", &uncached_opts, None);
        assert_eq!(cold_v1, uncached_v1);
        assert_eq!(caches.part_abis.incremental_hits(), 0);

        // v2 edit: edit ONLY `pair_caller` (`x + 1` -> `x + 7`): `pair_caller` calls flattened
        // callee `pair_sum$h1`, so it MUST reuse incrementally via targeted group re-screening
        // AND match uncached 100% bit-exactly!
        fs::write(
            &obj_path,
            build_abi_test_obj_with_caller_edit(131, 0, 7, false, false),
        )
        .expect("write v2");
        let warm_v2 = link_with("warm_v2.js", &opts, Some(&caches));
        let uncached_v2 = link_with("uncached_v2.js", &uncached_opts, None);
        assert_eq!(
            warm_v2, uncached_v2,
            "caller-only edit of flattened callee must be 100% bit-exact"
        );
        assert_ne!(cold_v1, warm_v2);
        let inc_hits_v2 = caches.part_abis.incremental_hits();
        assert!(
            inc_hits_v2 > 0,
            "expected incremental PartitionAbiMemCache hit on caller-only edit, got {inc_hits_v2}"
        );

        // v3 edit: move `pair_sum$h1` call inside a loop in `pair_caller` -> flips
        // `hot_calls_hash`, so MUST fail closed and match uncached 100% bit-exactly!
        fs::write(
            &obj_path,
            build_abi_test_obj_with_caller_edit(131, 0, 7, false, true),
        )
        .expect("write v3");
        let warm_v3 = link_with("warm_v3.js", &opts, Some(&caches));
        let uncached_v3 = link_with("uncached_v3.js", &uncached_opts, None);
        assert_eq!(
            warm_v3, uncached_v3,
            "changing hot_calls_hash in caller-only function must fail closed and match uncached"
        );
        assert_eq!(
            caches.part_abis.incremental_hits(),
            inc_hits_v2,
            "changing loop hotness must fail closed without recording an incremental ABI hit"
        );

        fs::remove_dir_all(&dir).expect("clean dir");
    }

    #[test]
    fn hash_item_table_meta_and_collisions_is_decode_independent_for_non_part_funcs() {
        use super::hash_item_table_meta_and_collisions;
        use crate::item::LinkItem;
        use crate::plan::bstr_abi::HostStrMask;
        use mires_object::item::read_object;
        use mires_object::jir::hash::{Hash128, Hasher128};

        let obj_bytes = build_abi_test_obj(131, 0, false);
        let ro_encoded = read_object(&obj_bytes).expect("read").expect("object");
        let ro_decoded = read_object(&obj_bytes).expect("read").expect("object");

        let mut table_enc: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for item in ro_encoded.items {
            table_enc.insert(item.name.clone(), item);
        }
        let mut table_dec: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for mut item in ro_decoded.items {
            if item.jir.has_body() {
                item.jir.decode().expect("decode fn");
            }
            table_dec.insert(item.name.clone(), item);
        }

        let target = JsName::new("pair_sum$h1".to_owned());
        assert!(table_enc[&target].jir.semantic().is_none());
        assert!(table_dec[&target].jir.semantic().is_some());

        let hash_meta = |table: &BTreeMap<JsName, LinkItem>,
                         in_part_funcs: bool,
                         n1_names: &[&str]|
         -> Hash128 {
            let mut h = Hasher128::new();
            let mut prefix = String::new();
            hash_item_table_meta_and_collisions(
                &mut h,
                table,
                &target,
                HostStrMask::None,
                in_part_funcs,
                false,
                n1_names,
                &mut prefix,
            );
            h.finish()
        };

        // Non-`part_funcs` external / sibling items must produce identical hashes whether
        // `LinkJir::Encoded` or `LinkJir::Decoded` so RUN 1 -> RUN 2 never causes spurious
        // `part_abi` misses.
        assert_eq!(
            hash_meta(&table_enc, false, &[]),
            hash_meta(&table_dec, false, &[]),
            "non-part_funcs metadata hash must be 100% decode-state independent"
        );
        // Conversely, `part_funcs` items directly inspected by `physical_evidence_for_item`
        // must still distinguish `Encoded` vs `Decoded`.
        assert_ne!(
            hash_meta(&table_enc, true, &[]),
            hash_meta(&table_dec, true, &[]),
            "in_part_funcs metadata hash must remain sensitive to decode state"
        );
        // `$n1` collision detection must reflect matching `$n1*` siblings and stay unchanged
        // when `n1_names` is empty.
        let n1_name = format!("{}$n1_0", target.as_str());
        assert_ne!(
            hash_meta(&table_enc, false, &[]),
            hash_meta(&table_enc, false, &[n1_name.as_str()]),
            "$n1 collision must change metadata hash"
        );
    }

    #[test]
    fn type_closure_merkle_digests_distinguish_structure_and_handle_cycles() {
        use super::compute_type_closure_digests_for_interns;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::hash::Hash128;
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth, JsFacts, JsShape,
            LayoutFacts, NominalAbi, PinnedBoundary, StructMeta, TypeDescriptor, TypeId, TypeKind,
        };
        use std::num::NonZeroU64;

        let mut ins = Interns::new();
        let u32_ty = TypeId(1);
        let u64_ty = TypeId(2);
        let s1 = TypeId(3);
        let s2 = TypeId(4);
        let node_ty = TypeId(5);
        let ptr_ty = TypeId(6);

        ins.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("nz")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        ins.intern_type(TypeDescriptor {
            id: u64_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).expect("nz")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W64,
                }),
                ..JsFacts::plain(u64_ty)
            },
        });
        let s_name = ins.intern_str("Pair");
        let f0 = ins.intern_str("a");
        let mk_struct =
            |ins: &mut Interns, id: TypeId, def_hash: u64, field_ty: TypeId, size: u64| {
                let mut fields = IndexVec::new();
                fields.push(FieldDescriptor {
                    key: FieldKey::Name(f0),
                    ty: field_ty,
                    offset: 0,
                });
                ins.intern_type(TypeDescriptor {
                    id,
                    name: Some(s_name),
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 1,
                            local_hash: def_hash,
                        },
                        args: Vec::new(),
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_name,
                            fields,
                            meta: StructMeta::default(),
                        },
                    },
                    layout: LayoutFacts::sized(size, NonZeroU64::new(size).expect("nz")),
                    js: JsFacts::plain(id),
                });
            };
        mk_struct(&mut ins, s1, 10, u32_ty, 4);
        mk_struct(&mut ins, s2, 10, u64_ty, 8);

        // Self-referential cyclic type: `Node` (`next: *mut Node`).
        let mut node_fields = IndexVec::new();
        node_fields.push(FieldDescriptor {
            key: FieldKey::Name(f0),
            ty: ptr_ty,
            offset: 0,
        });
        ins.intern_type(TypeDescriptor {
            id: node_ty,
            name: Some(s_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: node_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("nz")),
            js: JsFacts::plain(node_ty),
        });
        ins.intern_type(TypeDescriptor {
            id: ptr_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: node_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("nz")),
            js: JsFacts::plain(ptr_ty),
        });

        let roots = BTreeSet::from([s1, s2, node_ty]);
        let d1 = compute_type_closure_digests_for_interns(&ins, &roots, None);
        let d2 = compute_type_closure_digests_for_interns(&ins, &roots, None);
        assert_eq!(d1, d2, "Merkle type-closure digests must be deterministic");
        assert_ne!(
            d1[&s1], d1[&s2],
            "structs differing in field type must have distinct Merkle digests"
        );
        // Cyclic SCC must terminate cleanly, remain deterministic, and change when a cyclic field changes.
        assert_ne!(d1[&node_ty], Hash128::default());
        assert_eq!(d1[&node_ty], d2[&node_ty]);
        let mut ins_mut = Interns::new();
        let s_name_m = ins_mut.intern_str("S");
        let f0_m = ins_mut.intern_str("f0");
        ins_mut.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("nz")),
            js: JsFacts::plain(u32_ty),
        });
        let node_fields_mut: IndexVec<FieldIdx, FieldDescriptor> = vec![FieldDescriptor {
            key: FieldKey::Name(f0_m),
            ty: ptr_ty,
            offset: 8,
        }]
        .into();
        ins_mut.intern_type(TypeDescriptor {
            id: node_ty,
            name: Some(s_name_m),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_name_m,
                    fields: node_fields_mut,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("nz")),
            js: JsFacts::plain(node_ty),
        });
        ins_mut.intern_type(TypeDescriptor {
            id: ptr_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: node_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("nz")),
            js: JsFacts::plain(ptr_ty),
        });
        let d3 =
            compute_type_closure_digests_for_interns(&ins_mut, &BTreeSet::from([node_ty]), None);
        assert_ne!(
            d1[&node_ty], d3[&node_ty],
            "mutating a field inside a cyclic SCC must change its Merkle digest"
        );
    }

    #[test]
    fn fast_partition_abi_key_hits_on_unchanged_and_invalidates_on_ir_or_interns_change() {
        use std::sync::Arc;

        use super::{
            compute_item_meta_and_sig_hash, compute_partition_abi_fast_key_with_pool,
            compute_partition_abi_partials, compute_shared_type_digests, hash_opaque_types_key,
            PreAbiFuncMap, RetainedInternsOwner,
        };
        use crate::analysis::reach::InterceptedOpPolicy;
        use crate::daemon::PartitionAbiMemCache;
        use crate::item::LinkItem;
        use crate::plan::bstr_abi::HostStrMask;
        use crate::ptr_key::InternsKey;
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RTerm};
        use mires_object::item::read_object;
        use mires_object::jir::hash::Hash128;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::ConstTree;
        use mires_object::jir::types::IntWidth;

        let obj_bytes = build_abi_test_obj(151, 0, false);
        let ro = read_object(&obj_bytes).expect("read").expect("object");
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut part_funcs: PreAbiFuncMap = BTreeMap::new();
        let mut items: Vec<JsName> = Vec::new();
        for mut item in ro.items {
            if item.jir.has_body() {
                item.jir.decode().expect("decode");
                if let (Some(mires_object::jir::semantic::Body::Function(fb)), Some(ins)) =
                    (item.jir.body(), item.jir.interns())
                {
                    let mut b = FuncBuilder::new(fb.item, fb.signature.clone());
                    for &arg_ty in &fb.signature.arguments {
                        b.param(arg_ty, OriginId(0));
                    }
                    let c = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Const(ConstTree::Scalar {
                            bits: 42,
                            width: IntWidth::W32,
                        }),
                        fb.signature.result,
                        OriginId(0),
                    );
                    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
                    let vf = b
                        .finish()
                        .into_verified::<PreAbi>(&ins.types)
                        .expect("valid test func");
                    part_funcs.insert(item.name.clone(), Ok(vf));
                }
            }
            items.push(item.name.clone());
            table.insert(item.name.clone(), item);
        }

        let env_key = Hash128::of(b"fast_key_test_env");
        let empty_excl = BTreeSet::new();
        let (k1, pool1) = compute_partition_abi_fast_key_with_pool(
            &table,
            &items,
            &part_funcs,
            env_key,
            &empty_excl,
            HostStrMask::None,
            &[],
            None,
        )
        .expect("build fast key");
        assert!(!pool1.is_empty());

        // 0. Fused `compute_partition_abi_partials` MUST produce the exact same `(fast_key,
        //    fast_interns_pool)` as standalone `compute_partition_abi_fast_key_with_pool`.
        let fused_partials = compute_partition_abi_partials(
            &table,
            &items,
            &part_funcs,
            env_key,
            true,
            &empty_excl,
            HostStrMask::None,
            &[],
        )
        .expect("fused partials");
        assert_eq!(fused_partials.fast_key, Some(k1));
        assert_eq!(fused_partials.fast_interns_pool.len(), pool1.len());
        for (a, b) in fused_partials.fast_interns_pool.iter().zip(pool1.iter()) {
            assert!(a.same_owner(b));
        }

        // 1. Probing with identical `part_funcs` and `pool1` (`Arc::ptr_eq`) MUST hit identically.
        let (k_probe, _) = compute_partition_abi_fast_key_with_pool(
            &table,
            &items,
            &part_funcs,
            env_key,
            &empty_excl,
            HostStrMask::None,
            &[],
            Some(&pool1),
        )
        .expect("probe matches retained Arc owner");
        assert_eq!(k1, k_probe);

        // 2. Mutating a single scalar constant inside `part_funcs` (simulating post-O B1 pass
        //    mutation) MUST invalidate `fast_key` immediately.
        let mut mutated_funcs = part_funcs.clone();
        let mut did_mutate = false;
        for (name, res) in &mut mutated_funcs {
            if let Ok(vf) = res {
                let mut f = vf.as_func().clone();
                for block in &mut f.blocks {
                    for op in &mut block.plain_ops {
                        if let OpKind::Const(ConstTree::Scalar {
                            ref mut bits,
                            width: IntWidth::W32,
                        }) = op.kind
                        {
                            *bits = bits.wrapping_add(1);
                            did_mutate = true;
                            break;
                        }
                    }
                    if did_mutate {
                        break;
                    }
                }
                if did_mutate {
                    let ins = table[name].jir.interns().expect("interns");
                    *vf = f.into_verified::<PreAbi>(&ins.types).expect("valid");
                    break;
                }
            }
        }
        assert!(did_mutate, "test fixture must contain a scalar constant op");
        let (k_mut, _) = compute_partition_abi_fast_key_with_pool(
            &table,
            &items,
            &mutated_funcs,
            env_key,
            &empty_excl,
            HostStrMask::None,
            &[],
            Some(&pool1),
        )
        .expect("same owners");
        assert_ne!(
            k1, k_mut,
            "mutating any op inside part_funcs MUST invalidate fast_key"
        );

        // 3. Swapping an item's `linked_interns` to a fresh cloned `Arc<Interns>` MUST fail
        //    `Arc::ptr_eq` probe (`None`).
        let mut swapped_table = table.clone();
        let first_ok_name = part_funcs.keys().next().expect("ok fn").clone();
        let cloned_ins = Arc::new(
            swapped_table[&first_ok_name]
                .jir
                .interns()
                .expect("interns")
                .clone(),
        );
        swapped_table
            .get_mut(&first_ok_name)
            .expect("item")
            .jir
            .use_shared_interns(cloned_ins);
        assert!(
            compute_partition_abi_fast_key_with_pool(
                &swapped_table,
                &items,
                &part_funcs,
                env_key,
                &empty_excl,
                HostStrMask::None,
                &[],
                Some(&pool1),
            )
            .is_none(),
            "new Arc<Interns> allocation MUST fail fast-path Arc::ptr_eq check"
        );

        // 4. Shared `TypeId` Merkle digest cache in `PartitionAbiMemCache` must return identical
        //    digests on repeated queries with the same `RetainedInternsOwner`.
        let cache = PartitionAbiMemCache::new();
        let ins = table[&first_ok_name].jir.interns().expect("interns");
        let owner = RetainedInternsOwner::Interns(Arc::new(ins.clone()));
        let opaque_h = hash_opaque_types_key(None);
        let ty_set: BTreeSet<TypeId> = ins.types.iter().map(|d| d.id).collect();
        let mut roots1 = BTreeMap::new();
        roots1.insert(
            InternsKey::of(ins),
            (ins, Some(owner.clone()), ty_set.clone()),
        );
        let d_cold = compute_shared_type_digests(roots1, None, opaque_h, Some(&cache));
        let mut roots2 = BTreeMap::new();
        roots2.insert(InternsKey::of(ins), (ins, Some(owner), ty_set));
        let d_warm = compute_shared_type_digests(roots2, None, opaque_h, Some(&cache));
        assert_eq!(d_cold[&InternsKey::of(ins)], d_warm[&InternsKey::of(ins)]);
        assert!(
            Arc::ptr_eq(&d_cold[&InternsKey::of(ins)], &d_warm[&InternsKey::of(ins)]),
            "warm shared type-digest lookup must reuse the cached Arc directly"
        );

        // 5. Non-aggregate caller edit adding a non-colliding `item.refs` entry MUST NOT change
        //    `compute_item_meta_and_sig_hash`, while a `$n1`-colliding ref MUST invalidate it.
        let caller_name = JsName::new("caller_entry$h1".to_owned());
        if table.contains_key(&caller_name) && part_funcs.contains_key(&caller_name) {
            let mut prefix = String::new();
            let h_before = compute_item_meta_and_sig_hash(
                &table,
                &part_funcs,
                &caller_name,
                true,
                true,
                InterceptedOpPolicy::baseline(),
                None,
                &empty_excl,
                HostStrMask::None,
                &[],
                &mut prefix,
            );
            let mut table_extra_ref = table.clone();
            table_extra_ref
                .get_mut(&caller_name)
                .expect("caller")
                .refs
                .insert(JsName::new("unrelated_ext_helper".to_owned()));
            let h_after = compute_item_meta_and_sig_hash(
                &table_extra_ref,
                &part_funcs,
                &caller_name,
                true,
                true,
                InterceptedOpPolicy::baseline(),
                None,
                &empty_excl,
                HostStrMask::None,
                &[],
                &mut prefix,
            );
            assert_eq!(
                h_before, h_after,
                "adding an ordinary non-colliding ref to an Ok caller must not cause meta_sig miss"
            );
            table_extra_ref
                .get_mut(&caller_name)
                .expect("caller")
                .refs
                .insert(JsName::new("pair_sum$h1$n1".to_owned()));
            let h_collide = compute_item_meta_and_sig_hash(
                &table_extra_ref,
                &part_funcs,
                &caller_name,
                true,
                true,
                InterceptedOpPolicy::baseline(),
                None,
                &empty_excl,
                HostStrMask::None,
                &[],
                &mut prefix,
            );
            assert_ne!(
                h_before, h_collide,
                "adding a $n1-colliding ref MUST invalidate meta_sig"
            );
        }
    }

    #[test]
    fn func_may_benefit_from_abi_flat_distinguishes_scalar_and_aggregate_signatures() {
        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let pair_ty = TypeId(2);
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: pair_ty,
            name: None,
            kind: TypeKind::Tuple(vec![u32_ty, u32_ty]),
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts::plain(pair_ty),
        });

        use super::func_may_benefit_from_abi_flat;
        use crate::jir::repr::{FuncBuilder, OpKind, RTerm};
        use mires_object::jir::semantic::ConstTree;

        let mk_fn = |local_hash: u64, args: Vec<TypeId>, res: TypeId| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: args.clone(),
                    result: res,
                    abi: AbiSignature::default(),
                },
            );
            for ty in args {
                b.param(ty, OriginId(0));
            }
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            b.finish()
        };

        let scalar_fn = mk_fn(1, vec![u32_ty], u32_ty);
        let agg_fn = mk_fn(2, vec![pair_ty], u32_ty);
        assert!(
            !func_may_benefit_from_abi_flat(&scalar_fn, Some(&interns)),
            "scalar (u32) -> u32 callee must not force cross-partition ABI coupling"
        );
        assert!(
            func_may_benefit_from_abi_flat(&agg_fn, Some(&interns)),
            "aggregate ((u32, u32)) -> u32 callee must activate cross-partition WholeProgramB1 abi_flat"
        );
    }
}
