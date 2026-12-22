//! Narrow per-partition Stage 2 full cache key hashing (zero S1/S3 decoding on hits).

use std::collections::BTreeSet;

use mires_object::item::{AllocShimBody, SynthesizedItem};
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::semantic::{AbiSignature, InlineHint, ItemId};
use mires_object::jir::types::TypeId;
use mires_object::object::{BlobRef, ItemKind, Linkage, Object, SectionId};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::partition_facts as heap_partition_facts;
use crate::item::{JsName, LinkItem, LinkJir};
use crate::jir::summary::SemanticKey;
use crate::link::compile::StrProvState;
use crate::link::partition;
use crate::link::partition::cache::{exe_fingerprint, FullKey};
use crate::opts::Opts;
use crate::plan::enum_repr::partition_facts;

use super::slices::{is_offered_item, SliceBuildCtx, SliceKeyParts};
use super::summary::{hash_slice_erased_cast_facts, valid_physical, GlobalDecisions};
use super::THIN_LTO_CACHE_TAG;

// -------------------------------------------------------------------------------------------
// Narrow per-partition cache key hashing (zero body decoding / zero S1 inflation)
// -------------------------------------------------------------------------------------------

pub(super) fn compute_slice_full_key(
    ctx: &SliceBuildCtx<'_>,
    parts: &SliceKeyParts<'_>,
) -> FullKey {
    let mut hasher = Hasher128::new();
    hasher.write(THIN_LTO_CACHE_TAG);
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&ctx.opts_digest.to_bytes());

    match ctx.bigint_prefix {
        Some(prefix) => {
            hasher.write(&[1]);
            hash_str(&mut hasher, prefix);
        }
        None => hasher.write(&[0]),
    }

    hash_str(&mut hasher, ctx.spill_prefix);
    hash_str(&mut hasher, ctx.sentinel_err.as_str());

    hash_global_flags(&mut hasher, ctx.globals);

    hash_str(&mut hasher, &parts.pid.crate_name);
    hasher.write(&parts.pid.bucket.to_le_bytes());

    // 1. Partition's own items (already sorted by `JsName`).
    hasher.write(&(parts.part_items.len() as u64).to_le_bytes());
    for &idx in parts.part_items {
        hash_own_item(
            &mut hasher,
            ctx.entries[idx as usize].1,
            ctx.opts,
            ctx.load_origins,
        );
    }

    // 2. Cross-partition inline imports (bodies decoded read-only into this partition).
    let mut dep_sig_reach: Vec<u32> = Vec::with_capacity(parts.ext_reach.len());
    for &dep_idx in parts.ext_reach {
        if parts.import_indices.binary_search(&dep_idx).is_err() {
            dep_sig_reach.push(dep_idx);
        }
    }
    let mut dep_sig_non_reach: Vec<&JsName> = parts.ext_non_reach.to_vec();

    hasher.write(&(parts.import_indices.len() as u64).to_le_bytes());
    for &callee_idx in parts.import_indices {
        let (callee_name, callee) = ctx.entries[callee_idx as usize];
        hash_str(&mut hasher, callee_name.as_str());
        hash_inline_import_item(&mut hasher, callee);
        for dep in &callee.refs {
            if let Some(&dep_idx) = ctx.reach_index.get(dep.as_str()) {
                if ctx.item_part[dep_idx as usize] != parts.part_idx
                    && parts.import_indices.binary_search(&dep_idx).is_err()
                {
                    dep_sig_reach.push(dep_idx);
                }
            } else if ctx.table.contains_key(dep) {
                dep_sig_non_reach.push(dep);
            }
        }
    }

    // 3. Direct external deps (and direct refs of inline imports) excluding own items & imports.
    dep_sig_reach.sort_unstable();
    dep_sig_reach.dedup();
    if dep_sig_non_reach.is_empty() {
        hasher.write(&(dep_sig_reach.len() as u64).to_le_bytes());
        for &dep_idx in &dep_sig_reach {
            let (dep_name, dep) = ctx.entries[dep_idx as usize];
            hash_str(&mut hasher, dep_name.as_str());
            hash_external_dep_item(&mut hasher, dep, ctx.core_and_alloc_ids);
        }
    } else {
        dep_sig_non_reach.sort_unstable();
        dep_sig_non_reach.dedup();
        let total = dep_sig_reach.len() + dep_sig_non_reach.len();
        hasher.write(&(total as u64).to_le_bytes());
        let mut r_pos = 0usize;
        let mut nr_pos = 0usize;
        while r_pos < dep_sig_reach.len() || nr_pos < dep_sig_non_reach.len() {
            let take_reach = match (dep_sig_reach.get(r_pos), dep_sig_non_reach.get(nr_pos)) {
                (Some(&r_idx), Some(&nr_name)) => ctx.entries[r_idx as usize].0 <= nr_name,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            if take_reach {
                let (dep_name, dep) = ctx.entries[dep_sig_reach[r_pos] as usize];
                hash_str(&mut hasher, dep_name.as_str());
                hash_external_dep_item(&mut hasher, dep, ctx.core_and_alloc_ids);
                r_pos += 1;
            } else {
                let dep_name = dep_sig_non_reach[nr_pos];
                hash_str(&mut hasher, dep_name.as_str());
                if let Some(dep) = ctx.table.get(dep_name) {
                    hash_external_dep_item(&mut hasher, dep, ctx.core_and_alloc_ids);
                } else {
                    hasher.write(&[0]);
                }
                nr_pos += 1;
            }
        }
    }

    // 4. Relevant CHA unique vtables (only populated when partition has `Callee::Virtual`).
    if parts.has_relevant_cha {
        hasher.write(&[1]);
        hasher.write(&ctx.cha_digest.to_bytes());
    } else {
        hasher.write(&[0]);
    }

    // 5. Partition-local private callees.
    hasher.write(&(parts.local_only_indices.len() as u64).to_le_bytes());
    for &idx in parts.local_only_indices {
        hash_str(&mut hasher, ctx.entries[idx as usize].0.as_str());
    }

    // 5b. Cross-partition sole-caller ownership (`imported_callee -> owning_caller`).
    hasher.write(&(parts.imported_sole_callers.len() as u64).to_le_bytes());
    for &(callee_idx, caller_idx) in parts.imported_sole_callers {
        hash_str(&mut hasher, ctx.entries[callee_idx as usize].0.as_str());
        hash_str(&mut hasher, ctx.entries[caller_idx as usize].0.as_str());
    }

    // 6. Narrow per-partition `EnumReprPlan` + `PodFlatPlan` + `SmiFields` slice (own partition,
    //    imported callee partitions, and relevant CHA partitions when virtual calls exist).
    let mut imp_parts: Vec<u32> = Vec::new();
    for &callee_idx in parts.import_indices {
        let imp_part = ctx.item_part[callee_idx as usize];
        if imp_part != parts.part_idx {
            imp_parts.push(imp_part);
        }
    }
    imp_parts.sort_unstable();
    imp_parts.dedup();

    match ctx.part_facts {
        Some(all_facts) => {
            hasher.write(&[1]);
            partition_facts::hash_partition_repr_slice(
                &mut hasher,
                &all_facts[parts.part_idx as usize],
                ctx.enum_repr,
                ctx.pod_flat,
            );
            hasher.write(&(imp_parts.len() as u64).to_le_bytes());
            for &imp_part in &imp_parts {
                partition_facts::hash_partition_repr_slice(
                    &mut hasher,
                    &all_facts[imp_part as usize],
                    ctx.enum_repr,
                    ctx.pod_flat,
                );
            }
            if parts.has_relevant_cha {
                hasher.write(&[1]);
                hasher.write(&ctx.cha_repr_digest.to_bytes());
            } else {
                hasher.write(&[0]);
            }
        }
        None => hasher.write(&[0]),
    }

    // 7. Narrow per-partition `HeapPlan` slice (own partition, imported callee partitions, and
    //    relevant CHA partitions) so unrelated crates' boxed types never bust this partition.
    match ctx.part_heap_facts {
        Some(all_heap_facts) => {
            hasher.write(&[1]);
            heap_partition_facts::hash_partition_heap_slice(
                &mut hasher,
                &all_heap_facts[parts.part_idx as usize],
                &ctx.globals.heap,
                ctx.globals.byte_views,
                ctx.globals.plain_box_only(),
                ctx.globals.has_int_to_ptr(),
            );
            hasher.write(&(imp_parts.len() as u64).to_le_bytes());
            for &imp_part in &imp_parts {
                heap_partition_facts::hash_partition_heap_slice(
                    &mut hasher,
                    &all_heap_facts[imp_part as usize],
                    &ctx.globals.heap,
                    ctx.globals.byte_views,
                    ctx.globals.plain_box_only(),
                    ctx.globals.has_int_to_ptr(),
                );
            }
            if parts.has_relevant_cha {
                hasher.write(&[1]);
                hasher.write(&ctx.cha_heap_digest.to_bytes());
            } else {
                hasher.write(&[0]);
            }
        }
        None => hasher.write(&[0]),
    }

    // 7c. Narrow per-partition `ErasedCastFacts` slice (own partition, imported callee
    //     partitions, and relevant CHA partitions) via `PartitionReprFacts::referenced_types`.
    hash_slice_erased_cast_facts(
        &mut hasher,
        ctx,
        parts.part_idx,
        &imp_parts,
        parts.has_relevant_cha,
    );

    // 8. Whole-program B1 program key (only active for small/medium programs with native_types /
    //    FatStrRegion / SoaPlan candidates; never set on > MAX_FULL_STRPROV_ITEMS builds).
    match ctx.program_b1_key {
        Some(b1_key) => {
            hasher.write(&[1]);
            hasher.write(&b1_key.to_bytes());
        }
        None => hasher.write(&[0]),
    }

    // 9. Unused custom panic-hook folding flag (only when this partition or its imports mention
    //    `std::panicking::has_custom_hook`).
    if !ctx.all_custom_panic_hook_names.is_empty() {
        let mentions_hook = parts
            .part_items
            .iter()
            .chain(parts.import_indices.iter())
            .any(|&idx| {
                let (name, item) = ctx.entries[idx as usize];
                ctx.all_custom_panic_hook_names.contains(name)
                    || item
                        .refs
                        .iter()
                        .any(|r| ctx.all_custom_panic_hook_names.contains(r))
            });
        if mentions_hook {
            hasher.write(&[1, u8::from(ctx.hook_install_reachable)]);
        } else {
            hasher.write(&[0]);
        }
    } else {
        hasher.write(&[0]);
    }

    FullKey::from_hash(hasher.finish())
}

pub(super) fn hash_global_flags(hasher: &mut Hasher128, globals: &GlobalDecisions) {
    let str_prov_tag = match globals.str_prov {
        StrProvState::Primitive => 0u8,
        StrProvState::FatDecoupled => 1u8,
        StrProvState::FatObserved => 2u8,
    };
    let bv_tag = match globals.byte_views {
        ByteViewPlan::ProxyFreeElideScalar => 0u8,
        ByteViewPlan::DirectInline => 1u8,
        ByteViewPlan::RawByteDerefs => 2u8,
        ByteViewPlan::RawByteInitialized => 3u8,
    };
    hasher.write(&[
        str_prov_tag,
        u8::from(globals.fat_str()),
        u8::from(globals.track_panic_unwind()),
        bv_tag,
    ]);
    globals.heap.cache_observable().hash_into(hasher);
    hasher.write(&[
        u8::from(globals.plain_box_only()),
        u8::from(globals.has_int_to_ptr()),
    ]);
}

pub(super) fn hash_own_item(
    hasher: &mut Hasher128,
    item: &LinkItem,
    opts: &Opts,
    load_origins: bool,
) {
    hash_str(hasher, item.name.as_str());
    hash_item_kind(hasher, item.kind);
    hash_str(hasher, &item.crate_name);
    hash_str(hasher, &item.debug_path);
    hash_linkage(hasher, &item.linkage);
    match &item.dts {
        Some(dts) => {
            hasher.write(&[1]);
            let dts_bytes = postcard::to_allocvec(dts).expect("Dts serialization is infallible");
            hash_bytes(hasher, &dts_bytes);
        }
        None => hasher.write(&[0]),
    }

    hasher.write(&(item.refs.len() as u64).to_le_bytes());
    for r in &item.refs {
        hash_str(hasher, r.as_str());
    }

    hasher.write(&(item.zombies.len() as u64).to_le_bytes());
    for z in &item.zombies {
        hash_str(hasher, &z.loc);
        hash_str(hasher, &z.message);
    }

    let offered = is_offered_item(item, opts);
    let has_body = item.jir.has_body();
    hasher.write(&[u8::from(offered)]);
    match item.jir.summary() {
        Some(summary) => {
            hasher.write(&[1]);
            hash_semantic_key(hasher, &summary.key);
            hash_opt_hash(hasher, summary.semantic_hash());
            hash_opt_abi(hasher, summary.abi());
            hasher.write(&summary.class().0.to_le_bytes());
            match summary.decline() {
                Some(decline) => {
                    hasher.write(&[1]);
                    let decline_bytes = postcard::to_allocvec(decline)
                        .expect("Decline serialization is infallible");
                    hash_bytes(hasher, &decline_bytes);
                }
                None => hasher.write(&[0]),
            }
            if load_origins && offered && has_body {
                hash_opt_blob_ref(hasher, summary.origin_blob());
            }
            hash_opt_type_id(hasher, summary.thin().and_then(|thin| thin.drop_glue_ty()));
        }
        None => hasher.write(&[0]),
    }

    // Non-offered items (`!has_body`, e.g. synthesized shims, consts, imports) are never decoded
    // from JIR in Stage 2, so pin CGU S1/S5 checksums ONLY for offered JIR-body items.
    if offered && has_body {
        let obj = backing_object(&item.jir);
        hash_opt_hash(
            hasher,
            obj.and_then(|o| section_checksum(o, SectionId::Interns)),
        );
        if load_origins {
            hash_opt_hash(
                hasher,
                obj.and_then(|o| section_checksum(o, SectionId::Origins)),
            );
        }
    } else {
        hash_str(hasher, &item.js);
        hash_opt_synthesized(hasher, item.synthesized.as_ref());
    }
}

pub(super) fn hash_inline_import_item(hasher: &mut Hasher128, callee: &LinkItem) {
    hasher.write(&[1]);
    hash_item_kind(hasher, callee.kind);
    hash_linkage(hasher, &callee.linkage);
    match callee.jir.summary() {
        Some(summary) => {
            hasher.write(&[1]);
            hash_semantic_key(hasher, &summary.key);
            hash_opt_hash(hasher, summary.semantic_hash());
            hash_opt_abi(hasher, summary.abi());
            hash_opt_type_id(hasher, summary.thin().and_then(|thin| thin.drop_glue_ty()));
        }
        None => hasher.write(&[0]),
    }
    let obj = backing_object(&callee.jir);
    hash_opt_hash(
        hasher,
        obj.and_then(|o| section_checksum(o, SectionId::Interns)),
    );
}

pub(super) fn hash_external_dep_item(
    hasher: &mut Hasher128,
    dep: &LinkItem,
    core_and_alloc_ids: &BTreeSet<u64>,
) {
    hasher.write(&[1]);
    hash_item_kind(hasher, dep.kind);
    hash_str(hasher, &dep.crate_name);
    hash_linkage(hasher, &dep.linkage);
    match dep.jir.summary() {
        Some(summary) => {
            hasher.write(&[1]);
            hash_semantic_key(hasher, &summary.key);
            let has_body = summary.has_body();
            hasher.write(&[u8::from(has_body)]);
            hash_opt_abi(hasher, summary.abi());
            hash_opt_type_id(hasher, summary.thin().and_then(|thin| thin.drop_glue_ty()));

            // For non-inlined, non-stdlib, non-`#[track_caller]`, non-closure functions carrying a
            // matching `PhysicalSummary`, Stage 2 callers observe ONLY interface facts (`key`,
            // `abi`, `arguments`, `result`, `drop_glue_ty`, `crate_name`), never the callee's
            // body. Omitting `semantic_hash` stops body-only edits from cascading misses to
            // non-inlining callers. Statics, vtables, stdlib items (`BodySemantic::Standard`),
            // `#[track_caller]` (`caller_location_def`), closures (`is_zst_closure_receiver`), and
            // items lacking a matching `PhysicalSummary` fail closed via `semantic_hash`.
            let is_stdlib = matches!(dep.crate_name.as_str(), "std" | "mires_std")
                || partition::is_core_or_alloc_item(dep, core_and_alloc_ids);
            let is_plain_fn = dep.kind == ItemKind::Fn
                && has_body
                && !is_stdlib
                && summary.abi().is_some_and(|abi| !abi.caller_location)
                && !dep.debug_path.contains("{{closure}}");
            if is_plain_fn {
                if let Some(phys) = valid_physical(summary) {
                    hasher.write(&[1]);
                    hash_type_id(hasher, phys.result.ty);
                    hasher.write(&(phys.parameters.len() as u64).to_le_bytes());
                    for param in &phys.parameters {
                        hash_type_id(hasher, param.ty);
                    }
                } else {
                    hasher.write(&[2]);
                    hash_opt_hash(hasher, summary.semantic_hash());
                }
            } else {
                hasher.write(&[2]);
                hash_opt_hash(hasher, summary.semantic_hash());
            }
        }
        None => hasher.write(&[0]),
    }
    if dep.kind == ItemKind::Const || !dep.jir.has_body() {
        hash_str(hasher, &dep.js);
        hash_opt_synthesized(hasher, dep.synthesized.as_ref());
    }
}

pub(super) fn section_checksum(object: &Object, section: SectionId) -> Option<Hash128> {
    let target_id = section as u16;
    object
        .sections
        .iter()
        .find(|entry| entry.id == target_id)
        .map(|entry| entry.checksum)
}

pub(super) fn backing_object(jir: &LinkJir) -> Option<&Object> {
    match jir {
        LinkJir::Encoded { object, .. } | LinkJir::EvictedFn { object, .. } => {
            Some(object.as_ref())
        }
        LinkJir::Decoded {
            object: Some(object),
            ..
        } => Some(object.as_ref()),
        LinkJir::Synthesized
        | LinkJir::SummaryOnly { .. }
        | LinkJir::Decoded { object: None, .. } => None,
    }
}

pub(super) fn hash_item_kind(hasher: &mut Hasher128, kind: ItemKind) {
    let tag: u8 = match kind {
        ItemKind::Fn => 0,
        ItemKind::Static => 1,
        ItemKind::Vtable => 2,
        ItemKind::Alloc => 3,
        ItemKind::Const => 4,
        ItemKind::Import => 5,
    };
    hasher.write(&[tag]);
}

pub(super) fn hash_linkage(hasher: &mut Hasher128, linkage: &Linkage) {
    match linkage {
        Linkage::Internal => hasher.write(&[0]),
        Linkage::Fixed { name } => {
            hasher.write(&[1]);
            hash_str(hasher, name.as_str());
        }
        Linkage::Rooted { name } => {
            hasher.write(&[2]);
            hash_str(hasher, name.as_str());
        }
        Linkage::Exported { name, chunk } => {
            hasher.write(&[3]);
            hash_str(hasher, name.as_str());
            match chunk {
                Some(chunk_name) => {
                    hasher.write(&[1]);
                    hash_str(hasher, chunk_name);
                }
                None => hasher.write(&[0]),
            }
        }
    }
}

pub(super) fn hash_item_id(hasher: &mut Hasher128, id: ItemId) {
    hasher.write(&id.definition.crate_id.to_le_bytes());
    hasher.write(&id.definition.local_hash.to_le_bytes());
    hasher.write(&id.instantiation.to_le_bytes());
}

pub(super) fn hash_semantic_key(hasher: &mut Hasher128, key: &SemanticKey) {
    hash_str(hasher, key.link_name.as_str());
    match key.item {
        Some(id) => {
            hasher.write(&[1]);
            hash_item_id(hasher, id);
        }
        None => hasher.write(&[0]),
    }
}

pub(super) fn hash_inline_hint(hasher: &mut Hasher128, hint: InlineHint) {
    let tag: u8 = match hint {
        InlineHint::None => 0,
        InlineHint::Never => 1,
        InlineHint::Hint => 2,
        InlineHint::Always => 3,
    };
    hasher.write(&[tag]);
}

pub(super) fn hash_opt_abi(hasher: &mut Hasher128, abi: Option<AbiSignature>) {
    match abi {
        Some(abi) => {
            hasher.write(&[1]);
            hasher.write(&abi.parameters.to_le_bytes());
            match abi.spread {
                Some(spread) => {
                    hasher.write(&[1]);
                    hasher.write(&spread.local.0.to_le_bytes());
                    hasher.write(&spread.arity.to_le_bytes());
                }
                None => hasher.write(&[0]),
            }
            hasher.write(&[u8::from(abi.caller_location)]);
            hash_inline_hint(hasher, abi.inline);
        }
        None => hasher.write(&[0]),
    }
}

pub(super) fn hash_opt_blob_ref(hasher: &mut Hasher128, blob: Option<BlobRef>) {
    match blob {
        Some(b) => {
            hasher.write(&[1]);
            hasher.write(&b.offset.to_le_bytes());
            hasher.write(&b.clen.to_le_bytes());
            hasher.write(&b.ulen.to_le_bytes());
        }
        None => hasher.write(&[0]),
    }
}

pub(super) fn hash_type_id(hasher: &mut Hasher128, id: TypeId) {
    hasher.write(&id.0.to_le_bytes());
}

pub(super) fn hash_bytes(hasher: &mut Hasher128, bytes: &[u8]) {
    hasher.write(&(bytes.len() as u64).to_le_bytes());
    hasher.write(bytes);
}

pub(super) fn hash_str(hasher: &mut Hasher128, s: &str) {
    hash_bytes(hasher, s.as_bytes());
}

pub(super) fn hash_opt_hash(hasher: &mut Hasher128, digest: Option<Hash128>) {
    match digest {
        Some(h) => {
            hasher.write(&[1]);
            hasher.write(&h.to_bytes());
        }
        None => hasher.write(&[0]),
    }
}

pub(super) fn hash_opt_type_id(hasher: &mut Hasher128, ty: Option<TypeId>) {
    match ty {
        Some(id) => {
            hasher.write(&[1]);
            hash_type_id(hasher, id);
        }
        None => hasher.write(&[0]),
    }
}

pub(super) fn hash_opt_synthesized(hasher: &mut Hasher128, synth: Option<&SynthesizedItem>) {
    match synth {
        Some(SynthesizedItem::AllocShim { params, body }) => {
            hasher.write(&[1]);
            hasher.write(&(params.len() as u64).to_le_bytes());
            for param in params {
                hash_str(hasher, param);
            }
            match body {
                AllocShimBody::Empty => hasher.write(&[0]),
                AllocShimBody::Runtime { member, returns } => {
                    hasher.write(&[1]);
                    hash_str(hasher, member);
                    hasher.write(&[u8::from(*returns)]);
                }
                AllocShimBody::Forward { callee, returns } => {
                    hasher.write(&[2]);
                    hash_str(hasher, callee.as_str());
                    hasher.write(&[u8::from(*returns)]);
                }
            }
        }
        Some(SynthesizedItem::ExternImport {
            exported_name,
            module,
        }) => {
            hasher.write(&[2]);
            hash_str(hasher, exported_name);
            hash_str(hasher, module);
        }
        Some(SynthesizedItem::GlobalAsmPoison { message }) => {
            hasher.write(&[3]);
            hash_str(hasher, message);
        }
        None => hasher.write(&[0]),
    }
}
