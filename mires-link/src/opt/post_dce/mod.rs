//! Whole-program post-DCE / pre-lowering SSA cleanup passes.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::semantic::ItemId;

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{AbiRewritten, VerifiedFunc};
use crate::link::compile::phase_c_cache::PhaseCAnalysesMemCache;
use crate::link::compile::InstalledStrRegion;
use crate::lower::js::host::ItemIndex;
use crate::opts::Opts;
use crate::plan::native_types::ReprOutcome;

mod caller_loc;
mod const_params;
mod f64_display;
pub(crate) mod panic_hook;
mod panic_info;
mod scan;
#[cfg(test)]
mod tests;
mod two_way_searcher;

pub(crate) use panic_hook::{
    fold_unused_custom_panic_hook, fold_unused_custom_panic_hook_in_funcs,
    fold_unused_custom_panic_hook_in_funcs_for,
};
pub(crate) use scan::CachedPostDceFnScan;

use caller_loc::{
    rewrite_stripped_caller_loc_sites, strip_dead_caller_location_params,
    strip_unused_trailing_loc_param,
};
use const_params::propagate_uniform_const_scalar_params;
use f64_display::lower_unpadded_f64_display_to_string;
use panic_info::{strip_dead_panic_info_location, zero_panic_info_location_in_func};
use two_way_searcher::simplify_unread_two_way_searcher_new;

pub(crate) struct PostDceOutcome {
    pub(crate) updated_items: Option<ItemIndex>,
    pub(crate) updated_repr_bodies: Option<BTreeMap<JsName, crate::plan::native_types::NativeBody>>,
    pub(crate) stripped_loc_items: BTreeSet<ItemId>,
    pub(crate) stripped_panic_info_location: bool,
    /// Exact set of functions whose `VerifiedFunc` in `funcs` was mutated in place by `post_dce`.
    pub(crate) mutated_funcs: BTreeSet<JsName>,
}

/// Whole-program `post_dce` snapshot cached in [`PhaseCAnalysesMemCache`] to enable fail-closed
/// O(|changed_fns|) reuse on 1-line edits (skipping whole-program reachability BFS, all 5
/// sub-pass scans, and unchanged function re-verification).
#[derive(Clone, Debug)]
pub(crate) struct PostDceSnapshot {
    pub(crate) fn_digests: BTreeMap<JsName, Hash128>,
    pub(crate) fn_scan_hashes: BTreeMap<JsName, Hash128>,
    pub(crate) updated_items: Option<ItemIndex>,
    pub(crate) updated_repr_bodies: Option<BTreeMap<JsName, crate::plan::native_types::NativeBody>>,
    pub(crate) stripped_loc_items: BTreeSet<ItemId>,
    pub(crate) stripped_panic_info_location: bool,
    /// Exact post-`post_dce` verified functions ONLY for functions mutated by `post_dce`.
    pub(crate) mutated_fn_outputs: BTreeMap<JsName, Arc<VerifiedFunc<AbiRewritten>>>,
    /// Pre-`post_dce` raw-ID-sensitive body hashes for every function in `mutated_fn_outputs`,
    /// guaranteeing cached `VerifiedFunc` outputs are never installed into a renumbered `Interns`.
    pub(crate) mutated_fn_raw_digests: BTreeMap<JsName, Hash128>,
    /// Functions mutated by any pass other than `caller_loc` call-site rewriting (`panic_info`,
    /// `caller_loc` param strip, `two_way_searcher`, `f64_display`, `const_params`), plus any
    /// closed internal callee eligible for `const_params` propagation. Any changed function in
    /// this set fails closed to full `post_dce`.
    pub(crate) non_callsite_mutated_or_eligible: BTreeSet<JsName>,
    /// Verified `<f64 as core::fmt::Display>::fmt` items discovered in Pass 4.
    pub(crate) f64_fmt_items: BTreeSet<ItemId>,
}

impl PostDceSnapshot {
    pub(crate) fn estimate_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>()
            .saturating_add(self.fn_digests.len().saturating_mul(64))
            .saturating_add(self.fn_scan_hashes.len().saturating_mul(64))
            .saturating_add(self.mutated_fn_raw_digests.len().saturating_mul(64))
            .saturating_add(self.stripped_loc_items.len().saturating_mul(32))
            .saturating_add(
                self.non_callsite_mutated_or_eligible
                    .len()
                    .saturating_mul(48),
            )
            .saturating_add(self.f64_fmt_items.len().saturating_mul(32))
            .saturating_add(
                self.updated_items
                    .as_ref()
                    .map_or(0, |m| m.len().saturating_mul(128)),
            )
            .saturating_add(
                self.updated_repr_bodies
                    .as_ref()
                    .map_or(0, |m| m.len().saturating_mul(512)),
            );
        for vf in self.mutated_fn_outputs.values() {
            let f = vf.as_func();
            total = total.saturating_add(
                256usize
                    .saturating_add(f.blocks.len().saturating_mul(256))
                    .saturating_add(f.values.len().saturating_mul(32))
                    .saturating_add(f.cells.len().saturating_mul(32)),
            );
        }
        total.max(256)
    }
}

/// Inputs to [`optimize_whole_program_post_dce`].
pub(crate) struct PostDceInput<'a> {
    pub(crate) table: &'a BTreeMap<JsName, LinkItem>,
    pub(crate) live: &'a BTreeSet<JsName>,
    pub(crate) items: &'a ItemIndex,
    pub(crate) repr: &'a ReprOutcome,
    pub(crate) str_region: &'a InstalledStrRegion,
    pub(crate) opts: &'a Opts,
    pub(crate) can_use_native_string: &'a dyn Fn(&JsName) -> bool,
    /// Items whose `$loc` parameter must stay pinned during `post_dce` (e.g. items touched by a
    /// speculative ThinLTO ABI plan that stripped caller locations, so a later ABI rollback cannot
    /// desynchronize `post_dce`'s stripped-caller-location decisions from restored `PreAbi` bodies).
    pub(crate) pinned_loc_items: Option<&'a BTreeSet<ItemId>>,
}

fn item_index_crate_is_core(items: &ItemIndex, crate_id: u64) -> bool {
    if items.is_empty() {
        return true;
    }
    let lo = mires_object::jir::semantic::ItemId {
        definition: mires_object::jir::semantic::DefinitionId {
            crate_id,
            local_hash: 0,
        },
        instantiation: 0,
    };
    let hi = mires_object::jir::semantic::ItemId {
        definition: mires_object::jir::semantic::DefinitionId {
            crate_id,
            local_hash: u64::MAX,
        },
        instantiation: u128::MAX,
    };
    items
        .range(lo..=hi)
        .next()
        .is_some_and(|(_, entry)| entry.is_core)
}

fn field_key_name(
    interns: &crate::jir::Interns,
    key: mires_object::jir::types::FieldKey,
) -> Option<&str> {
    match key {
        mires_object::jir::types::FieldKey::Name(id) => interns.str(id),
        _ => None,
    }
}

fn is_ptr_to_any(
    types: &crate::jir::TypeTable,
    ty: mires_object::jir::TypeId,
    targets: &BTreeSet<mires_object::jir::TypeId>,
) -> bool {
    let peeled = types.peeled(ty);
    match types.get(peeled).map(|d| &d.kind) {
        Some(
            mires_object::jir::types::TypeKind::Reference { pointee, .. }
            | mires_object::jir::types::TypeKind::RawPointer { pointee, .. },
        ) => targets.contains(&types.peeled(*pointee)),
        _ => false,
    }
}

fn type_matches_or_ptr(
    types: &crate::jir::TypeTable,
    ty: mires_object::jir::TypeId,
    targets: &BTreeSet<mires_object::jir::TypeId>,
) -> bool {
    targets.contains(&types.peeled(ty)) || is_ptr_to_any(types, ty, targets)
}

fn proj_path_reads_target_field(
    types: &crate::jir::TypeTable,
    mut cur_ty: mires_object::jir::TypeId,
    path: &[mires_jir_ssa::repr::Proj],
    target_fields: &BTreeMap<mires_object::jir::TypeId, BTreeSet<u32>>,
) -> bool {
    use mires_jir_ssa::repr::Proj;
    for step in path {
        match *step {
            Proj::Deref => {
                let Some(pt) = types.pointee(cur_ty) else {
                    return true;
                };
                cur_ty = pt;
            }
            Proj::Field { field, ty } => {
                let peeled = types.peeled(cur_ty);
                if target_fields
                    .get(&peeled)
                    .is_some_and(|fs| fs.contains(&field))
                {
                    return true;
                }
                cur_ty = ty;
            }
            Proj::Downcast { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                let elem = match types.get(types.peeled(cur_ty)).map(|d| &d.kind) {
                    Some(
                        mires_object::jir::types::TypeKind::Array { element, .. }
                        | mires_object::jir::types::TypeKind::Slice(element),
                    ) => *element,
                    _ => return true,
                };
                cur_ty = elem;
            }
        }
    }
    false
}

fn is_all_live_fns_complete(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    repr: &ReprOutcome,
) -> bool {
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn {
            continue;
        }
        if repr.bodies.contains_key(name) || item.crate_name == "generated" {
            continue;
        }
        if !funcs.get(name).is_some_and(Result::is_ok) || item.jir.interns().is_none() {
            return false;
        }
    }
    true
}

fn collect_non_intercepted_fn_refs(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    repr: &ReprOutcome,
    scans: &BTreeMap<JsName, Arc<CachedPostDceFnScan>>,
) -> BTreeSet<mires_object::jir::semantic::ItemId> {
    use mires_object::jir::semantic::ItemId;

    let mut refs: BTreeSet<ItemId> = BTreeSet::new();
    let mut name_to_item: BTreeMap<JsName, ItemId> = BTreeMap::new();
    for (&id, entry) in items {
        name_to_item.insert(JsName::new(entry.name.clone()), id);
    }
    for name in live {
        if funcs.get(name).is_some_and(Result::is_ok) {
            continue;
        }
        if let Some(body) = repr.bodies.get(name) {
            for ident in crate::analysis::reach::native_body_idents(body) {
                if let Some(&dep_id) = name_to_item.get(ident.as_str()) {
                    refs.insert(dep_id);
                }
            }
            continue;
        }
        if let Some(item) = table.get(name) {
            for dep in &item.refs {
                if let Some(&dep_id) = name_to_item.get(dep) {
                    refs.insert(dep_id);
                }
            }
        }
    }
    for (name, res) in funcs {
        if !live.contains(name) || !res.is_ok() {
            continue;
        }
        let Some(scan) = scans.get(name) else {
            continue;
        };
        refs.extend(scan.const_fn_items.iter().copied());
        refs.extend(scan.cast_fn_def_items.iter().copied());
        refs.extend(scan.intrinsic_fallback_items.iter().copied());
    }
    refs
}

fn compute_post_o_ir_live_set_from_scans(
    table: &BTreeMap<JsName, LinkItem>,
    repr: &ReprOutcome,
    base_live: &BTreeSet<JsName>,
    opts: &Opts,
    scans: &BTreeMap<JsName, Arc<CachedPostDceFnScan>>,
) -> BTreeSet<JsName> {
    use crate::plan::flat_common::{expand_non_fn_or_fallback_refs, is_replaced_boundary_stub};

    let seeds: Vec<JsName> = crate::analysis::reach::root_seeds(table, opts.roots(), true)
        .into_iter()
        .filter(|name| base_live.contains(name))
        .collect();
    if seeds.is_empty() {
        return base_live.clone();
    }

    let mut visited: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: VecDeque<JsName> = VecDeque::new();
    for seed in seeds {
        if visited.insert(seed.clone()) {
            queue.push_back(seed);
        }
    }

    while let Some(name) = queue.pop_front() {
        let mut enqueue_str = |sym: &str| {
            if let Some(live_name) = base_live.get(sym) {
                if visited.insert(live_name.clone()) {
                    queue.push_back(live_name.clone());
                }
            }
        };

        if let Some(repr_body) = repr.bodies.get(&name) {
            for ident in crate::analysis::reach::native_body_idents(repr_body) {
                enqueue_str(ident.as_str());
            }
            continue;
        }
        let Some(item) = table.get(&name) else {
            continue;
        };
        if item.kind == ItemKind::Fn && !is_replaced_boundary_stub(item) {
            if let Some(scan) = scans.get(&name) {
                for edge in &scan.post_o_edges {
                    enqueue_str(edge.as_str());
                }
                continue;
            }
        }
        expand_non_fn_or_fallback_refs(item, &mut enqueue_str);
    }

    visited
}

/// Whole-program post-DCE cleanup over the complete live `funcs` map:
/// 1. Zeroes dead `core::panic::PanicInfo.location` stores when no live function reads/escapes it.
/// 2. Strips dead trailing `$loc` (`caller_location`) parameters and call-site arguments across
///    a fixed point over all live functions (including transparent `$h2b` adapters).
/// 3. Simplifies `core::str::pattern::TwoWaySearcher::new` when its algorithmic fields
///    (`crit_pos`, `crit_pos_back`, `period`, `byteset`) have zero live reads.
/// 4. Lowers unpadded `<f64 as core::fmt::Display>::fmt` into a freshly-empty `String` cell
///    directly to `StandardOperation::F64SpecToString`.
/// 5. Propagates all-callers-equal scalar constant arguments into closed internal callees
///    (e.g. `is_f32` into `mires_pad_float` -> `MiresFmtF64Parts`/`MiresFmtF32Parts`).
pub(crate) fn optimize_whole_program_post_dce(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    input: PostDceInput<'_>,
) -> PostDceOutcome {
    optimize_whole_program_post_dce_inner(funcs, input, None)
}

/// Cached, incremental entry point for Phase C whole-program post-DCE cleanup.
pub(crate) fn optimize_whole_program_post_dce_cached(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    input: PostDceInput<'_>,
    fn_digest: impl Fn(&JsName) -> Option<Hash128> + Sync,
    fn_raw_digest: impl Fn(&JsName) -> Option<Hash128> + Sync,
    cache: &PhaseCAnalysesMemCache,
) -> PostDceOutcome {
    optimize_whole_program_post_dce_inner(funcs, input, Some((&fn_digest, &fn_raw_digest, cache)))
}

pub(super) type PostDceCacheCtx<'a> = (
    &'a (dyn Fn(&JsName) -> Option<Hash128> + Sync),
    &'a PhaseCAnalysesMemCache,
);

type PostDceSnapshotCacheCtx<'a> = (
    &'a (dyn Fn(&JsName) -> Option<Hash128> + Sync),
    &'a (dyn Fn(&JsName) -> Option<Hash128> + Sync),
    &'a PhaseCAnalysesMemCache,
);

/// Attempts to apply a validated Layer-1 `PostDceSnapshot` without installing any cached
/// `VerifiedFunc` whose raw `Interns` IDs (`StrId`/`BytesId`/`SourceFactId`) shifted across
/// recompilation. Callsite-only `$loc` rewrites with shifted raw IDs are re-applied locally
/// against current `interns`; non-callsite mutations with shifted raw IDs fail closed (`None`)
/// before `funcs` is mutated.
fn try_apply_post_dce_snapshot(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    snapshot: &PostDceSnapshot,
    fn_raw_digest: &(dyn Fn(&JsName) -> Option<Hash128> + Sync),
    changed_live: &BTreeSet<JsName>,
    changed_scans: &[(JsName, Arc<CachedPostDceFnScan>)],
    cache: &PhaseCAnalysesMemCache,
) -> Option<PostDceOutcome> {
    let mut cached_installs: Vec<(&JsName, &Arc<VerifiedFunc<AbiRewritten>>)> =
        Vec::with_capacity(snapshot.mutated_fn_outputs.len());
    let mut local_loc_rewrites: Vec<(JsName, VerifiedFunc<AbiRewritten>)> = Vec::new();

    for (mname, mv) in &snapshot.mutated_fn_outputs {
        if changed_live.contains(mname) {
            continue;
        }
        let raw_matches = snapshot
            .mutated_fn_raw_digests
            .get(mname)
            .is_some_and(|&snap_raw| fn_raw_digest(mname) == Some(snap_raw));
        if raw_matches {
            cached_installs.push((mname, mv));
            continue;
        }
        // Raw IDs shifted (e.g. edited CGU recompiled with renumbered `StrId`s). If this function
        // was mutated strictly by `$loc` call-site stripping, re-apply that rewrite directly on
        // the current `VerifiedFunc` against its current `Interns`; otherwise fail closed!
        if snapshot.non_callsite_mutated_or_eligible.contains(mname)
            || snapshot.stripped_loc_items.is_empty()
        {
            return None;
        }
        let interns = table.get(mname).and_then(|it| it.jir.interns())?;
        let vf = funcs.get(mname)?.as_ref().ok()?;
        let Ok((verified, true, _)) = vf.clone().try_pass_tracked_with_interns(interns, |fm| {
            rewrite_stripped_caller_loc_sites(fm.raw_mut(), &snapshot.stripped_loc_items)
        }) else {
            return None;
        };
        local_loc_rewrites.push((mname.clone(), verified));
    }

    if !snapshot.stripped_loc_items.is_empty() {
        for (name, scan) in changed_scans {
            let needs_rewrite = scan
                .tracked_direct_call_callees
                .iter()
                .any(|id| snapshot.stripped_loc_items.contains(id));
            if !needs_rewrite {
                continue;
            }
            let interns = table.get(name).and_then(|it| it.jir.interns())?;
            let vf = funcs.get(name)?.as_ref().ok()?;
            match vf.clone().try_pass_tracked_with_interns(interns, |fm| {
                rewrite_stripped_caller_loc_sites(fm.raw_mut(), &snapshot.stripped_loc_items)
            }) {
                Ok((verified, true, _)) => local_loc_rewrites.push((name.clone(), verified)),
                Ok((_, false, _)) => {}
                Err(_) => return None,
            }
        }
    }

    let mut mutated_funcs = BTreeSet::new();
    for (mname, mv) in cached_installs {
        funcs.insert(mname.clone(), Ok((**mv).clone()));
        mutated_funcs.insert(mname.clone());
    }
    for (name, verified) in local_loc_rewrites {
        funcs.insert(name.clone(), Ok(verified));
        mutated_funcs.insert(name);
    }
    cache.record_post_dce_snapshot_hit();
    Some(PostDceOutcome {
        updated_items: snapshot.updated_items.clone(),
        updated_repr_bodies: snapshot.updated_repr_bodies.clone(),
        stripped_loc_items: snapshot.stripped_loc_items.clone(),
        stripped_panic_info_location: snapshot.stripped_panic_info_location,
        mutated_funcs,
    })
}

fn hash_post_dce_str_lp(h: &mut Hasher128, s: &str) {
    h.write(&(s.len() as u64).to_le_bytes());
    h.write(s.as_bytes());
}

fn hash_post_dce_item_id(h: &mut Hasher128, id: ItemId) {
    h.write(&id.definition.crate_id.to_le_bytes());
    h.write(&id.definition.local_hash.to_le_bytes());
    h.write(&id.instantiation.to_le_bytes());
}

fn non_fn_ty_reaches_pi_or_tw(
    interns: &crate::jir::Interns,
    root_ty: mires_object::jir::TypeId,
) -> (bool, bool) {
    use mires_object::jir::types::{TypeWalk, WellKnownAdt};
    let mut hits_pi = false;
    let mut hits_tw = false;
    interns
        .types
        .visit_types(root_ty, TypeWalk::ThroughPointers, &mut |t| {
            let peeled = interns.types.peeled(t);
            if let Some(wk) = interns.types.get(peeled).and_then(|d| d.well_known()) {
                match wk {
                    WellKnownAdt::PanicInfo => hits_pi = true,
                    WellKnownAdt::TwoWaySearcher => hits_tw = true,
                    _ => {}
                }
            }
        });
    (hits_pi, hits_tw)
}

fn compute_post_dce_env_digest(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    input: &PostDceInput<'_>,
    complete: bool,
) -> Hash128 {
    use mires_object::jir::semantic::Body;

    let PostDceInput {
        table,
        live,
        items,
        repr,
        str_region,
        opts,
        can_use_native_string,
        pinned_loc_items,
    } = *input;

    let mut h = Hasher128::new();
    h.write(b"mires.phase_c.post_dce_env.v2\0");
    h.write(&crate::link::partition::cache::exe_fingerprint().to_bytes());
    h.write(&[
        u8::from(complete),
        u8::from(opts.is_optimized()),
        u8::from(str_region.has_fat_items()),
    ]);
    h.write(&(opts.roots().len() as u64).to_le_bytes());
    for r in opts.roots() {
        hash_post_dce_str_lp(&mut h, r);
    }
    if let Some(pinned) = pinned_loc_items {
        h.write(&[1]);
        h.write(&(pinned.len() as u64).to_le_bytes());
        for &id in pinned {
            hash_post_dce_item_id(&mut h, id);
        }
    } else {
        h.write(&[0]);
    }
    if let InstalledStrRegion::HostUtf16Partition(active) = str_region {
        h.write(&[1]);
        h.write(&(active.host_call_retargets.len() as u64).to_le_bytes());
        for (&callee_id, adapter_name) in &active.host_call_retargets {
            hash_post_dce_item_id(&mut h, callee_id);
            hash_post_dce_str_lp(&mut h, adapter_name.as_str());
        }
    } else {
        h.write(&[0]);
    }

    h.write(&(items.len() as u64).to_le_bytes());
    for (&id, entry) in items {
        hash_post_dce_item_id(&mut h, id);
        hash_post_dce_str_lp(&mut h, &entry.name);
        match entry.params {
            Some(p) => {
                h.write(&[1]);
                h.write(&(p as u64).to_le_bytes());
            }
            None => h.write(&[0]),
        }
        h.write(&[u8::from(entry.caller_location), u8::from(entry.is_core)]);
        match entry.caller_location_def {
            Some(def) => {
                h.write(&[1]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
            }
            None => h.write(&[0]),
        }
        match entry.standard {
            Some(op) => {
                h.write(&[1]);
                h.write(&(op as u16).to_le_bytes());
            }
            None => h.write(&[0]),
        }
    }

    h.write(&(repr.bodies.len() as u64).to_le_bytes());
    for (name, body) in &repr.bodies {
        hash_post_dce_str_lp(&mut h, name.as_str());
        h.write(&(body.parameters.len() as u64).to_le_bytes());
        for p in &body.parameters {
            hash_post_dce_str_lp(&mut h, p);
        }
        h.write(&(body.statements.len() as u64).to_le_bytes());
        for stmt in &body.statements {
            crate::link::compile::fn_cache::hash_stmt_canonical(stmt, &mut h);
        }
    }

    // Cover `build_vtable_ref_map(table)` (iterates all `ItemKind::Vtable` in `table`).
    for (name, item) in table {
        if item.kind != ItemKind::Vtable {
            continue;
        }
        hash_post_dce_str_lp(&mut h, name.as_str());
        if let Some(vt) = item.jir.body().and_then(Body::as_vtable) {
            h.write(&[1]);
            h.write(&vt.concrete.0.to_le_bytes());
            match vt.trait_ref {
                Some(key) => {
                    h.write(&[1]);
                    h.write(&key.def.crate_id.to_le_bytes());
                    h.write(&key.def.local_hash.to_le_bytes());
                    h.write(&key.args_hash.to_le_bytes());
                }
                None => h.write(&[0]),
            }
        } else {
            h.write(&[0]);
        }
    }

    h.write(&(live.len() as u64).to_le_bytes());
    for name in live {
        hash_post_dce_str_lp(&mut h, name.as_str());
        let Some(item) = table.get(name) else {
            h.write(&[0]);
            continue;
        };
        let is_ok_fn = item.kind == ItemKind::Fn
            && item.jir.interns().is_some()
            && funcs.get(name).is_some_and(Result::is_ok);
        h.write(&[
            if is_ok_fn { 1 } else { 2 },
            item.kind as u8,
            u8::from(item.linkage.is_root()),
            u8::from(item.linkage.is_exported()),
        ]);
        hash_post_dce_str_lp(&mut h, &item.crate_name);
        hash_post_dce_str_lp(&mut h, &item.debug_path);
        if is_ok_fn {
            h.write(&[
                u8::from(crate::plan::flat_common::is_replaced_boundary_stub(item)),
                u8::from(can_use_native_string(name)),
            ]);
            let deps_h = scan::hash_item_refs_and_deps(item);
            h.write(&deps_h.to_bytes());
        } else {
            h.write(&(item.refs.len() as u64).to_le_bytes());
            for r in &item.refs {
                hash_post_dce_str_lp(&mut h, r.as_str());
            }
            match (item.jir.body(), item.jir.interns()) {
                (Some(Body::Static(s)), Some(interns)) => {
                    let (pi, tw) = non_fn_ty_reaches_pi_or_tw(interns, s.ty);
                    h.write(&[1, u8::from(pi), u8::from(tw)]);
                    h.write(&s.ty.0.to_le_bytes());
                    let mut const_fns = BTreeSet::new();
                    caller_loc::collect_const_tree_fn_items(&s.init, &mut const_fns);
                    h.write(&(const_fns.len() as u64).to_le_bytes());
                    for id in const_fns {
                        hash_post_dce_item_id(&mut h, id);
                    }
                }
                (Some(Body::Vtable(v)), Some(interns)) => {
                    let (pi, tw) = non_fn_ty_reaches_pi_or_tw(interns, v.concrete);
                    h.write(&[2, u8::from(pi), u8::from(tw)]);
                    h.write(&v.concrete.0.to_le_bytes());
                }
                (Some(Body::Function(_)), Some(_)) => h.write(&[3]),
                (None, Some(_)) => h.write(&[4]),
                (_, None) => h.write(&[5]),
            }
        }
    }
    h.finish()
}

#[expect(
    clippy::too_many_lines,
    reason = "Phase C post_dce driver coordinating Layer-1 PostDceSnapshot and 5 cleanup passes"
)]
fn optimize_whole_program_post_dce_inner(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    input: PostDceInput<'_>,
    cache_ctx: Option<PostDceSnapshotCacheCtx<'_>>,
) -> PostDceOutcome {
    let PostDceInput {
        table,
        live,
        items,
        repr,
        str_region,
        opts,
        can_use_native_string,
        pinned_loc_items,
    } = input;
    let complete = is_all_live_fns_complete(table, live, funcs, repr);

    // Layer-1 fast path: check `PostDceSnapshot` BEFORE building `InternsMetaMap`, `vtable_map`,
    // per-function scan maps, or post-O reachability BFS.
    let mut snapshot_env_and_digests: Option<(Hash128, BTreeMap<JsName, Hash128>)> = None;
    if let Some((fn_digest, fn_raw_digest, cache)) = cache_ctx {
        let all_funcs_live = funcs.keys().all(|k| live.contains(k));
        if all_funcs_live {
            let mut cur_fn_digests: BTreeMap<JsName, Hash128> = BTreeMap::new();
            let mut all_have_digests = true;
            for (name, res) in funcs.iter() {
                if !res.is_ok() {
                    continue;
                }
                if table.get(name).and_then(|it| it.jir.interns()).is_none() {
                    all_have_digests = false;
                    break;
                }
                let Some(d) = fn_digest(name) else {
                    all_have_digests = false;
                    break;
                };
                cur_fn_digests.insert(name.clone(), d);
            }
            if all_have_digests {
                let env_digest = compute_post_dce_env_digest(funcs, &input, complete);
                if let Some(snapshot) = cache.get_post_dce_snapshot(env_digest) {
                    if snapshot.fn_digests.len() == cur_fn_digests.len() {
                        let mut keys_match = true;
                        let mut changed: Vec<(JsName, Hash128)> = Vec::new();
                        for ((cur_name, &cur_d), (snap_name, &snap_d)) in
                            cur_fn_digests.iter().zip(snapshot.fn_digests.iter())
                        {
                            if cur_name != snap_name {
                                keys_match = false;
                                break;
                            }
                            if cur_d != snap_d {
                                changed.push((cur_name.clone(), cur_d));
                            }
                        }
                        if keys_match {
                            if changed.is_empty() {
                                let empty_changed = BTreeSet::new();
                                if let Some(out) = try_apply_post_dce_snapshot(
                                    table,
                                    funcs,
                                    &snapshot,
                                    fn_raw_digest,
                                    &empty_changed,
                                    &[],
                                    cache,
                                ) {
                                    return out;
                                }
                            } else if changed.len() <= 64 {
                                let pre_ok = changed.iter().all(|(name, _)| {
                                    !snapshot.non_callsite_mutated_or_eligible.contains(name)
                                        && funcs.get(name).is_some_and(|r| {
                                            r.as_ref().is_ok_and(|vf| {
                                                !snapshot.stripped_loc_items.contains(&vf.item)
                                                    && !snapshot.f64_fmt_items.contains(&vf.item)
                                            })
                                        })
                                });
                                if pre_ok {
                                    let changed_live: BTreeSet<JsName> =
                                        changed.iter().map(|(n, _)| n.clone()).collect();
                                    let small_meta =
                                        scan::InternsMetaMap::build(table, &changed_live);
                                    let needs_vtables = complete
                                        && changed.iter().any(|(name, _)| {
                                            funcs.get(name).is_some_and(|r| {
                                                r.as_ref().is_ok_and(|vf| {
                                                    scan::func_has_ptr_coercion(vf.as_func())
                                                })
                                            })
                                        });
                                    let lazy_vtables = needs_vtables.then(|| {
                                        crate::analysis::byte_views::build_vtable_ref_map(table)
                                    });
                                    let empty_vtables: scan::VtableRefMap<'_> = BTreeMap::new();
                                    let vtable_pair = complete.then(|| {
                                        let vt = lazy_vtables.as_ref().unwrap_or(&empty_vtables);
                                        (vt, scan::compute_vtable_map_digest(vt))
                                    });

                                    let mut delta_ok = true;
                                    let mut changed_scans: Vec<(JsName, Arc<CachedPostDceFnScan>)> =
                                        Vec::with_capacity(changed.len());
                                    let mut to_insert = Vec::new();
                                    for (name, fn_d) in &changed {
                                        let (Some(item), Some(Ok(vf))) =
                                            (table.get(name), funcs.get(name))
                                        else {
                                            delta_ok = false;
                                            break;
                                        };
                                        let Some(interns) = item.jir.interns() else {
                                            delta_ok = false;
                                            break;
                                        };
                                        let Some(meta) = small_meta.get(interns) else {
                                            delta_ok = false;
                                            break;
                                        };
                                        let mode_bits = u8::from(!meta.pi_tys.is_empty())
                                            | (u8::from(!meta.tw_tys.is_empty()) << 1)
                                            | (u8::from(complete) << 2)
                                            | (u8::from(complete) << 3);
                                        let key = scan::post_dce_local_cache_key(*fn_d, mode_bits);
                                        let vt_digest = vtable_pair.map(|(_, d)| d);
                                        let cached = cache.get_post_dce_local_batch(&[key]);
                                        let scan = match cached.into_iter().next().flatten().filter(
                                            |s| {
                                                s.flags.has(
                                                    scan::PostDceScanFlags::POST_O_REPLACED_STUB,
                                                ) == crate::plan::flat_common::is_replaced_boundary_stub(
                                                    item,
                                                ) && s
                                                    .post_o_vtable_digest
                                                    .is_none_or(|d| Some(d) == vt_digest)
                                                    && s.post_o_item_deps_digest.is_none_or(|d| {
                                                        d == scan::hash_item_refs_and_deps(item)
                                                    })
                                            },
                                        ) {
                                            Some(hit) => hit,
                                            None => {
                                                let computed =
                                                    Arc::new(scan::extract_post_dce_fn_scan(
                                                        item,
                                                        vf,
                                                        interns,
                                                        meta,
                                                        scan::ExtractPostDceOpts {
                                                            vtables: vtable_pair,
                                                            check_tw_dce: complete,
                                                        },
                                                    ));
                                                to_insert.push((key, Arc::clone(&computed)));
                                                computed
                                            }
                                        };
                                        if snapshot.fn_scan_hashes.get(name)
                                            != Some(&scan.scan_content_hash)
                                            || (snapshot.stripped_panic_info_location
                                                && scan
                                                    .flags
                                                    .has(scan::PostDceScanFlags::PI_WRITES_LOC))
                                            || scan
                                                .flags
                                                .has(scan::PostDceScanFlags::TW_SIG_USES_TW)
                                            || scan.tw_dce_would_change == Some(true)
                                            || scan
                                                .flags
                                                .has(scan::PostDceScanFlags::IS_F64_DISPLAY_SIG)
                                            || scan
                                                .direct_callee_items
                                                .iter()
                                                .any(|id| snapshot.f64_fmt_items.contains(id))
                                        {
                                            delta_ok = false;
                                            break;
                                        }
                                        changed_scans.push((name.clone(), scan));
                                    }
                                    if !to_insert.is_empty() {
                                        cache.insert_post_dce_local_batch(to_insert);
                                    }
                                    if delta_ok {
                                        if let Some(out) = try_apply_post_dce_snapshot(
                                            table,
                                            funcs,
                                            &snapshot,
                                            fn_raw_digest,
                                            &changed_live,
                                            &changed_scans,
                                            cache,
                                        ) {
                                            return out;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                snapshot_env_and_digests = Some((env_digest, cur_fn_digests));
            }
        }
    }

    let scan_cache_ctx: Option<PostDceCacheCtx<'_>> =
        cache_ctx.map(|(fn_digest, _, cache)| (fn_digest, cache));
    let interns_meta = scan::InternsMetaMap::build(table, live);
    let vtable_map = complete.then(|| crate::analysis::byte_views::build_vtable_ref_map(table));
    let vtable_pair = vtable_map
        .as_ref()
        .map(|vt| (vt, scan::compute_vtable_map_digest(vt)));
    let mut scans = scan::build_post_dce_fn_scans(
        table,
        live,
        funcs,
        &interns_meta,
        vtable_pair,
        complete,
        scan_cache_ctx,
    );
    let initial_scan_hashes: Option<BTreeMap<JsName, Hash128>> =
        snapshot_env_and_digests.as_ref().map(|_| {
            scans
                .iter()
                .map(|(n, s)| (n.clone(), s.scan_content_hash))
                .collect()
        });

    let mut post_live = if complete {
        compute_post_o_ir_live_set_from_scans(table, repr, live, opts, &scans)
    } else {
        live.clone()
    };
    if let InstalledStrRegion::HostUtf16Partition(active) = str_region {
        for (&callee_id, adapter_name) in &active.host_call_retargets {
            if items
                .get(&callee_id)
                .is_some_and(|e| post_live.contains(e.name.as_str()))
                && live.contains(adapter_name)
            {
                post_live.insert(adapter_name.clone());
            }
        }
    }

    let mut mutated_funcs: BTreeSet<JsName> = BTreeSet::new();
    let mut non_callsite_mutated_or_eligible: BTreeSet<JsName> = BTreeSet::new();
    let mut pi_mutated: BTreeSet<JsName> = BTreeSet::new();
    let stripped_panic_info_location = if complete {
        strip_dead_panic_info_location(
            table,
            &post_live,
            funcs,
            opts,
            &interns_meta,
            &mut scans,
            complete,
            &mut pi_mutated,
        )
    } else {
        false
    };
    mutated_funcs.extend(pi_mutated.iter().cloned());
    non_callsite_mutated_or_eligible.extend(pi_mutated);

    let mut param_stripped_fns: BTreeSet<JsName> = BTreeSet::new();
    let (updated_items, updated_repr_bodies, stripped_loc_items) =
        strip_dead_caller_location_params(
            table,
            &post_live,
            funcs,
            items,
            repr,
            str_region,
            opts,
            pinned_loc_items,
            &interns_meta,
            &mut scans,
            complete,
            &mut mutated_funcs,
            &mut param_stripped_fns,
        );
    non_callsite_mutated_or_eligible.extend(param_stripped_fns);

    let effective_items = updated_items.as_ref().unwrap_or(items);
    let bstr_unconditional = !str_region.has_fat_items();
    if complete {
        let mut tw_mutated: BTreeSet<JsName> = BTreeSet::new();
        simplify_unread_two_way_searcher_new(
            table,
            &post_live,
            funcs,
            effective_items,
            repr,
            bstr_unconditional,
            opts,
            &interns_meta,
            &mut scans,
            &mut tw_mutated,
        );
        mutated_funcs.extend(tw_mutated.iter().cloned());
        non_callsite_mutated_or_eligible.extend(tw_mutated);
    }
    let mut f64_mutated: BTreeSet<JsName> = BTreeSet::new();
    let f64_fmt_items = lower_unpadded_f64_display_to_string(
        table,
        &post_live,
        funcs,
        effective_items,
        can_use_native_string,
        &interns_meta,
        &mut scans,
        &mut f64_mutated,
    );
    mutated_funcs.extend(f64_mutated.iter().cloned());
    non_callsite_mutated_or_eligible.extend(f64_mutated);
    if !f64_fmt_items.is_empty() {
        for (name, res) in funcs.iter() {
            if let Ok(vf) = res {
                if f64_fmt_items.contains(&vf.item) {
                    non_callsite_mutated_or_eligible.insert(name.clone());
                }
            }
        }
    }

    if complete {
        let mut cp_mutated: BTreeSet<JsName> = BTreeSet::new();
        propagate_uniform_const_scalar_params(
            table,
            &post_live,
            funcs,
            effective_items,
            repr,
            opts,
            &scans,
            &mut cp_mutated,
            &mut non_callsite_mutated_or_eligible,
        );
        mutated_funcs.extend(cp_mutated.iter().cloned());
        non_callsite_mutated_or_eligible.extend(cp_mutated);
    }

    if let (
        Some((_, fn_raw_digest, cache)),
        Some((env_digest, cur_fn_digests)),
        Some(fn_scan_hashes),
    ) = (cache_ctx, snapshot_env_and_digests, initial_scan_hashes)
    {
        let mut mutated_fn_outputs = BTreeMap::new();
        let mut mutated_fn_raw_digests = BTreeMap::new();
        let mut all_raw_ok = true;
        for name in &mutated_funcs {
            if let Some(Ok(vf)) = funcs.get(name) {
                if let Some(raw_d) = fn_raw_digest(name) {
                    mutated_fn_outputs.insert(name.clone(), Arc::new(vf.clone()));
                    mutated_fn_raw_digests.insert(name.clone(), raw_d);
                } else {
                    all_raw_ok = false;
                    break;
                }
            }
        }
        if all_raw_ok {
            cache.insert_post_dce_snapshot(
                env_digest,
                Arc::new(PostDceSnapshot {
                    fn_digests: cur_fn_digests,
                    fn_scan_hashes,
                    updated_items: updated_items.clone(),
                    updated_repr_bodies: updated_repr_bodies.clone(),
                    stripped_loc_items: stripped_loc_items.clone(),
                    stripped_panic_info_location,
                    mutated_fn_outputs,
                    mutated_fn_raw_digests,
                    non_callsite_mutated_or_eligible,
                    f64_fmt_items,
                }),
            );
        }
    }

    PostDceOutcome {
        updated_items,
        updated_repr_bodies,
        stripped_loc_items,
        stripped_panic_info_location,
        mutated_funcs,
    }
}

pub(crate) fn apply_post_dce_to_retry_map(
    table: &BTreeMap<JsName, LinkItem>,
    retry_map: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    post: &PostDceOutcome,
) {
    if !post.stripped_panic_info_location && post.stripped_loc_items.is_empty() {
        return;
    }
    for (name, res) in retry_map.iter_mut() {
        let Ok(vf) = res else {
            continue;
        };
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        if post.stripped_panic_info_location {
            if let Some(updated) = zero_panic_info_location_in_func(vf, interns) {
                *vf = updated;
            }
        }
        if !post.stripped_loc_items.is_empty() {
            if let Ok((verified, true, _)) =
                vf.clone().try_pass_tracked_with_interns(interns, |fm| {
                    let candidate = fm.raw_mut();
                    let mut changed = false;
                    if post.stripped_loc_items.contains(&candidate.item) {
                        changed |= strip_unused_trailing_loc_param(candidate);
                    }
                    changed |=
                        rewrite_stripped_caller_loc_sites(candidate, &post.stripped_loc_items);
                    changed
                })
            {
                *vf = verified;
            }
        }
    }
}

#[cfg(test)]
mod snapshot_delta_tests {
    use super::*;
    use crate::item::{ItemMap, LinkJir, Linkage};
    use crate::jir::origin::{CallerLocation, OriginId, OriginTable};
    use crate::lower::js::host::ItemEntry;
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RCallee, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::ItemKind;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody, ItemId,
        Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, FloatWidth, IntWidth, JsFacts, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, TypeId, TypeKind,
    };
    use std::num::NonZeroU64;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end PostDceSnapshot delta fast-path regression test for f64 Display::fmt body edits"
    )]
    fn post_dce_snapshot_delta_rejects_f64_display_fmt_body_edits() {
        let mut interns = Interns::default();
        let align1 = NonZeroU64::new(1).expect("align 1");
        let align4 = NonZeroU64::new(4).expect("align 4");
        let align8 = NonZeroU64::new(8).expect("align 8");
        let t_unit = TypeId(10);
        let t_f64 = TypeId(11);
        let t_ref_f64 = TypeId(12);
        let t_u32 = TypeId(13);
        let t_fmt = TypeId(14);
        let t_mut_fmt = TypeId(15);

        let s_formatter = interns.intern_str("Formatter");
        let s_options = interns.intern_str("options");
        let s_buf = interns.intern_str("buf");
        let pad_name = "core$fmt$mires_pad_float$h0123456789abcdef";
        let s_pad = interns.intern_str(pad_name);
        let s_f64_fmt = interns.intern_str("core_f64_display_fmt");

        for d in [
            TypeDescriptor {
                id: t_unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::sized(0, align1),
                js: JsFacts::plain(t_unit),
            },
            TypeDescriptor {
                id: t_f64,
                name: None,
                kind: TypeKind::Float(FloatWidth::F64),
                layout: LayoutFacts::sized(8, align8),
                js: JsFacts::plain(t_f64),
            },
            TypeDescriptor {
                id: t_ref_f64,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_f64,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts {
                    shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Thin),
                    ..JsFacts::plain(t_ref_f64)
                },
            },
            TypeDescriptor {
                id: t_u32,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_u32),
            },
            TypeDescriptor {
                id: t_fmt,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 100,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_formatter,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_options),
                                ty: t_u32,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_buf),
                                ty: t_u32,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, align4),
                js: JsFacts::plain(t_fmt),
            },
            TypeDescriptor {
                id: t_mut_fmt,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_fmt,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts {
                    shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Thin),
                    ..JsFacts::plain(t_mut_fmt)
                },
            },
        ] {
            interns.types.insert(d);
        }
        let shared = Arc::new(interns);

        let pad_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let fmt_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 2,
            },
            instantiation: 0,
        };
        let fmt_sig = Signature {
            arguments: vec![t_ref_f64, t_mut_fmt],
            result: t_unit,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let build_fmt_vf = |arg3_bits: u128| {
            let mut b = FuncBuilder::new(fmt_id, fmt_sig.clone());
            let x = b.param(t_ref_f64, OriginId(0));
            let f = b.param(t_mut_fmt, OriginId(0));
            let c0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let c3 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: arg3_bits,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let c4 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: pad_id,
                        link_name: s_pad,
                    },
                    args: vec![x, f, c0, c3, c4],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
                .into_verified::<PreAbi>(&shared.types)
                .expect("fmt_vf verifies")
                .into_abi_rewritten_unchanged()
        };

        let fmt_name = JsName::new("core_f64_display_fmt".to_owned());
        let mut fmt_item = LinkItem {
            name: fmt_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::from([JsName::new(pad_name.to_owned())]),
            zombies: Vec::new(),
            linkage: Linkage::exported(fmt_name.clone()),
            debug_path: "core::fmt::float::<impl Display for f64>::fmt".to_owned(),
            crate_name: "core".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            synthesized: None,
            jir: LinkJir::default(),
        };
        let fmt_body = Body::Function(FnBody {
            item: fmt_id,
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: fmt_sig.clone(),
        });
        let fmt_summary = ItemSummary::synthetic_available(fmt_name.clone(), Some(fmt_id));
        fmt_item.jir = LinkJir::from_decoded(
            fmt_summary,
            fmt_body,
            OriginTable::empty(s_f64_fmt),
            Arc::clone(&shared),
        );

        let table = BTreeMap::from([(fmt_name.clone(), fmt_item)]);
        let live = BTreeSet::from([fmt_name.clone()]);
        let mut items = ItemIndex::new();
        items.insert(
            pad_id,
            ItemEntry {
                name: pad_name.to_owned(),
                params: Some(5),
                result: Some(t_unit),
                arguments: vec![t_ref_f64, t_mut_fmt, t_u32, t_u32, t_u32],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        items.insert(
            fmt_id,
            ItemEntry {
                name: fmt_name.as_str().to_owned(),
                params: Some(2),
                result: Some(t_unit),
                arguments: vec![t_ref_f64, t_mut_fmt],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let repr = ReprOutcome::default();
        let str_region = InstalledStrRegion::UniformBytes;
        let opts = Opts::default();
        let cache = PhaseCAnalysesMemCache::new();
        let can_use = |_: &JsName| true;

        // Pass 1: verified `<f64 as Display>::fmt` body (`arg3 == 1`) populates snapshot with
        // `fmt_id` in `snapshot.f64_fmt_items`.
        let mut funcs1 = BTreeMap::from([(fmt_name.clone(), Ok(build_fmt_vf(1)))]);
        let d1 = Hash128::of(b"f64_fmt_v1");
        let _ = optimize_whole_program_post_dce_inner(
            &mut funcs1,
            PostDceInput {
                table: &table,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &can_use,
                pinned_loc_items: None,
            },
            Some((&|_| Some(d1), &|_| Some(d1), &cache)),
        );
        let env_digest = compute_post_dce_env_digest(
            &funcs1,
            &PostDceInput {
                table: &table,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &can_use,
                pinned_loc_items: None,
            },
            true,
        );
        let snap1 = cache
            .get_post_dce_snapshot(env_digest)
            .expect("snapshot populated on pass 1");
        assert!(
            snap1.f64_fmt_items.contains(&fmt_id),
            "pass 1 must record verified f64 Display::fmt item"
        );

        // Pass 2: edit ONLY `core_f64_display_fmt`'s constant arg `1 -> 2` (so `scan_content_hash`
        // stays identical, but `is_verified_f64_display_fmt_body` flips `true -> false`).
        // The delta fast-path MUST reject and recompute the snapshot with empty `f64_fmt_items`!
        let mut funcs2 = BTreeMap::from([(fmt_name.clone(), Ok(build_fmt_vf(2)))]);
        let d2 = Hash128::of(b"f64_fmt_v2");
        let _ = optimize_whole_program_post_dce_inner(
            &mut funcs2,
            PostDceInput {
                table: &table,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &can_use,
                pinned_loc_items: None,
            },
            Some((&|_| Some(d2), &|_| Some(d2), &cache)),
        );
        let snap2 = cache
            .get_post_dce_snapshot(env_digest)
            .expect("snapshot updated on pass 2");
        assert!(
            !snap2.f64_fmt_items.contains(&fmt_id),
            "delta fast-path must reject body edit to f64 Display::fmt (`true -> false`)"
        );

        // Pass 3 (reverse direction): edit `2 -> 1` so `is_verified_f64_display_fmt_body` flips
        // `false -> true` while `IS_F64_DISPLAY_SIG` was already set. Delta fast-path MUST reject
        // and recompute the snapshot with `fmt_id` back in `f64_fmt_items`!
        let mut funcs3 = BTreeMap::from([(fmt_name, Ok(build_fmt_vf(1)))]);
        let d3 = Hash128::of(b"f64_fmt_v3");
        let _ = optimize_whole_program_post_dce_inner(
            &mut funcs3,
            PostDceInput {
                table: &table,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &can_use,
                pinned_loc_items: None,
            },
            Some((&|_| Some(d3), &|_| Some(d3), &cache)),
        );
        let snap3 = cache
            .get_post_dce_snapshot(env_digest)
            .expect("snapshot updated on pass 3");
        assert!(
            snap3.f64_fmt_items.contains(&fmt_id),
            "delta fast-path must reject body edit to IS_F64_DISPLAY_SIG fn (`false -> true`)"
        );
    }
}
