//! Whole-program post-DCE / pre-lowering SSA cleanup passes.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{AbiRewritten, VerifiedFunc};
use crate::link::compile::InstalledStrRegion;
use crate::lower::js::host::ItemIndex;
use crate::opts::Opts;
use crate::plan::native_types::ReprOutcome;

mod caller_loc;
mod const_params;
mod f64_display;
pub(crate) mod panic_hook;
mod panic_info;
#[cfg(test)]
mod tests;
mod two_way_searcher;

pub(crate) use panic_hook::{
    fold_unused_custom_panic_hook, fold_unused_custom_panic_hook_in_funcs,
    fold_unused_custom_panic_hook_in_funcs_for,
};

use caller_loc::{
    collect_const_tree_fn_items, rewrite_stripped_caller_loc_sites,
    strip_dead_caller_location_params, strip_unused_trailing_loc_param,
};
use const_params::propagate_uniform_const_scalar_params;
use f64_display::lower_unpadded_f64_display_to_string;
use panic_info::{strip_dead_panic_info_location, zero_panic_info_location_in_func};
use two_way_searcher::simplify_unread_two_way_searcher_new;

pub(crate) struct PostDceOutcome {
    pub(crate) updated_items: Option<ItemIndex>,
    pub(crate) updated_repr_bodies: Option<BTreeMap<JsName, crate::plan::native_types::NativeBody>>,
    pub(crate) stripped_loc_items: BTreeSet<mires_object::jir::semantic::ItemId>,
    pub(crate) stripped_panic_info_location: bool,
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
) -> BTreeSet<mires_object::jir::semantic::ItemId> {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::{CastKind, ItemId};
    use mires_object::jir::types::TypeKind;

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
        if !live.contains(name) {
            continue;
        }
        let Ok(vf) = res else {
            continue;
        };
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        for block in &vf.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Const(tree) => collect_const_tree_fn_items(tree, &mut refs),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion | CastKind::Transmute,
                        from,
                        ..
                    } => {
                        if let Some(TypeKind::FnDef {
                            instance: Some(target),
                            ..
                        }) = interns
                            .types
                            .get(interns.types.peeled(*from))
                            .map(|d| &d.kind)
                        {
                            refs.insert(target.item);
                        }
                    }
                    OpKind::Intrinsic {
                        fallback: Some(fb), ..
                    } => {
                        refs.insert(fb.item);
                    }
                    _ => {}
                }
            }
        }
    }
    refs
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
    let PostDceInput {
        table,
        live,
        items,
        repr,
        str_region,
        opts,
        can_use_native_string,
    } = input;
    let complete = is_all_live_fns_complete(table, live, funcs, repr);
    let mut post_live = if complete {
        crate::plan::flat_i64_array::compute_post_o_ir_live_set(
            table,
            funcs,
            &repr.bodies,
            live,
            opts,
        )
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
    let stripped_panic_info_location = if complete {
        strip_dead_panic_info_location(table, &post_live, funcs, opts)
    } else {
        false
    };
    let (updated_items, updated_repr_bodies, stripped_loc_items) =
        strip_dead_caller_location_params(table, &post_live, funcs, items, repr, str_region, opts);
    let effective_items = updated_items.as_ref().unwrap_or(items);
    let bstr_unconditional = !str_region.has_fat_items();
    if complete {
        simplify_unread_two_way_searcher_new(
            table,
            &post_live,
            funcs,
            effective_items,
            repr,
            bstr_unconditional,
            opts,
        );
    }
    lower_unpadded_f64_display_to_string(
        table,
        &post_live,
        funcs,
        effective_items,
        can_use_native_string,
    );
    if complete {
        propagate_uniform_const_scalar_params(
            table,
            &post_live,
            funcs,
            effective_items,
            repr,
            opts,
        );
    }
    PostDceOutcome {
        updated_items,
        updated_repr_bodies,
        stripped_loc_items,
        stripped_panic_info_location,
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
