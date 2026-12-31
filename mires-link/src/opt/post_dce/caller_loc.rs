//! Fixed-point stripping of unused trailing `$loc` (`caller_location`) parameters and call-site args.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{AbiRewritten, Func, RCallee, VerifiedFunc};
use crate::link::compile::InstalledStrRegion;
use crate::lower::js::host::ItemIndex;
use crate::opts::Opts;
use crate::plan::native_types::ReprOutcome;

pub(super) fn func_last_param_is_unused(func: &Func) -> bool {
    let Some(&last_param) = func.params().last() else {
        return false;
    };
    !func.blocks.iter().any(|block| {
        let mut used = false;
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                if v == last_param {
                    used = true;
                }
            });
            if used {
                return true;
            }
        }
        block.term.for_each_use(|v| {
            if v == last_param {
                used = true;
            }
        });
        used
    })
}

pub(super) fn strip_unused_trailing_loc_param(func: &mut Func) -> bool {
    use mires_jir_ssa::repr::ValueId;
    if !func.sig.abi.caller_location || !func_last_param_is_unused(func) {
        return false;
    }
    let Some(removed) = func.params_mut().pop() else {
        return false;
    };
    func.sig.abi.parameters = func.sig.abi.parameters.saturating_sub(1);
    func.sig.abi.caller_location = false;
    let mut values = std::mem::take(&mut func.values).into_vec();
    values.remove(removed.0 as usize);
    func.values = values.into();
    let remap_val = |v: ValueId| {
        if v.0 > removed.0 {
            ValueId(v.0 - 1)
        } else {
            v
        }
    };
    for block in &mut func.blocks {
        for p in &mut block.params {
            *p = remap_val(*p);
        }
        for mut op in block.all_ops_mut() {
            if let Some(res) = op.result_mut() {
                *res = remap_val(*res);
            }
            op.visit_values_mut(|v| *v = remap_val(*v));
        }
        block.term.visit_values_mut(|v| *v = remap_val(*v));
    }
    true
}

pub(super) fn collect_const_tree_fn_items(
    tree: &mires_object::jir::semantic::ConstTree,
    out: &mut BTreeSet<mires_object::jir::semantic::ItemId>,
) {
    use mires_object::jir::semantic::{ConstTree, GlobalReference};
    let mut stack = vec![tree];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Global {
                target: GlobalReference::Function(f),
                ..
            } => {
                out.insert(f.item);
            }
            ConstTree::Aggregate(xs)
            | ConstTree::Variant { fields: xs, .. }
            | ConstTree::Slice(xs)
            | ConstTree::ConstSlot { elements: xs, .. } => {
                stack.extend(xs.iter());
            }
            ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
                stack.push(inner);
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::Global {
                target: GlobalReference::Static(_) | GlobalReference::Type(_),
                ..
            } => {}
        }
    }
}

pub(super) fn assert_lang_fn_name(msg: &mires_jir_ssa::repr::RAssertMessage) -> &'static str {
    use crate::lower::js::emit::panic_function;
    use mires_jir_ssa::repr::RAssertMessage;

    match msg {
        RAssertMessage::BoundsCheck { .. } => "panic_bounds_check",
        RAssertMessage::MisalignedPointer { .. } => "panic_misaligned_pointer_dereference",
        RAssertMessage::InvalidEnum(_) => "panic_invalid_enum_construction",
        other => panic_function(other),
    }
}

fn resolve_assert_lang_fn_name_id(
    lang_fn: &str,
    summary: &mires_object::jir::ItemSummary,
    name_to_item: &BTreeMap<JsName, mires_object::jir::semantic::ItemId>,
) -> Option<Option<mires_object::jir::semantic::ItemId>> {
    use crate::lower::js::emit::names_lang_fn;

    let candidates: Vec<&JsName> = summary
        .deps
        .iter()
        .filter(|dep| names_lang_fn(dep.as_str(), lang_fn))
        .collect();
    match candidates.as_slice() {
        [name] => name_to_item.get(*name).copied().map(Some),
        [] => Some(None),
        _ => None,
    }
}

fn func_has_tracked_call_to(
    func: &Func,
    stripped: &BTreeSet<mires_object::jir::semantic::ItemId>,
) -> bool {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::origin::CallerLocation;

    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, .. },
                track_caller,
                ..
            } = &op.kind
            {
                if stripped.contains(item) && !matches!(track_caller, CallerLocation::NotTracked) {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn rewrite_stripped_caller_loc_sites(
    func: &mut Func,
    stripped: &BTreeSet<mires_object::jir::semantic::ItemId>,
) -> bool {
    use mires_jir_ssa::repr::ThrowingOpMut;
    use mires_object::jir::origin::CallerLocation;

    let mut changed = false;
    for block in &mut func.blocks {
        for mut op in block.all_ops_mut() {
            if let Some(ThrowingOpMut::Call {
                callee: RCallee::Direct { item, .. },
                track_caller,
                ..
            }) = op.as_throwing_mut()
            {
                if stripped.contains(item) && !matches!(track_caller, CallerLocation::NotTracked) {
                    *track_caller = CallerLocation::NotTracked;
                    changed = true;
                }
            }
        }
    }
    changed
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal caller_loc mutation helper tracking mutated functions and updating scans"
)]
fn apply_stripped_caller_loc_items<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    item_to_names: &BTreeMap<mires_object::jir::semantic::ItemId, Vec<JsName>>,
    stripped: &BTreeSet<mires_object::jir::semantic::ItemId>,
    interns_meta: &super::scan::InternsMetaMap<'a>,
    scans: &mut BTreeMap<JsName, std::sync::Arc<super::scan::CachedPostDceFnScan>>,
    check_tw_dce: bool,
    mutated_funcs: &mut BTreeSet<JsName>,
    param_stripped_fns: &mut BTreeSet<JsName>,
) -> (
    Option<ItemIndex>,
    BTreeSet<mires_object::jir::semantic::ItemId>,
) {
    use mires_object::jir::semantic::ItemId;

    let mut updated_items = items.clone();
    let mut actually_stripped: BTreeSet<ItemId> = BTreeSet::new();
    let mut newly_mutated: BTreeSet<JsName> = BTreeSet::new();
    for &id in stripped {
        let mut staged: Vec<(JsName, VerifiedFunc<AbiRewritten>)> = Vec::new();
        let mut ok = true;
        for name in &item_to_names[&id] {
            let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
                ok = false;
                break;
            };
            let Some(Ok(vf)) = funcs.get(name) else {
                ok = false;
                break;
            };
            let pass_res = vf.clone().try_pass_tracked_with_interns(interns, |fm| {
                strip_unused_trailing_loc_param(fm.raw_mut())
            });
            let Ok((verified, true, _)) = pass_res else {
                ok = false;
                break;
            };
            staged.push((name.clone(), verified));
        }
        if ok {
            for (name, verified) in staged {
                newly_mutated.insert(name.clone());
                param_stripped_fns.insert(name.clone());
                funcs.insert(name, Ok(verified));
            }
            if let Some(entry) = updated_items.get_mut(&id) {
                entry.caller_location = false;
                entry.caller_location_def = None;
                if let Some(p) = &mut entry.params {
                    *p = p.saturating_sub(1);
                }
            }
            actually_stripped.insert(id);
        }
    }

    if actually_stripped.is_empty() {
        return (None, actually_stripped);
    }

    // Only clone and rewrite functions that actually contain a tracked direct call to
    // `actually_stripped` (skips ~98% of functions!).
    for (name, res) in funcs.iter_mut() {
        let Ok(vf) = res else {
            continue;
        };
        let needs_rewrite = match scans.get(name) {
            Some(scan) => scan
                .tracked_direct_call_callees
                .iter()
                .any(|id| actually_stripped.contains(id)),
            None => func_has_tracked_call_to(vf.as_func(), &actually_stripped),
        };
        if !needs_rewrite {
            continue;
        }
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        if let Ok((verified, true, _)) = vf.clone().try_pass_tracked_with_interns(interns, |fm| {
            rewrite_stripped_caller_loc_sites(fm.raw_mut(), &actually_stripped)
        }) {
            *vf = verified;
            newly_mutated.insert(name.clone());
        }
    }

    for name in &newly_mutated {
        mutated_funcs.insert(name.clone());
        if scans.contains_key(name) {
            super::scan::rescan_mutated_func(name, table, funcs, interns_meta, check_tw_dce, scans);
        }
    }

    (Some(updated_items), actually_stripped)
}

/// Inspects a synthesized `$h2b` `NativeBody` adapter (`fat_region.rs`) and, if its trailing
/// `"$loc"` parameter is forwarded solely as the last argument to `target_name`, returns the
/// stripped `NativeBody` with `"$loc"` removed from both parameters and call arguments.
fn strip_loc_from_h2b_adapter(
    body: &crate::plan::native_types::NativeBody,
    target_name: &str,
) -> Option<crate::plan::native_types::NativeBody> {
    use mires_jsast::jsast::{ArgOrElem, Expr, Stmt};

    if body.parameters.last().map(String::as_str) != Some("$loc") {
        return None;
    }
    let mut updated = body.clone();
    updated.parameters.pop();
    let mut stripped_count = 0usize;
    let strip_call = |expr: &mut Expr, count: &mut usize| {
        if let Expr::Call(callee, args) = expr {
            if matches!(callee.as_ref(), Expr::Ident(id) if id == target_name)
                && matches!(
                    args.last(),
                    Some(ArgOrElem::Value(Expr::Ident(id))) if id == "$loc"
                )
            {
                args.pop();
                *count += 1;
            }
        }
    };
    for stmt in &mut updated.statements {
        match stmt {
            Stmt::Return(Some(expr)) => {
                strip_call(expr, &mut stripped_count);
                if stripped_count == 0 {
                    if let Expr::Call(_, outer_args) = expr {
                        if let [ArgOrElem::Value(inner)] = outer_args.as_mut_slice() {
                            strip_call(inner, &mut stripped_count);
                        }
                    }
                }
            }
            Stmt::Const(_, init) => {
                strip_call(init, &mut stripped_count);
            }
            _ => {}
        }
    }
    if stripped_count != 1 {
        return None;
    }
    // Fail closed if `"$loc"` still appears anywhere inside the stripped adapter body.
    let rendered: String = updated
        .statements
        .iter()
        .map(mires_jsast::jsast::stmt_to_string)
        .collect();
    if rendered.contains("$loc") {
        return None;
    }
    Some(updated)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal post_dce caller_loc pass consuming cached per-function scans"
)]
pub(super) fn strip_dead_caller_location_params<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    repr: &ReprOutcome,
    str_region: &InstalledStrRegion,
    opts: &Opts,
    pinned_loc_items: Option<&BTreeSet<mires_object::jir::semantic::ItemId>>,
    interns_meta: &super::scan::InternsMetaMap<'a>,
    scans: &mut BTreeMap<JsName, std::sync::Arc<super::scan::CachedPostDceFnScan>>,
    check_tw_dce: bool,
    mutated_funcs: &mut BTreeSet<JsName>,
    param_stripped_fns: &mut BTreeSet<JsName>,
) -> (
    Option<ItemIndex>,
    Option<BTreeMap<JsName, crate::plan::native_types::NativeBody>>,
    BTreeSet<mires_object::jir::semantic::ItemId>,
) {
    use mires_object::jir::semantic::ItemId;

    let mut name_to_item: BTreeMap<JsName, ItemId> = BTreeMap::new();
    for (&id, entry) in items {
        name_to_item.insert(JsName::new(entry.name.clone()), id);
    }
    let mut item_to_names: BTreeMap<ItemId, Vec<JsName>> = BTreeMap::new();
    for (name, res) in funcs.iter() {
        if !live.contains(name) {
            continue;
        }
        if let Ok(vf) = res {
            name_to_item.entry(name.clone()).or_insert(vf.item);
            item_to_names.entry(vf.item).or_default().push(name.clone());
        }
    }

    // Transparent `$h2b` boundary adapters only forward `$loc` directly to their target callee;
    // do not let them pin the target into `needs_loc`, and strip `$loc` from the adapter body if
    // the target is stripped.
    let mut transparent_h2b_adapters: BTreeMap<
        JsName,
        (ItemId, crate::plan::native_types::NativeBody),
    > = BTreeMap::new();
    if let InstalledStrRegion::HostUtf16Partition(active) = str_region {
        for (&callee_id, adapter_name) in &active.host_call_retargets {
            if let (Some(entry), Some(body)) =
                (items.get(&callee_id), repr.bodies.get(adapter_name))
            {
                if let Some(stripped_body) = strip_loc_from_h2b_adapter(body, &entry.name) {
                    transparent_h2b_adapters
                        .insert(adapter_name.clone(), (callee_id, stripped_body));
                }
            }
        }
    }

    let mut needs_loc: BTreeSet<ItemId> = BTreeSet::new();
    if let Some(pinned) = pinned_loc_items {
        needs_loc.extend(pinned.iter().copied());
    }
    let mut forward_edges: Vec<(ItemId, ItemId)> = Vec::new();

    let is_unused_loc = |name: &JsName, vf: &VerifiedFunc<AbiRewritten>| {
        if let Some(scan) = scans.get(name) {
            scan.flags
                .has(super::scan::PostDceScanFlags::LAST_PARAM_UNUSED)
        } else {
            vf.sig.abi.caller_location && func_last_param_is_unused(vf)
        }
    };

    for (&id, entry) in items {
        if !entry.caller_location {
            continue;
        }
        let js_name = JsName::new(entry.name.clone());
        let names = item_to_names.get(&id);
        let all_live_ok = names.is_some_and(|ns| {
            !ns.is_empty()
                && ns.iter().all(|name| {
                    funcs
                        .get(name)
                        .is_some_and(|res| res.as_ref().is_ok_and(|vf| is_unused_loc(name, vf)))
                })
        });
        if !all_live_ok
            || table.get(&js_name).is_some_and(|it| it.linkage.is_root())
            || opts.roots().iter().any(|r| r == entry.name.as_str())
        {
            needs_loc.insert(id);
        }
    }

    // Any live non-`funcs` item (`Static`, `Vtable`, non-adapter `repr.bodies`, `generated`,
    // declined) keeps `$loc` on every callee it actually references.
    for name in live {
        if funcs.get(name).is_some_and(Result::is_ok) || transparent_h2b_adapters.contains_key(name)
        {
            continue;
        }
        if let Some(body) = repr.bodies.get(name) {
            for ident in crate::analysis::reach::native_body_idents(body) {
                if let Some(&dep_id) = name_to_item.get(ident.as_str()) {
                    needs_loc.insert(dep_id);
                }
            }
            continue;
        }
        if let Some(item) = table.get(name) {
            for dep in &item.refs {
                if let Some(&dep_id) = name_to_item.get(dep) {
                    needs_loc.insert(dep_id);
                }
            }
        }
    }

    for (name, res) in funcs.iter() {
        if !live.contains(name) {
            continue;
        }
        let Ok(vf) = res else {
            continue;
        };
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(scan) = scans.get(name) else {
            continue;
        };
        let caller_id = vf.item;
        let caller_tracks = vf.sig.abi.caller_location;
        if caller_tracks
            && !scan
                .flags
                .has(super::scan::PostDceScanFlags::LAST_PARAM_UNUSED)
        {
            needs_loc.insert(caller_id);
        }

        needs_loc.extend(scan.const_fn_items.iter().copied());
        needs_loc.extend(scan.cast_fn_def_items.iter().copied());
        needs_loc.extend(scan.intrinsic_fallback_items.iter().copied());
        if caller_tracks {
            if scan
                .flags
                .has(super::scan::PostDceScanFlags::USES_CALLER_LOC_INTRINSIC)
                || scan
                    .flags
                    .has(super::scan::PostDceScanFlags::OTHER_LOC_FORWARD_PINS_SELF)
            {
                needs_loc.insert(caller_id);
            }
            for &callee_id in &scan.direct_loc_forward_callees {
                match items.get(&callee_id) {
                    Some(entry) if entry.caller_location => {
                        forward_edges.push((caller_id, callee_id));
                    }
                    Some(_) => {}
                    None => {
                        needs_loc.insert(caller_id);
                    }
                }
            }
            for &lang_fn in &scan.assert_loc_lang_fns {
                match item
                    .jir
                    .summary()
                    .and_then(|s| resolve_assert_lang_fn_name_id(lang_fn, s, &name_to_item))
                {
                    Some(Some(callee_id)) => {
                        if items.get(&callee_id).is_some_and(|e| e.caller_location) {
                            forward_edges.push((caller_id, callee_id));
                        }
                    }
                    Some(None) => {}
                    None => {
                        needs_loc.insert(caller_id);
                    }
                }
            }
        }
    }

    loop {
        let mut changed = false;
        for &(caller_id, callee_id) in &forward_edges {
            if needs_loc.contains(&callee_id) && needs_loc.insert(caller_id) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut stripped: BTreeSet<ItemId> = BTreeSet::new();
    for (&id, names) in &item_to_names {
        if needs_loc.contains(&id) || !items.get(&id).is_some_and(|e| e.caller_location) {
            continue;
        }
        let all_ok = !names.is_empty()
            && names.iter().all(|name| {
                funcs
                    .get(name)
                    .is_some_and(|res| res.as_ref().is_ok_and(|vf| is_unused_loc(name, vf)))
            });
        if all_ok {
            stripped.insert(id);
        }
    }

    if stripped.is_empty() {
        return (None, None, stripped);
    }
    let (updated_items, actually_stripped) = apply_stripped_caller_loc_items(
        table,
        funcs,
        items,
        &item_to_names,
        &stripped,
        interns_meta,
        scans,
        check_tw_dce,
        mutated_funcs,
        param_stripped_fns,
    );
    let mut updated_repr_bodies: BTreeMap<JsName, crate::plan::native_types::NativeBody> =
        BTreeMap::new();
    for (adapter_name, (callee_id, stripped_body)) in transparent_h2b_adapters {
        if actually_stripped.contains(&callee_id) {
            updated_repr_bodies.insert(adapter_name, stripped_body);
        }
    }
    let repr_overrides = (!updated_repr_bodies.is_empty()).then_some(updated_repr_bodies);
    (updated_items, repr_overrides, actually_stripped)
}
