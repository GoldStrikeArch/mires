//! Pre-Phase-B2 whole-program fixed-point stripping of dead trailing `$loc` (`caller_location`)
//! parameters on `VerifiedFunc<PreAbi>`.
//!
//! Running before Phase B2 `abi_flat` unlocks flat-ABI flattening for internal `#[track_caller]`
//! callees whose panic/bounds sites were already pruned during Phase O / Phase B1, while keeping
//! Phase C `opt::post_dce::caller_loc` as an idempotent cleanup pass for `$loc` parameters killed
//! later by `panic_info` / `field_effects`.
//!
//! Every `ItemIndex` mutation is recorded in [`PreAbiLocUndo`] so [`super::monolithic::Speculation::roll_back`]
//! restores `LaneCore::indexes.items` verbatim on speculative retry.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{
    CastKind, ConstTree, DefinitionId, DropGlue, GlobalReference, ItemId,
};
use mires_object::jir::types::TypeKind;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{
    Func, OpKind, PreAbi, RAssertMessage, RCallee, ThrowingOpMut, ValueId, VerifiedFunc,
};
use crate::lower::js::emit::{names_lang_fn, panic_function};
use crate::lower::js::host::ItemIndex;
use crate::opts::Opts;
use crate::plan::native_types::{NativeBody, ReprOutcome};

use super::InstalledStrRegion;

/// Undo record restoring one [`ItemIndex`] entry mutated by pre-B2 `$loc` stripping on retry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PreAbiLocUndo {
    pub(super) item: ItemId,
    pub(super) caller_location: bool,
    pub(super) caller_location_def: Option<DefinitionId>,
    pub(super) params: Option<usize>,
}

impl PreAbiLocUndo {
    pub(super) fn restore_all(undo: Vec<Self>, items: &mut ItemIndex) {
        for rec in undo.into_iter().rev() {
            if let Some(entry) = items.get_mut(&rec.item) {
                entry.caller_location = rec.caller_location;
                entry.caller_location_def = rec.caller_location_def;
                entry.params = rec.params;
            }
        }
    }
}

fn func_has_unused_trailing_loc(func: &Func) -> bool {
    if !func.sig.abi.caller_location
        || func.sig.abi.spread.is_some()
        || func.params().len() != func.sig.arguments.len() + 1
        || usize::from(func.sig.abi.parameters) != func.params().len()
    {
        return false;
    }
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

fn strip_unused_trailing_loc_param(func: &mut Func) -> bool {
    if !func_has_unused_trailing_loc(func) {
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

fn collect_const_tree_fn_items(tree: &ConstTree, out: &mut BTreeSet<ItemId>) {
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

fn assert_lang_fn_name(msg: &RAssertMessage) -> &'static str {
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
    name_to_item: &BTreeMap<JsName, ItemId>,
) -> Option<Option<ItemId>> {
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

fn strip_loc_from_h2b_adapter(body: &NativeBody, target_name: &str) -> Option<NativeBody> {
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

fn func_has_tracked_call_to(func: &Func, stripped: &BTreeSet<ItemId>) -> bool {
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

fn rewrite_stripped_caller_loc_sites(func: &mut Func, stripped: &BTreeSet<ItemId>) -> bool {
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

/// Whole-program pre-Phase-B2 dead `$loc` stripping on `PreAbi` functions.
///
/// Updates `funcs`, `items`, transparent `$h2b` adapters in `repr.bodies`, and returns the exact
/// `(undo_records, touched_func_names)` so the caller can bump the `FuncTable` epoch and roll back
/// `items` verbatim if Phase B2/C retries.
#[expect(
    clippy::too_many_lines,
    reason = "self-contained whole-program fixed-point dead-caller-location strip with atomic verification and undo logging"
)]
pub(super) fn strip_dead_caller_locations_pre_abi(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &mut ItemIndex,
    repr: &mut ReprOutcome,
    str_region: &InstalledStrRegion,
    opts: &Opts,
) -> (Vec<PreAbiLocUndo>, BTreeSet<JsName>) {
    if !opts.is_optimized() || crate::link::is_chunked(opts, table) {
        return (Vec::new(), BTreeSet::new());
    }
    if !items.values().any(|entry| entry.caller_location) {
        return (Vec::new(), BTreeSet::new());
    }

    let mut name_to_item: BTreeMap<JsName, ItemId> = BTreeMap::new();
    for (&id, entry) in items.iter() {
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

    let mut transparent_h2b_adapters: BTreeMap<JsName, (ItemId, NativeBody)> = BTreeMap::new();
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
    let mut forward_edges: Vec<(ItemId, ItemId)> = Vec::new();

    for (&id, entry) in items.iter() {
        if !entry.caller_location {
            continue;
        }
        let js_name = JsName::new(entry.name.clone());
        let names = item_to_names.get(&id);
        let all_live_ok = names.is_some_and(|ns| {
            !ns.is_empty()
                && ns.iter().all(|name| {
                    !repr.bodies.contains_key(name)
                        && table.get(name).and_then(|it| it.jir.interns()).is_some()
                        && funcs.get(name).is_some_and(|res| {
                            res.as_ref()
                                .is_ok_and(|vf| func_has_unused_trailing_loc(vf))
                        })
                })
        });
        if !all_live_ok
            || table
                .get(&js_name)
                .is_some_and(|it| it.linkage.is_root() || it.linkage.is_exported())
            || opts.roots().iter().any(|r| r == entry.name.as_str())
        {
            needs_loc.insert(id);
        }
    }

    // Any live non-`funcs` item (`Static`, `Vtable`, non-adapter `repr.bodies`, `generated`,
    // declined) pins `$loc` on every callee it references.
    for name in live {
        if (funcs.get(name).is_some_and(Result::is_ok) && !repr.bodies.contains_key(name))
            || transparent_h2b_adapters.contains_key(name)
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
        if !live.contains(name) || repr.bodies.contains_key(name) {
            continue;
        }
        let Ok(vf) = res else {
            continue;
        };
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            // Cannot inspect or re-verify this caller: pin every callee it references.
            for dep in &item.refs {
                if let Some(&dep_id) = name_to_item.get(dep) {
                    needs_loc.insert(dep_id);
                }
            }
            needs_loc.insert(vf.item);
            continue;
        };
        let types = &interns.types;
        let caller_id = vf.item;
        let caller_tracks = vf.sig.abi.caller_location;
        if caller_tracks && !func_has_unused_trailing_loc(vf) {
            needs_loc.insert(caller_id);
        }

        for block in &vf.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Const(tree) => collect_const_tree_fn_items(tree, &mut needs_loc),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion | CastKind::Transmute,
                        from,
                        ..
                    } => match types.get(types.peeled(*from)).map(|d| &d.kind) {
                        Some(TypeKind::FnDef {
                            instance: Some(target),
                            ..
                        }) => {
                            needs_loc.insert(target.item);
                        }
                        Some(TypeKind::Closure {
                            fn_pointer_shim: Some(shim),
                            ..
                        }) => {
                            needs_loc.insert(shim.item);
                        }
                        _ => {}
                    },
                    OpKind::Intrinsic {
                        name: iname,
                        fallback,
                        track_caller,
                        ..
                    } => {
                        if let Some(fb) = fallback {
                            needs_loc.insert(fb.item);
                        }
                        if caller_tracks
                            && interns.str(*iname) == Some("caller_location")
                            && !matches!(track_caller, CallerLocation::Site(_))
                        {
                            needs_loc.insert(caller_id);
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => {
                        needs_loc.insert(target.item);
                    }
                    OpKind::Host { payload, .. } => {
                        for (_, helper) in payload.helpers() {
                            needs_loc.insert(helper.item);
                        }
                    }
                    OpKind::Assert {
                        msg, track_caller, ..
                    } => {
                        if caller_tracks && !matches!(track_caller, CallerLocation::Site(_)) {
                            let lang_fn = assert_lang_fn_name(msg);
                            match item.jir.summary().and_then(|s| {
                                resolve_assert_lang_fn_name_id(lang_fn, s, &name_to_item)
                            }) {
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
                    OpKind::Call {
                        callee,
                        semantic,
                        track_caller,
                        ..
                    } => {
                        if let Some(payload) = semantic.host_payload() {
                            if let RCallee::Direct { item: cid, .. } = callee {
                                needs_loc.insert(*cid);
                            }
                            for (_, helper) in payload.helpers() {
                                needs_loc.insert(helper.item);
                            }
                        }
                        if caller_tracks
                            && matches!(
                                track_caller,
                                CallerLocation::Forward | CallerLocation::None
                            )
                        {
                            match callee {
                                RCallee::Direct {
                                    item: callee_id, ..
                                } => match items.get(callee_id) {
                                    Some(entry) if entry.caller_location => {
                                        forward_edges.push((caller_id, *callee_id));
                                    }
                                    Some(_) => {}
                                    None => {
                                        needs_loc.insert(caller_id);
                                    }
                                },
                                _ if matches!(track_caller, CallerLocation::Forward) => {
                                    needs_loc.insert(caller_id);
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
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
                !repr.bodies.contains_key(name)
                    && funcs.get(name).is_some_and(|res| {
                        res.as_ref()
                            .is_ok_and(|vf| func_has_unused_trailing_loc(vf))
                    })
            });
        if all_ok {
            stripped.insert(id);
        }
    }

    if stripped.is_empty() {
        return (Vec::new(), BTreeSet::new());
    }

    // Fail closed for any candidate whose direct caller lacks `interns` (cannot rewrite/verify).
    for (name, res) in funcs.iter() {
        let Ok(vf) = res else { continue };
        if table.get(name).and_then(|it| it.jir.interns()).is_some() {
            continue;
        }
        for block in &vf.blocks {
            for op in block.all_ops() {
                if let OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    ..
                } = &op.kind
                {
                    stripped.remove(item);
                }
            }
        }
    }

    if stripped.is_empty() {
        return (Vec::new(), BTreeSet::new());
    }

    let mut undo: Vec<PreAbiLocUndo> = Vec::new();
    let mut actually_stripped: BTreeSet<ItemId> = BTreeSet::new();
    let mut touched: BTreeSet<JsName> = BTreeSet::new();

    for &id in &stripped {
        let mut staged: Vec<(JsName, VerifiedFunc<PreAbi>)> = Vec::new();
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
                touched.insert(name.clone());
                funcs.insert(name, Ok(verified));
            }
            if let Some(entry) = items.get_mut(&id) {
                undo.push(PreAbiLocUndo {
                    item: id,
                    caller_location: entry.caller_location,
                    caller_location_def: entry.caller_location_def,
                    params: entry.params,
                });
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
        return (Vec::new(), BTreeSet::new());
    }

    for (name, res) in funcs.iter_mut() {
        let Ok(vf) = res else {
            continue;
        };
        if !func_has_tracked_call_to(vf.as_func(), &actually_stripped) {
            continue;
        }
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        if let Ok((verified, true, _)) = vf.clone().try_pass_tracked_with_interns(interns, |fm| {
            rewrite_stripped_caller_loc_sites(fm.raw_mut(), &actually_stripped)
        }) {
            *vf = verified;
            touched.insert(name.clone());
        }
    }

    for (adapter_name, (callee_id, stripped_body)) in transparent_h2b_adapters {
        if actually_stripped.contains(&callee_id) {
            repr.bodies.insert(adapter_name, stripped_body);
        }
    }

    (undo, touched)
}
