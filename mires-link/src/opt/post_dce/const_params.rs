//! Propagates all-callers-equal scalar constant arguments into closed internal callees.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{AbiRewritten, RCallee, VerifiedFunc};
use crate::lower::js::host::ItemIndex;
use crate::opts::Opts;
use crate::plan::native_types::ReprOutcome;

use super::caller_loc::collect_const_tree_fn_items;
use super::f64_display::{build_func_def_info, func_const_scalar_u128};

#[derive(Clone, Copy)]
enum UniformArgConst {
    Unseen,
    Same(u128, mires_object::jir::types::IntWidth),
    Varied,
}

fn apply_uniform_const_scalar_params_to_func(
    vf: &mut VerifiedFunc<AbiRewritten>,
    interns: &crate::jir::Interns,
    slots: &[UniformArgConst],
) {
    use mires_jir_ssa::repr::{Carrier, Op, OpKind, RBlockId, ValueDef, ValueId};
    use mires_object::jir::semantic::ConstTree;
    use mires_object::jir::types::{IntWidth, TypeKind};

    if !slots
        .iter()
        .any(|slot| matches!(slot, UniformArgConst::Same(..)))
    {
        return;
    }
    let types = &interns.types;
    let callee_info = build_func_def_info(vf.as_func());
    let mut to_replace: Vec<(ValueId, u128, IntWidth)> = Vec::new();
    for (idx, &slot) in slots.iter().enumerate() {
        let UniformArgConst::Same(bits, width) = slot else {
            continue;
        };
        let Some(&param_v) = vf.params().get(idx) else {
            continue;
        };
        // Never substitute an in-place mutated or address-taken parameter with an immutable `Const`.
        if callee_info.is_mutated(param_v) {
            continue;
        }
        let pdef = vf.values[param_v];
        if pdef.carrier != Carrier::Baseline {
            continue;
        }
        let expected_width = match types.int_facts(pdef.ty) {
            Some(int) => Some(int.width),
            None if matches!(
                types.get(types.peeled(pdef.ty)).map(|d| &d.kind),
                Some(TypeKind::Bool)
            ) =>
            {
                Some(IntWidth::W8)
            }
            None => None,
        };
        if expected_width != Some(width) {
            continue;
        }
        let used = vf.blocks.iter().any(|b| {
            let mut found = false;
            for op in b.all_ops() {
                op.kind.for_each_use(|u| {
                    if u == param_v {
                        found = true;
                    }
                });
            }
            b.term.for_each_use(|u| {
                if u == param_v {
                    found = true;
                }
            });
            found
        });
        if used {
            to_replace.push((param_v, bits, width));
        }
    }
    if to_replace.is_empty() {
        return;
    }
    if let Ok((verified, (), _)) = vf.clone().try_pass_tracked_with_interns(interns, |fm| {
        {
            let candidate = fm.raw_mut();
            let mut subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();
            let mut const_ops: Vec<Op> = Vec::with_capacity(to_replace.len());
            for &(param_v, bits, width) in &to_replace {
                let pdef = candidate.values[param_v];
                let cv = candidate.values.push(ValueDef {
                    ty: pdef.ty,
                    carrier: Carrier::Baseline,
                    origin: pdef.origin,
                });
                const_ops.push(Op {
                    result: Some(cv),
                    origin: pdef.origin,
                    kind: OpKind::Const(ConstTree::Scalar { bits, width }),
                });
                subst.insert(param_v, cv);
            }
            for block in &mut candidate.blocks {
                for mut op in block.all_ops_mut() {
                    op.visit_values_mut(|v| {
                        if let Some(&cv) = subst.get(v) {
                            *v = cv;
                        }
                    });
                }
                block.term.visit_values_mut(|v| {
                    if let Some(&cv) = subst.get(v) {
                        *v = cv;
                    }
                });
            }
            candidate.blocks[RBlockId(0)]
                .plain_ops
                .splice(0..0, const_ops);
        }
        let mut witnesses = Vec::new();
        let _ = crate::opt::dce::run_tracked_with_interns(
            fm,
            &interns.types,
            interns,
            &crate::opt::dce::Options::default(),
            &mut witnesses,
        );
    }) {
        *vf = verified;
    }
}

fn exclude_ty_callable_items(
    types: &crate::jir::TypeTable,
    root: mires_object::jir::TypeId,
    item_to_names: &BTreeMap<mires_object::jir::semantic::ItemId, Vec<JsName>>,
    excluded: &mut BTreeSet<mires_object::jir::semantic::ItemId>,
) {
    use mires_object::jir::types::TypeKind;

    let mut stack = vec![root];
    let mut visited = BTreeSet::new();
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = types.get(ty) else {
            continue;
        };
        match &desc.kind {
            TypeKind::FnDef {
                instance: Some(target),
                ..
            } => {
                excluded.insert(target.item);
            }
            TypeKind::Closure {
                def,
                fn_pointer_shim,
                ..
            } => {
                if let Some(shim) = fn_pointer_shim {
                    excluded.insert(shim.item);
                }
                for &id in item_to_names.keys() {
                    if id.definition == *def {
                        excluded.insert(id);
                    }
                }
            }
            TypeKind::Coroutine(coro) => {
                for &id in item_to_names.keys() {
                    if id.definition == coro.def {
                        excluded.insert(id);
                    }
                }
            }
            TypeKind::CoroutineClosure { def, .. } => {
                for &id in item_to_names.keys() {
                    if id.definition == *def {
                        excluded.insert(id);
                    }
                }
            }
            _ => {}
        }
        crate::analysis::type_escape::for_each_child_type(
            desc,
            None,
            crate::analysis::type_escape::ChildTypeMode::Structural,
            |child| stack.push(child),
        );
    }
}

fn exclude_value_callables(
    vf: &VerifiedFunc<AbiRewritten>,
    types: &crate::jir::TypeTable,
    args: &[mires_jir_ssa::repr::ValueId],
    result: Option<mires_jir_ssa::repr::ValueId>,
    item_to_names: &BTreeMap<mires_object::jir::semantic::ItemId, Vec<JsName>>,
    excluded: &mut BTreeSet<mires_object::jir::semantic::ItemId>,
) {
    for &arg in args {
        if let Some(ty) = vf.ty(arg) {
            exclude_ty_callable_items(types, ty, item_to_names, excluded);
        }
    }
    if let Some(res) = result.and_then(|r| vf.ty(r)) {
        exclude_ty_callable_items(types, res, item_to_names, excluded);
    }
}

fn exclude_link_name_into(
    s: Option<&str>,
    name_to_item: &BTreeMap<JsName, mires_object::jir::semantic::ItemId>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    excluded: &mut BTreeSet<mires_object::jir::semantic::ItemId>,
) {
    if let Some(s) = s {
        if let Some(&target_id) = name_to_item.get(s) {
            excluded.insert(target_id);
        }
        if let Some(Ok(target_vf)) = funcs.get(s) {
            excluded.insert(target_vf.item);
        }
    }
}

fn exclude_all_referenced_items_in_func(
    vf: &VerifiedFunc<AbiRewritten>,
    interns: &crate::jir::Interns,
    name_to_item: &BTreeMap<JsName, mires_object::jir::semantic::ItemId>,
    item_to_names: &BTreeMap<mires_object::jir::semantic::ItemId, Vec<JsName>>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    excluded: &mut BTreeSet<mires_object::jir::semantic::ItemId>,
) {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::DropGlue;

    for block in &vf.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(tree) => collect_const_tree_fn_items(tree, excluded),
                OpKind::Cast { from, to, .. } => {
                    exclude_ty_callable_items(&interns.types, *from, item_to_names, excluded);
                    exclude_ty_callable_items(&interns.types, *to, item_to_names, excluded);
                }
                OpKind::Intrinsic {
                    fallback: Some(fb), ..
                } => {
                    excluded.insert(fb.item);
                    exclude_link_name_into(
                        interns.str(fb.link_name),
                        name_to_item,
                        funcs,
                        excluded,
                    );
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    excluded.insert(target.item);
                    exclude_link_name_into(
                        interns.str(target.link_name),
                        name_to_item,
                        funcs,
                        excluded,
                    );
                }
                OpKind::Host { payload, args, .. } => {
                    for (_, helper) in payload.helpers() {
                        excluded.insert(helper.item);
                        exclude_link_name_into(
                            interns.str(helper.link_name),
                            name_to_item,
                            funcs,
                            excluded,
                        );
                    }
                    for &arg in args {
                        if let Some(ty) = vf.ty(arg) {
                            exclude_ty_callable_items(&interns.types, ty, item_to_names, excluded);
                        }
                    }
                    if let Some(res) = op.result.and_then(|r| vf.ty(r)) {
                        exclude_ty_callable_items(&interns.types, res, item_to_names, excluded);
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let RCallee::Direct { item, link_name } = callee {
                        excluded.insert(*item);
                        exclude_link_name_into(
                            interns.str(*link_name),
                            name_to_item,
                            funcs,
                            excluded,
                        );
                    }
                    if let Some(payload) = semantic.host_payload() {
                        for (_, helper) in payload.helpers() {
                            excluded.insert(helper.item);
                            exclude_link_name_into(
                                interns.str(helper.link_name),
                                name_to_item,
                                funcs,
                                excluded,
                            );
                        }
                    }
                    for &arg in args {
                        if let Some(ty) = vf.ty(arg) {
                            exclude_ty_callable_items(&interns.types, ty, item_to_names, excluded);
                        }
                    }
                    if let Some(res) = op.result.and_then(|r| vf.ty(r)) {
                        exclude_ty_callable_items(&interns.types, res, item_to_names, excluded);
                    }
                }
                _ => {}
            }
        }
    }
}

fn collect_host_marker_stubs(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    name_to_item: &BTreeMap<JsName, mires_object::jir::semantic::ItemId>,
    item_to_names: &BTreeMap<mires_object::jir::semantic::ItemId, Vec<JsName>>,
) -> (
    BTreeSet<mires_object::jir::semantic::ItemId>,
    BTreeSet<JsName>,
) {
    use mires_jir_ssa::repr::OpKind;

    let mut host_marker_ids = BTreeSet::new();
    let mut host_marker_names = BTreeSet::new();
    for (caller_name, res) in funcs.iter() {
        if !live.contains(caller_name) {
            continue;
        }
        if crate::lower::js::host::is_marker_name(caller_name.as_str()) {
            host_marker_names.insert(caller_name.clone());
        }
        let Ok(vf) = res else {
            continue;
        };
        let Some(interns) = table.get(caller_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        for block in &vf.blocks {
            for op in block.all_ops() {
                if let OpKind::Call {
                    callee: RCallee::Direct { item, link_name },
                    semantic,
                    ..
                } = &op.kind
                {
                    let is_host = semantic.host_payload().is_some()
                        || interns
                            .str(*link_name)
                            .is_some_and(crate::lower::js::host::is_marker_name);
                    if is_host {
                        host_marker_ids.insert(*item);
                        if let Some(names) = item_to_names.get(item) {
                            host_marker_names.extend(names.iter().cloned());
                        }
                        if let Some(s) = interns.str(*link_name) {
                            host_marker_names.insert(JsName::new(s.to_owned()));
                            if let Some(&id) = name_to_item.get(s) {
                                host_marker_ids.insert(id);
                            }
                        }
                    }
                }
            }
        }
    }
    (host_marker_ids, host_marker_names)
}

#[expect(
    clippy::too_many_arguments,
    reason = "helper isolates initial callee exclusion pass for readability"
)]
fn collect_initial_excluded_const_param_callees(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    repr: &ReprOutcome,
    opts: &Opts,
    name_to_item: &BTreeMap<JsName, mires_object::jir::semantic::ItemId>,
    item_to_names: &BTreeMap<mires_object::jir::semantic::ItemId, Vec<JsName>>,
    host_marker_ids: &BTreeSet<mires_object::jir::semantic::ItemId>,
    host_marker_names: &BTreeSet<JsName>,
) -> BTreeSet<mires_object::jir::semantic::ItemId> {
    use mires_object::jir::semantic::{BodySemantic, StandardOperation};

    let mut excluded = BTreeSet::new();
    for (&id, names) in item_to_names {
        if names.len() != 1 || host_marker_ids.contains(&id) {
            excluded.insert(id);
            continue;
        }
        let name = &names[0];
        let Some(item) = table.get(name) else {
            excluded.insert(id);
            continue;
        };
        if item.linkage.is_root()
            || crate::analysis::type_escape::is_root_or_js_boundary_item(item, opts)
            || host_marker_names.contains(name)
            || repr.bodies.contains_key(name)
        {
            excluded.insert(id);
            continue;
        }
        if let Some(Ok(vf)) = funcs.get(name) {
            if vf.sig.abi.spread.is_some() {
                excluded.insert(id);
            }
        }
    }

    // Any live non-`funcs` item (`Static`, `Vtable`, `repr.bodies`, `$h2b` adapters, declined)
    // AND any host-marker dummy stub excludes every callee it references instead of acting as a
    // normal constant-argument caller.
    for name in live {
        if let Some(body) = repr.bodies.get(name) {
            for ident in crate::analysis::reach::native_body_idents(body) {
                if let Some(&dep_id) = name_to_item.get(ident.as_str()) {
                    excluded.insert(dep_id);
                }
            }
            continue;
        }
        let is_host_stub = host_marker_names.contains(name)
            || funcs.get(name).is_some_and(|r| {
                r.as_ref()
                    .is_ok_and(|vf| host_marker_ids.contains(&vf.item))
            });
        if is_host_stub {
            if let Some(item) = table.get(name) {
                for dep in &item.refs {
                    if let Some(&dep_id) = name_to_item.get(dep) {
                        excluded.insert(dep_id);
                    }
                }
                if let (Some(Ok(vf)), Some(interns)) = (funcs.get(name), item.jir.interns()) {
                    exclude_all_referenced_items_in_func(
                        vf,
                        interns,
                        name_to_item,
                        item_to_names,
                        funcs,
                        &mut excluded,
                    );
                }
            }
            continue;
        }
        if funcs.get(name).is_some_and(Result::is_ok) {
            continue;
        }
        if let Some(item) = table.get(name) {
            for dep in &item.refs {
                if let Some(&dep_id) = name_to_item.get(dep) {
                    excluded.insert(dep_id);
                }
            }
        }
    }

    // Intercepted `Vec::{remove,swap_remove,insert,split_off}` lowerings synthesize direct calls
    // to their nested cold `assert_failed(idx, len[, $loc])` helpers in Phase C with runtime
    // arguments; exclude all items referenced within 2 hops of those stdlib methods.
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(BodySemantic::Standard(
            StandardOperation::VecRemove
            | StandardOperation::VecSwapRemove
            | StandardOperation::VecInsert
            | StandardOperation::VecSplitOff,
        )) = item.jir.semantic()
        else {
            continue;
        };
        if let Some(&id) = name_to_item.get(name) {
            excluded.insert(id);
        }
        for dep in &item.refs {
            if let Some(&dep_id) = name_to_item.get(dep) {
                excluded.insert(dep_id);
            }
            if let Some(dep_item) = table.get(dep) {
                for hop in &dep_item.refs {
                    if let Some(&hop_id) = name_to_item.get(hop) {
                        excluded.insert(hop_id);
                    }
                }
            }
        }
    }
    excluded
}

pub(super) fn propagate_uniform_const_scalar_params(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    repr: &ReprOutcome,
    opts: &Opts,
) {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::{
        CallSemantic, CastKind, DropGlue, ItemId, StandardOperation,
    };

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

    let (host_marker_ids, host_marker_names) =
        collect_host_marker_stubs(table, live, funcs, &name_to_item, &item_to_names);
    let mut excluded = collect_initial_excluded_const_param_callees(
        table,
        live,
        funcs,
        repr,
        opts,
        &name_to_item,
        &item_to_names,
        &host_marker_ids,
        &host_marker_names,
    );

    // `param_const[callee_id][param_idx]` tracks whether every direct call passes the same scalar.
    let mut param_const: BTreeMap<ItemId, Vec<UniformArgConst>> = BTreeMap::new();
    for (&id, names) in &item_to_names {
        if excluded.contains(&id) {
            continue;
        }
        let name = &names[0];
        let Some(Ok(vf)) = funcs.get(name) else {
            continue;
        };
        let n_params = vf
            .params()
            .len()
            .saturating_sub(usize::from(vf.sig.abi.caller_location));
        if n_params > 0 {
            param_const.insert(id, vec![UniformArgConst::Unseen; n_params]);
        }
    }
    if param_const.is_empty() {
        return;
    }

    let exclude_link_name = |excluded: &mut BTreeSet<ItemId>, s: Option<&str>| {
        if let Some(s) = s {
            if let Some(&target_id) = name_to_item.get(s) {
                excluded.insert(target_id);
            }
            if let Some(Ok(target_vf)) = funcs.get(s) {
                excluded.insert(target_vf.item);
            }
        }
    };

    for (caller_name, res) in funcs.iter() {
        if !live.contains(caller_name)
            || repr.bodies.contains_key(caller_name)
            || host_marker_names.contains(caller_name)
        {
            continue;
        }
        let Ok(vf) = res else {
            continue;
        };
        if host_marker_ids.contains(&vf.item) {
            continue;
        }
        let Some(caller_item) = table.get(caller_name) else {
            continue;
        };
        let Some(interns) = caller_item.jir.interns() else {
            continue;
        };
        let def_info = build_func_def_info(vf.as_func());
        for block in &vf.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Const(tree) => {
                        collect_const_tree_fn_items(tree, &mut excluded);
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion | CastKind::Transmute,
                        from,
                        ..
                    } => {
                        exclude_ty_callable_items(
                            &interns.types,
                            *from,
                            &item_to_names,
                            &mut excluded,
                        );
                    }
                    OpKind::Intrinsic {
                        fallback: Some(fb), ..
                    } => {
                        excluded.insert(fb.item);
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => {
                        excluded.insert(target.item);
                        exclude_link_name(&mut excluded, interns.str(target.link_name));
                    }
                    OpKind::Host { payload, args, .. } => {
                        for (_, helper) in payload.helpers() {
                            excluded.insert(helper.item);
                            exclude_link_name(&mut excluded, interns.str(helper.link_name));
                        }
                        exclude_value_callables(
                            vf,
                            &interns.types,
                            args,
                            op.result,
                            &item_to_names,
                            &mut excluded,
                        );
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        let is_marker_call = semantic.host_payload().is_some()
                            || matches!(
                                callee,
                                RCallee::Direct { link_name, .. }
                                    if interns
                                        .str(*link_name)
                                        .is_some_and(crate::lower::js::host::is_marker_name)
                            );
                        if is_marker_call {
                            if let RCallee::Direct { item, link_name } = callee {
                                excluded.insert(*item);
                                exclude_link_name(&mut excluded, interns.str(*link_name));
                            }
                            if let Some(payload) = semantic.host_payload() {
                                for (_, helper) in payload.helpers() {
                                    excluded.insert(helper.item);
                                    exclude_link_name(&mut excluded, interns.str(helper.link_name));
                                }
                            }
                            exclude_value_callables(
                                vf,
                                &interns.types,
                                args,
                                op.result,
                                &item_to_names,
                                &mut excluded,
                            );
                            continue;
                        }
                        if let CallSemantic::Standard(
                            StandardOperation::SliceSort | StandardOperation::SliceSortCmp,
                        ) = semantic
                        {
                            if let RCallee::Direct { item, link_name } = callee {
                                excluded.insert(*item);
                                exclude_link_name(&mut excluded, interns.str(*link_name));
                            }
                            exclude_value_callables(
                                vf,
                                &interns.types,
                                args,
                                None,
                                &item_to_names,
                                &mut excluded,
                            );
                            continue;
                        }
                        let RCallee::Direct { item, link_name } = callee else {
                            continue;
                        };
                        let Some(names) = item_to_names.get(item) else {
                            exclude_link_name(&mut excluded, interns.str(*link_name));
                            continue;
                        };
                        if interns.str(*link_name) != Some(names[0].as_str()) {
                            excluded.insert(*item);
                            exclude_link_name(&mut excluded, interns.str(*link_name));
                            continue;
                        }
                        if excluded.contains(item) {
                            continue;
                        }
                        let Some(slots) = param_const.get_mut(item) else {
                            continue;
                        };
                        if args.len() != slots.len() {
                            excluded.insert(*item);
                            continue;
                        }
                        for (slot, &arg) in slots.iter_mut().zip(args.iter()) {
                            if matches!(slot, UniformArgConst::Varied) {
                                continue;
                            }
                            match func_const_scalar_u128(vf.as_func(), &def_info, arg) {
                                Some((bits, width)) => match *slot {
                                    UniformArgConst::Unseen => {
                                        *slot = UniformArgConst::Same(bits, width);
                                    }
                                    UniformArgConst::Same(b0, w0) if b0 == bits && w0 == width => {}
                                    _ => *slot = UniformArgConst::Varied,
                                },
                                None => *slot = UniformArgConst::Varied,
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    for (id, slots) in param_const {
        if excluded.contains(&id) {
            continue;
        }
        let name = &item_to_names[&id][0];
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let Some(Ok(vf)) = funcs.get_mut(name) else {
            continue;
        };
        apply_uniform_const_scalar_params_to_func(vf, interns, &slots);
    }
}
