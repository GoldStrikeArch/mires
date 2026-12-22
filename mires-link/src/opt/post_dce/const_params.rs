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

pub(super) fn propagate_uniform_const_scalar_params(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    repr: &ReprOutcome,
    opts: &Opts,
) {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::{CastKind, ItemId};
    use mires_object::jir::types::TypeKind;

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

    let mut excluded: BTreeSet<ItemId> = BTreeSet::new();
    for (&id, names) in &item_to_names {
        if names.len() != 1 {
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
    // excludes every callee it references.
    for name in live {
        if funcs.get(name).is_some_and(Result::is_ok) {
            continue;
        }
        if let Some(body) = repr.bodies.get(name) {
            for ident in crate::analysis::reach::native_body_idents(body) {
                if let Some(&dep_id) = name_to_item.get(ident.as_str()) {
                    excluded.insert(dep_id);
                }
            }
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
        if !live.contains(caller_name) {
            continue;
        }
        let Ok(vf) = res else {
            continue;
        };
        let Some(interns) = table.get(caller_name).and_then(|it| it.jir.interns()) else {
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
                        if let Some(TypeKind::FnDef {
                            instance: Some(target),
                            ..
                        }) = interns
                            .types
                            .get(interns.types.peeled(*from))
                            .map(|d| &d.kind)
                        {
                            excluded.insert(target.item);
                        }
                    }
                    OpKind::Intrinsic {
                        fallback: Some(fb), ..
                    } => {
                        excluded.insert(fb.item);
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { item, link_name },
                        args,
                        ..
                    } => {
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
