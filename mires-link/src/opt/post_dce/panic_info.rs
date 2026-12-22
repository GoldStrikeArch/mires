//! Dead `core::panic::PanicInfo.location` field zeroing when no live function reads or escapes it.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{AbiRewritten, RCallee, VerifiedFunc};
use crate::opts::Opts;

use super::{field_key_name, proj_path_reads_target_field, type_matches_or_ptr};

fn find_panic_info_types(
    interns: &crate::jir::Interns,
) -> BTreeMap<mires_object::jir::TypeId, (u32, mires_object::jir::TypeId)> {
    use mires_object::jir::types::{AdtKind, TypeKind, WellKnownAdt};
    let mut out = BTreeMap::new();
    for desc in interns.types.iter() {
        if desc.well_known() != Some(WellKnownAdt::PanicInfo) {
            continue;
        }
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        let mut has_message = false;
        let mut has_can_unwind = false;
        let mut has_force_no_bt = false;
        let mut loc_field: Option<(u32, mires_object::jir::TypeId)> = None;
        for (idx, field) in fields.iter_enumerated() {
            match field_key_name(interns, field.key) {
                Some("message") => has_message = true,
                Some("can_unwind")
                    if matches!(
                        interns
                            .types
                            .get(interns.types.peeled(field.ty))
                            .map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    ) =>
                {
                    has_can_unwind = true;
                }
                Some("force_no_backtrace")
                    if matches!(
                        interns
                            .types
                            .get(interns.types.peeled(field.ty))
                            .map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    ) =>
                {
                    has_force_no_bt = true;
                }
                Some("location") => {
                    if matches!(
                        interns
                            .types
                            .get(interns.types.peeled(field.ty))
                            .map(|d| &d.kind),
                        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                    ) {
                        loc_field = Some((idx.as_u32(), field.ty));
                    }
                }
                _ => {}
            }
        }
        if has_message && has_can_unwind && has_force_no_bt {
            if let Some(loc) = loc_field {
                out.insert(desc.id, loc);
            }
        }
    }
    out
}

pub(super) fn zero_panic_info_location_in_func(
    vf: &VerifiedFunc<AbiRewritten>,
    interns: &crate::jir::Interns,
) -> Option<VerifiedFunc<AbiRewritten>> {
    use mires_jir_ssa::repr::{Carrier, Op, OpKind, ValueDef};
    use mires_object::jir::semantic::ConstTree;

    let pi_tys = find_panic_info_types(interns);
    if pi_tys.is_empty() {
        return None;
    }
    let types = &interns.types;
    vf.clone()
        .try_pass_tracked_with_interns(interns, |fm| {
            let mut modified = false;
            {
                let candidate = fm.raw_mut();
                for block in &mut candidate.blocks {
                    let mut idx = 0usize;
                    while idx < block.plain_ops.len() {
                        let rewrite = match &block.plain_ops[idx].kind {
                            OpKind::Aggregate {
                                variant: 0,
                                fields,
                                active_field: None,
                                ..
                            } => block.plain_ops[idx].result.and_then(|res| {
                                let peeled = types.peeled(candidate.values[res].ty);
                                let &(loc_idx, loc_ty) = pi_tys.get(&peeled)?;
                                let cur_v = *fields.get(loc_idx as usize)?;
                                let already_zero = block.plain_ops[..idx].iter().any(|prev| {
                                    prev.result == Some(cur_v)
                                        && matches!(prev.kind, OpKind::Const(ConstTree::Address(0)))
                                });
                                if already_zero {
                                    None
                                } else {
                                    Some((
                                        loc_ty,
                                        Some(loc_idx as usize),
                                        block.plain_ops[idx].origin,
                                    ))
                                }
                            }),
                            OpKind::SetField {
                                base,
                                variant: None,
                                field,
                                ..
                            } => {
                                let peeled = types.peeled(candidate.values[*base].ty);
                                pi_tys.get(&peeled).and_then(|&(loc_idx, loc_ty)| {
                                    (*field == loc_idx).then_some((
                                        loc_ty,
                                        None,
                                        block.plain_ops[idx].origin,
                                    ))
                                })
                            }
                            _ => None,
                        };
                        if let Some((loc_ty, agg_field_idx, origin)) = rewrite {
                            let zero_v = candidate.values.push(ValueDef {
                                ty: loc_ty,
                                carrier: Carrier::Baseline,
                                origin,
                            });
                            block.plain_ops.insert(
                                idx,
                                Op {
                                    result: Some(zero_v),
                                    origin,
                                    kind: OpKind::Const(ConstTree::Address(0)),
                                },
                            );
                            idx += 1;
                            match (&mut block.plain_ops[idx].kind, agg_field_idx) {
                                (OpKind::Aggregate { fields, .. }, Some(fidx)) => {
                                    fields[fidx] = zero_v;
                                    modified = true;
                                }
                                (OpKind::SetField { v, .. }, None) => {
                                    *v = zero_v;
                                    modified = true;
                                }
                                _ => {}
                            }
                        }
                        idx += 1;
                    }
                }
            }
            if !modified {
                return Err(());
            }
            let mut witnesses = Vec::new();
            let _ = crate::opt::dce::run_tracked_with_interns(
                fm,
                &interns.types,
                interns,
                &crate::opt::dce::Options::default(),
                &mut witnesses,
            );
            Ok(())
        })
        .ok()
        .and_then(|(verified, res, _)| res.ok().map(|()| verified))
}

pub(super) fn non_fn_item_uses_types(
    item: &LinkItem,
    interns: &crate::jir::Interns,
    targets: &BTreeSet<mires_object::jir::TypeId>,
) -> bool {
    use mires_object::jir::semantic::Body;
    use mires_object::jir::types::TypeWalk;

    if targets.is_empty() {
        return false;
    }
    let types = &interns.types;
    let ty_hits = |root_ty: mires_object::jir::TypeId| {
        let mut hit = false;
        types.visit_types(root_ty, TypeWalk::ThroughPointers, &mut |t| {
            if targets.contains(&types.peeled(t)) {
                hit = true;
            }
        });
        hit
    };
    match item.jir.body() {
        Some(Body::Static(s)) => ty_hits(s.ty),
        Some(Body::Vtable(v)) => ty_hits(v.concrete),
        Some(Body::Function(_)) => false,
        None => item.kind != ItemKind::Import,
    }
}

fn find_unique_rust_begin_unwind(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
) -> Option<JsName> {
    let mut found: Option<&JsName> = None;
    for (k, v) in funcs {
        if v.is_ok()
            && (k.as_str() == "rust_begin_unwind" || k.as_str().ends_with("17rust_begin_unwind"))
        {
            if found.is_some() {
                return None;
            }
            found = Some(k);
        }
    }
    found.cloned()
}

pub(super) fn strip_dead_panic_info_location(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    opts: &Opts,
) -> bool {
    use mires_jir_ssa::repr::{OpKind, RTerm, Root};
    use mires_object::jir::semantic::{CastKind, DropGlue};

    let unique_rust_begin_unwind = find_unique_rust_begin_unwind(funcs);

    // Fail closed if any live non-function item (`Static`/`Vtable`) actually references `PanicInfo`.
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind == ItemKind::Fn {
            continue;
        }
        if let Some(interns) = item.jir.interns() {
            let pi_tys = find_panic_info_types(interns);
            if !pi_tys.is_empty() {
                let pi_set: BTreeSet<mires_object::jir::TypeId> =
                    pi_tys.keys().map(|&t| interns.types.peeled(t)).collect();
                if non_fn_item_uses_types(item, interns, &pi_set) {
                    return false;
                }
            }
        }
    }

    let mut candidate_funcs: Vec<JsName> = Vec::new();

    for (name, res) in funcs.iter() {
        if !live.contains(name) {
            continue;
        }
        let Ok(func) = res else {
            continue;
        };
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let pi_tys = find_panic_info_types(interns);
        if pi_tys.is_empty() {
            continue;
        }
        let types = &interns.types;
        let pi_set: BTreeSet<mires_object::jir::TypeId> =
            pi_tys.keys().map(|&t| types.peeled(t)).collect();
        let pi_fields: BTreeMap<mires_object::jir::TypeId, BTreeSet<u32>> = pi_tys
            .iter()
            .map(|(&t, &(f, _))| (types.peeled(t), BTreeSet::from([f])))
            .collect();

        // Root/exported functions taking or returning `PanicInfo` abort conservatively, except
        // Rust's internal `#[lang = "panic_impl"]` (`rust_begin_unwind`), which is `Linkage::Rooted`
        // for linker symbol resolution but not a JS export.
        let is_internal_panic_impl = (name.as_str() == "rust_begin_unwind"
            || name.as_str().ends_with("17rust_begin_unwind"))
            && !item.linkage.is_exported()
            && !opts.roots().iter().any(|r| r == name.as_str());
        let is_external_root = !is_internal_panic_impl
            && (item.linkage.is_root() || opts.roots().iter().any(|r| r == name.as_str()));
        if is_external_root
            && (func
                .sig
                .arguments
                .iter()
                .any(|&t| type_matches_or_ptr(types, t, &pi_set))
                || type_matches_or_ptr(types, func.sig.result, &pi_set))
        {
            return false;
        }

        let mut writes_loc = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        let peeled = types.peeled(func.values[*base].ty);
                        if pi_tys.get(&peeled).is_some_and(|&(f, _)| f == *field) {
                            return false;
                        }
                    }
                    OpKind::BorrowView {
                        root,
                        path,
                        mutable,
                    } => {
                        let root_ty = match *root {
                            Root::Cell(c) => func.cells[c].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if proj_path_reads_target_field(types, root_ty, path, &pi_fields) {
                            return false;
                        }
                        if *mutable
                            && type_matches_or_ptr(types, root_ty, &pi_set)
                            && path.is_empty()
                        {
                            return false;
                        }
                    }
                    OpKind::RawView { root, .. } => {
                        let root_ty = match *root {
                            Root::Cell(c) => func.cells[c].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if type_matches_or_ptr(types, root_ty, &pi_set) {
                            return false;
                        }
                    }
                    OpKind::Cast {
                        kind, v, from, to, ..
                    } => {
                        if !matches!(kind, CastKind::Subtype)
                            && (type_matches_or_ptr(types, func.values[*v].ty, &pi_set)
                                || type_matches_or_ptr(types, *from, &pi_set)
                                || type_matches_or_ptr(types, *to, &pi_set))
                        {
                            return false;
                        }
                    }
                    OpKind::Call { callee, args, .. } => {
                        if args
                            .iter()
                            .any(|&a| type_matches_or_ptr(types, func.values[a].ty, &pi_set))
                        {
                            let callee_known_internal = match callee {
                                RCallee::Direct { link_name, .. } => interns
                                    .str(*link_name)
                                    .is_some_and(|s| funcs.get(s).is_some_and(Result::is_ok)),
                                RCallee::Foreign { symbol, .. } => {
                                    interns.str(*symbol).is_some_and(|s| {
                                        funcs.get(s).is_some_and(Result::is_ok)
                                            || ((s == "rust_begin_unwind"
                                                || s.ends_with("17rust_begin_unwind"))
                                                && unique_rust_begin_unwind.is_some())
                                    })
                                }
                                _ => false,
                            };
                            if !callee_known_internal {
                                return false;
                            }
                        }
                    }
                    OpKind::Intrinsic { args, .. } | OpKind::Host { args, .. } => {
                        if args
                            .iter()
                            .any(|&a| type_matches_or_ptr(types, func.values[a].ty, &pi_set))
                        {
                            return false;
                        }
                    }
                    OpKind::Aggregate {
                        variant: 0,
                        fields,
                        active_field: None,
                        ..
                    } => {
                        let is_pi_ctor = op
                            .result
                            .is_some_and(|r| pi_set.contains(&types.peeled(func.values[r].ty)));
                        if is_pi_ctor {
                            writes_loc = true;
                        } else if fields
                            .iter()
                            .any(|&f| type_matches_or_ptr(types, func.values[f].ty, &pi_set))
                        {
                            return false;
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        if fields
                            .iter()
                            .any(|&f| type_matches_or_ptr(types, func.values[f].ty, &pi_set))
                        {
                            return false;
                        }
                    }
                    OpKind::Repeat { v, .. } | OpKind::StoreThrough { v, .. } => {
                        if type_matches_or_ptr(types, func.values[*v].ty, &pi_set) {
                            return false;
                        }
                    }
                    OpKind::SetField {
                        base,
                        variant: None,
                        field,
                        v,
                    } => {
                        if type_matches_or_ptr(types, func.values[*v].ty, &pi_set) {
                            return false;
                        }
                        let peeled = types.peeled(func.values[*base].ty);
                        if pi_tys.get(&peeled).is_some_and(|&(f, _)| f == *field) {
                            writes_loc = true;
                        }
                    }
                    OpKind::SetField { v, .. } => {
                        if type_matches_or_ptr(types, func.values[*v].ty, &pi_set) {
                            return false;
                        }
                    }
                    OpKind::Drop { root, glue, .. } if !matches!(glue, DropGlue::None) => {
                        let root_ty = match *root {
                            Root::Cell(c) => func.cells[c].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if type_matches_or_ptr(types, root_ty, &pi_set) {
                            return false;
                        }
                    }
                    _ => {}
                }
            }
            if let RTerm::Return(Some(v)) = block.term {
                if type_matches_or_ptr(types, func.values[v].ty, &pi_set) {
                    return false;
                }
            }
        }
        if writes_loc {
            candidate_funcs.push(name.clone());
        }
    }

    if candidate_funcs.is_empty() {
        return false;
    }

    let mut any_modified = false;
    for name in candidate_funcs {
        let Some(interns) = table.get(&name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        if let Some(Ok(vf)) = funcs.get_mut(&name) {
            if let Some(updated) = zero_panic_info_location_in_func(vf, interns) {
                *vf = updated;
                any_modified = true;
            }
        }
    }
    any_modified
}
