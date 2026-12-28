//! Simplifies `core::str::pattern::TwoWaySearcher::new` when algorithmic fields have zero live reads.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{AbiRewritten, VerifiedFunc};
use crate::lower::js::host::ItemIndex;
use crate::opts::Opts;
use crate::plan::native_types::ReprOutcome;

use super::panic_info::non_fn_item_uses_types;
use super::{collect_non_intercepted_fn_refs, field_key_name, item_index_crate_is_core};

pub(super) fn find_two_way_searcher_types(
    interns: &crate::jir::Interns,
) -> BTreeMap<mires_object::jir::TypeId, BTreeSet<u32>> {
    use mires_object::jir::types::{AdtKind, TypeKind, WellKnownAdt};
    let mut out = BTreeMap::new();
    for desc in interns.types.iter() {
        if desc.well_known() != Some(WellKnownAdt::TwoWaySearcher) {
            continue;
        }
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        let mut algo_fields = BTreeSet::new();
        let mut seen_required = 0u32;
        let mut all_int = true;
        for (idx, field) in fields.iter_enumerated() {
            let Some(fname) = field_key_name(interns, field.key) else {
                all_int = false;
                break;
            };
            if interns.types.int_info(field.ty).is_none() {
                all_int = false;
                break;
            }
            match fname {
                "crit_pos" | "crit_pos_back" | "period" | "byteset" => {
                    algo_fields.insert(idx.as_u32());
                }
                "position" | "end" | "memory" | "memory_back" => {
                    seen_required += 1;
                }
                _ => {
                    all_int = false;
                    break;
                }
            }
        }
        if all_int && algo_fields.len() == 4 && seen_required == 4 && fields.len() == 8 {
            out.insert(desc.id, algo_fields);
        }
    }
    out
}

fn rewrite_two_way_searcher_new_body(
    vf: &mut VerifiedFunc<AbiRewritten>,
    interns: &crate::jir::Interns,
) -> bool {
    use mires_jir_ssa::repr::{Carrier, Op, OpKind, RBlock, RBlockId, RTerm, ValueDef};
    use mires_object::jir::semantic::ConstTree;
    use mires_object::jir::types::{AdtKind, TypeKind};

    let orig = vf.as_func();
    let types = &interns.types;
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = types.get(types.peeled(orig.sig.result)).map(|d| &d.kind)
    else {
        return false;
    };
    let Some(&orig_end_param) = orig.params().last() else {
        return false;
    };
    let end_param_def = orig.values[orig_end_param];
    if end_param_def.carrier != Carrier::Baseline
        || orig.params().len() < 2
        || orig.sig.abi.parameters as usize != orig.params().len()
    {
        return false;
    }
    let origin = orig
        .blocks
        .get(RBlockId(0))
        .and_then(|b| b.plain_ops.first().map(|op| op.origin))
        .unwrap_or(mires_object::jir::OriginId(0));

    let mut values = mires_object::index_vec::IndexVec::new();
    let mut new_params = Vec::with_capacity(orig.params().len());
    let mut new_end_param = None;
    for &p in orig.params() {
        let pdef = orig.values[p];
        let np = values.push(pdef);
        if p == orig_end_param {
            new_end_param = Some(np);
        }
        new_params.push(np);
    }
    let Some(end_param) = new_end_param else {
        return false;
    };

    let mut plain_ops = Vec::with_capacity(fields.len() + 1);
    let mut field_vals = Vec::with_capacity(fields.len());
    for field in fields {
        let Some(fname) = field_key_name(interns, field.key) else {
            return false;
        };
        match fname {
            "end" => {
                if types.peeled(field.ty) != types.peeled(end_param_def.ty) {
                    return false;
                }
                let fv = values.push(ValueDef {
                    ty: field.ty,
                    carrier: Carrier::Baseline,
                    origin,
                });
                plain_ops.push(Op {
                    result: Some(fv),
                    origin,
                    kind: OpKind::Copy(end_param),
                });
                field_vals.push(fv);
            }
            "position" | "crit_pos" | "crit_pos_back" | "period" | "byteset" => {
                let Some(int) = types.int_facts(field.ty) else {
                    return false;
                };
                let fv = values.push(ValueDef {
                    ty: field.ty,
                    carrier: Carrier::Baseline,
                    origin,
                });
                plain_ops.push(Op {
                    result: Some(fv),
                    origin,
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: int.width,
                    }),
                });
                field_vals.push(fv);
            }
            "memory" | "memory_back" => {
                let Some(int) = types.int_facts(field.ty) else {
                    return false;
                };
                let bits = int.bits();
                let max_bits = if bits >= 128 {
                    u128::MAX
                } else {
                    (1u128 << bits) - 1
                };
                let fv = values.push(ValueDef {
                    ty: field.ty,
                    carrier: Carrier::Baseline,
                    origin,
                });
                plain_ops.push(Op {
                    result: Some(fv),
                    origin,
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: max_bits,
                        width: int.width,
                    }),
                });
                field_vals.push(fv);
            }
            _ => return false,
        }
    }
    let agg = values.push(ValueDef {
        ty: orig.sig.result,
        carrier: Carrier::Baseline,
        origin,
    });
    plain_ops.push(Op {
        result: Some(agg),
        origin,
        kind: OpKind::Aggregate {
            ty: orig.sig.result,
            variant: 0,
            fields: field_vals,
            active_field: None,
        },
    });
    let mut blocks = mires_object::index_vec::IndexVec::new();
    blocks.push(RBlock {
        params: new_params,
        plain_ops,
        term: RTerm::Return(Some(agg)),
    });
    if let Ok((verified, (), _)) = vf.clone().try_pass_tracked_with_interns(interns, |fm| {
        let candidate = fm.raw_mut();
        candidate.values = values;
        candidate.cells = mires_object::index_vec::IndexVec::new();
        candidate.blocks = blocks;
    }) {
        *vf = verified;
        true
    } else {
        false
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal post_dce two_way_searcher pass consuming cached per-function scans"
)]
pub(super) fn simplify_unread_two_way_searcher_new<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    repr: &ReprOutcome,
    bstr_unconditional: bool,
    opts: &Opts,
    interns_meta: &super::scan::InternsMetaMap<'a>,
    scans: &mut BTreeMap<JsName, std::sync::Arc<super::scan::CachedPostDceFnScan>>,
    mutated_funcs: &mut BTreeSet<JsName>,
) {
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind == ItemKind::Fn {
            continue;
        }
        if let Some(interns) = item.jir.interns() {
            if let Some(meta) = interns_meta.get(interns) {
                if !meta.tw_tys.is_empty() && non_fn_item_uses_types(item, interns, &meta.tw_set) {
                    return;
                }
            }
        }
    }

    // Fast-str bodies (`StandardOperation::BstrFindStr` etc.) are intercepted directly at every
    // call site when `bstr_unconditional` (`!fat_str && !fat_region.is_fat_partition()`), so
    // their Rust fallback bodies are unreachable unless address-taken, rooted, or referenced by a
    // non-`funcs` item.
    let non_intercepted_refs = if bstr_unconditional {
        collect_non_intercepted_fn_refs(table, live, funcs, items, repr, scans)
    } else {
        BTreeSet::new()
    };

    // Ensure every live function mentioning `TwoWaySearcher` has already had dominating
    // discriminant DCE run (skipping functions whose cached scan already proved `opt::dce` is a
    // no-op).
    let tw_dce_names: Vec<JsName> = funcs
        .iter()
        .filter_map(|(name, res)| {
            if !live.contains(name) || !res.is_ok() {
                return None;
            }
            let interns = table.get(name)?.jir.interns()?;
            let meta = interns_meta.get(interns)?;
            if meta.tw_tys.is_empty() {
                return None;
            }
            if scans
                .get(name)
                .is_some_and(|scan| scan.tw_dce_would_change == Some(false))
            {
                return None;
            }
            Some(name.clone())
        })
        .collect();
    for name in tw_dce_names {
        let Some(interns) = table.get(&name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let modified = if let Some(Ok(vf)) = funcs.get_mut(&name) {
            if let Ok((verified, true, _)) =
                vf.clone().try_pass_tracked_with_interns(interns, |fm| {
                    let mut witnesses = Vec::new();
                    crate::opt::dce::run_tracked_with_interns(
                        fm,
                        &interns.types,
                        interns,
                        &crate::opt::dce::Options::default(),
                        &mut witnesses,
                    )
                })
            {
                *vf = verified;
                true
            } else {
                false
            }
        } else {
            false
        };
        if modified {
            mutated_funcs.insert(name.clone());
            super::scan::rescan_mutated_func(&name, table, funcs, interns_meta, false, scans);
        }
    }

    let mut ctor_candidates: Vec<JsName> = Vec::new();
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
        if bstr_unconditional
            && !item.linkage.is_root()
            && !opts.roots().iter().any(|r| r == name.as_str())
            && !non_intercepted_refs.contains(&func.item)
            && items
                .get(&func.item)
                .and_then(|e| e.standard)
                .is_some_and(mires_object::jir::semantic::StandardOperation::is_fast_str_op)
        {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let Some(meta) = interns_meta.get(interns) else {
            continue;
        };
        if meta.tw_tys.is_empty() {
            continue;
        }
        let Some(scan) = scans.get(name) else {
            continue;
        };
        let types = &interns.types;

        if (item.linkage.is_root() || opts.roots().iter().any(|r| r == name.as_str()))
            && scan
                .flags
                .has(super::scan::PostDceScanFlags::TW_SIG_USES_TW)
        {
            return;
        }

        let is_ctor_candidate = (item.crate_name == "core"
            || item_index_crate_is_core(items, func.item.definition.crate_id))
            && item.debug_path.ends_with("::new")
            && !func.sig.abi.caller_location
            && func.sig.abi.spread.is_none()
            && func.sig.arguments.len() >= 2
            && meta.tw_set.contains(&types.peeled(func.sig.result));

        if is_ctor_candidate {
            ctor_candidates.push(name.clone());
            continue;
        }

        if scan
            .flags
            .has(super::scan::PostDceScanFlags::TW_ABORTS_UNCONDITIONALLY)
        {
            return;
        }
        for target in &scan.tw_call_direct_link_names {
            if !funcs.get(target).is_some_and(Result::is_ok) {
                return;
            }
        }
    }

    for name in ctor_candidates {
        let Some(interns) = table.get(&name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let modified = if let Some(Ok(vf)) = funcs.get_mut(&name) {
            rewrite_two_way_searcher_new_body(vf, interns)
        } else {
            false
        };
        if modified {
            mutated_funcs.insert(name.clone());
            super::scan::rescan_mutated_func(&name, table, funcs, interns_meta, false, scans);
        }
    }
}
