//! Whole-program folding of `std::panicking::has_custom_hook()` when no hook setter is live.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{Func, PreAbi, RCallee, VerifiedFunc};

/// When `std::panicking::set_hook` is unreachable in the whole-program link graph, no custom
/// panic hook can ever be installed at runtime. Folding `std::panicking::has_custom_hook() -> bool`
/// (and its direct call sites) to `false` lets Phase O eliminate the dead `invoke_custom_hook` /
/// `PANIC_HOOK_CUSTOM` / `PanicHookInfo` / `<&str as Any>` branches before `str_provenance` and
/// `heap` analyses run.
fn is_panic_hook_install(item: &LinkItem) -> bool {
    use mires_object::jir::semantic::{BodySemantic, StandardOperation};
    use mires_object::jir::summary::ThinFlags;
    item.jir.semantic() == Some(BodySemantic::Standard(StandardOperation::PanicHookInstall))
        || item
            .jir
            .summary()
            .and_then(|s| s.thin())
            .is_some_and(|t| t.flags.contains(ThinFlags::IS_PANIC_HOOK_INSTALL))
}

fn is_panic_has_custom_hook(item: &LinkItem) -> bool {
    use mires_object::jir::semantic::{BodySemantic, StandardOperation};
    use mires_object::jir::summary::ThinFlags;
    item.jir.semantic()
        == Some(BodySemantic::Standard(
            StandardOperation::PanicHasCustomHook,
        ))
        || item
            .jir
            .summary()
            .and_then(|s| s.thin())
            .is_some_and(|t| t.flags.contains(ThinFlags::IS_PANIC_HAS_CUSTOM_HOOK))
}

pub(crate) fn fold_unused_custom_panic_hook(
    table: &mut BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) {
    let hook_install_reachable = live
        .iter()
        .any(|name| table.get(name).is_some_and(is_panic_hook_install));
    if hook_install_reachable {
        return;
    }
    let has_custom_names: BTreeSet<JsName> = live
        .iter()
        .filter(|name| table.get(*name).is_some_and(is_panic_has_custom_hook))
        .cloned()
        .collect();
    let folded_names = fold_unused_custom_panic_hook_in_funcs_for(table, &has_custom_names, funcs);
    for name in folded_names {
        if let Some(item) = table.get_mut(&name) {
            item.refs.clear();
        }
    }
}

pub(crate) fn fold_unused_custom_panic_hook_in_funcs(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> BTreeSet<JsName> {
    let has_custom_names: BTreeSet<JsName> = funcs
        .keys()
        .filter(|name| table.get(*name).is_some_and(is_panic_has_custom_hook))
        .cloned()
        .collect();
    fold_unused_custom_panic_hook_in_funcs_for(table, &has_custom_names, funcs)
}

pub(crate) fn fold_unused_custom_panic_hook_in_funcs_for(
    table: &BTreeMap<JsName, LinkItem>,
    has_custom_names: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> BTreeSet<JsName> {
    if has_custom_names.is_empty() {
        return BTreeSet::new();
    }
    let mut folded_names: BTreeSet<JsName> = BTreeSet::new();
    for name in has_custom_names {
        let Some(Ok(func)) = funcs.get_mut(name) else {
            continue;
        };
        if !func.params().is_empty() {
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns().cloned() else {
            continue;
        };
        let is_bool_ret = matches!(
            interns.types.get(func.sig.result).map(|d| &d.kind),
            Some(mires_object::jir::types::TypeKind::Bool)
        );
        if !is_bool_ret {
            continue;
        }
        let origin = func
            .blocks
            .get(mires_jir_ssa::repr::RBlockId(0))
            .and_then(|b| b.plain_ops.first().map(|op| op.origin))
            .unwrap_or(mires_object::jir::OriginId(0));
        let mut values = mires_object::index_vec::IndexVec::new();
        let ret_val = values.push(mires_jir_ssa::repr::ValueDef {
            ty: func.sig.result,
            carrier: mires_jir_ssa::repr::Carrier::Baseline,
            origin,
        });
        let mut blocks = mires_object::index_vec::IndexVec::new();
        blocks.push(mires_jir_ssa::repr::RBlock {
            params: Vec::new(),
            plain_ops: vec![mires_jir_ssa::repr::Op {
                result: Some(ret_val),
                origin,
                kind: mires_jir_ssa::repr::OpKind::Const(
                    mires_object::jir::semantic::ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W8,
                    },
                ),
            }],
            term: mires_jir_ssa::repr::RTerm::Return(Some(ret_val)),
        });
        let mut candidate = func.as_func().clone();
        candidate.sig.abi.inline = mires_object::jir::semantic::InlineHint::Always;
        candidate.values = values;
        candidate.cells = mires_object::index_vec::IndexVec::new();
        candidate.blocks = blocks;
        if let Ok(verified) = candidate.into_verified_with_interns::<PreAbi>(&interns) {
            *func = verified;
            folded_names.insert(name.clone());
        }
    }
    if folded_names.is_empty() {
        return folded_names;
    }
    if crate::env::knob_enabled(crate::env::EnvKnob::StrProvDebug) {
        eprintln!(
            "[panic-hook] folded {} unused `has_custom_hook` symbol(s) to false",
            folded_names.len()
        );
    }
    // Directly substitute calls to folded `has_custom_hook()` with `false` even inside `#[cold]`
    // panic functions so Phase O CFG simplification immediately removes dead hook branches.
    let calls_folded_hook = |func: &Func, interns: &crate::jir::Interns| {
        func.blocks.iter().any(|block| {
            block.all_ops().any(|op| {
                matches!(
                    &op.kind,
                    mires_jir_ssa::repr::OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } if args.is_empty()
                        && interns
                            .str(*link_name)
                            .is_some_and(|s| folded_names.contains(s))
                )
            })
        })
    };
    for (fname, res) in funcs.iter_mut() {
        let Ok(func) = res else {
            continue;
        };
        let Some(interns) = table.get(fname).and_then(|it| it.jir.interns()) else {
            continue;
        };
        if !calls_folded_hook(func, interns) {
            continue;
        }
        if let Ok((verified, (), _)) = func.clone().try_pass_tracked_with_interns(interns, |fm| {
            let candidate = fm.raw_mut();
            for block in &mut candidate.blocks {
                for op in &mut block.plain_ops {
                    if let mires_jir_ssa::repr::OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } = &op.kind
                    {
                        if args.is_empty()
                            && interns
                                .str(*link_name)
                                .is_some_and(|s| folded_names.contains(s))
                        {
                            op.kind = mires_jir_ssa::repr::OpKind::Const(
                                mires_object::jir::semantic::ConstTree::Scalar {
                                    bits: 0,
                                    width: mires_object::jir::types::IntWidth::W8,
                                },
                            );
                        }
                    }
                }
                let replace_invoke = match &block.term {
                    mires_jir_ssa::repr::RTerm::Invoke { op, normal, .. } => match &op.kind {
                        mires_jir_ssa::repr::OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            args,
                            ..
                        } if args.is_empty()
                            && interns
                                .str(*link_name)
                                .is_some_and(|s| folded_names.contains(s)) =>
                        {
                            Some((op.result, op.origin, normal.clone()))
                        }
                        _ => None,
                    },
                    _ => None,
                };
                if let Some((result, origin, normal)) = replace_invoke {
                    block.plain_ops.push(mires_jir_ssa::repr::Op {
                        result,
                        origin,
                        kind: mires_jir_ssa::repr::OpKind::Const(
                            mires_object::jir::semantic::ConstTree::Scalar {
                                bits: 0,
                                width: mires_object::jir::types::IntWidth::W8,
                            },
                        ),
                    });
                    block.term = mires_jir_ssa::repr::RTerm::Goto(normal);
                }
            }
        }) {
            *func = verified;
        }
    }
    folded_names
}
