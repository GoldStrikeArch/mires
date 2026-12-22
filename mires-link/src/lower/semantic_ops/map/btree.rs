//! `BTreeMap` semantic-op legality checks, `clone`, and ordered iterator (`Iter`/`Keys`/`Values`/`IntoIter`) emitters.

use std::collections::BTreeSet;

use mires_runtime::rt_helper::ShimHelper;

use crate::item::JsName;
use crate::jir::repr::Carrier;
use crate::jir::semantic::{BodySemantic, StandardOperation};
use crate::jir::types::TypeKind;
use crate::jsast::{self, BinOp, CompoundOp, Expr, Stmt};
use crate::lower::semantic_ops::{slot_type, type_get, LowerCx, SemanticDecline, SignatureSlot};
use crate::ptr;

use super::classify::{
    collection_ty_from_sig, validate_collection_desc, value_is_provably_non_undefined,
    CloneValKind, IterFamily, IterReceiver,
};
use super::collection::{emit_collection_op, CollectionOpCall};
use super::key_layout::{
    check_iter_struct_return, check_ordered_config, check_preserve_key_match, check_usize_return,
    classify_clone_val, expected_iter_item_payload, iter_family_of, iter_kv, lookup_key_lowering,
    map_kv, map_kv_full, none_expr, option_layout, owned_key_lowering, size_hint_layout, some_expr,
    some_expr_for, zst_ref_expr, ExpectedOptionPayload,
};
use super::{
    receiver, JsMapIterMode, JsMapValueMode, MapLowerConfig, MapOp, MapStorage,
    NativeCollectionKind,
};

// -- Legality checks (BTreeMap semantic_ops registry entry points) ---------------------------

pub(in super::super) fn legality_new(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv(cx)?;
    Ok(())
}

pub(in super::super) fn legality_len(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv(cx)?;
    check_usize_return(cx)
}

pub(in super::super) fn legality_is_empty(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv(cx)?;
    if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
        return Err(SemanticDecline::WrongReturnType);
    }
    Ok(())
}

pub(in super::super) fn legality_unit(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv(cx)?;
    crate::lower::semantic_ops::legality_unit_return(cx)
}

pub(in super::super) fn legality_contains_key(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (k_desc, _) = map_kv(cx)?;
    lookup_key_lowering(cx, k_desc)?;
    if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
        return Err(SemanticDecline::WrongReturnType);
    }
    Ok(())
}

pub(in super::super) fn legality_get(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (k_desc, v_desc) = map_kv(cx)?;
    lookup_key_lowering(cx, k_desc)?;
    option_layout(
        cx,
        ExpectedOptionPayload::Ref {
            pointee: v_desc.id,
            mutable: false,
        },
    )?;
    Ok(())
}

pub(in super::super) fn legality_get_mut(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (k_desc, v_desc) = map_kv(cx)?;
    lookup_key_lowering(cx, k_desc)?;
    option_layout(
        cx,
        ExpectedOptionPayload::Ref {
            pointee: v_desc.id,
            mutable: true,
        },
    )?;
    Ok(())
}

pub(in super::super) fn legality_insert(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (k_desc, v_desc) = map_kv(cx)?;
    owned_key_lowering(cx, k_desc)?;
    let val_ty = cx
        .table
        .peeled(slot_type(cx.sig, SignatureSlot::Argument(2))?);
    if val_ty != v_desc.id {
        return Err(SemanticDecline::WrongArgumentType(2));
    }
    option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
    Ok(())
}

pub(in super::super) fn legality_remove(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (k_desc, v_desc) = map_kv(cx)?;
    lookup_key_lowering(cx, k_desc)?;
    option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
    Ok(())
}

fn legality_clone(cx: &LowerCx<'_>, cfg: MapLowerConfig) -> Result<(), SemanticDecline> {
    let kv = map_kv_full(cx)?;
    check_preserve_key_match(kv.k_kind, cfg)?;
    if cx.table.peeled(cx.sig.result) != kv.owner_desc.id {
        return Err(SemanticDecline::WrongReturnType);
    }
    if cfg.preserve_key
        && !(cx.native_string_enabled && cfg.str_repr.is_bytes() && cx.str_repr.is_bytes())
    {
        return Err(SemanticDecline::WrongArgumentType(0));
    }
    if classify_clone_val(cx, kv.v_desc, cfg).is_none() {
        return Err(SemanticDecline::WrongArgumentType(0));
    }
    Ok(())
}

fn legality_iter_op(
    cx: &LowerCx<'_>,
    op: StandardOperation,
    cfg: MapLowerConfig,
) -> Result<(), SemanticDecline> {
    let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
    match op {
        StandardOperation::BTreeMapIter
        | StandardOperation::BTreeMapKeys
        | StandardOperation::BTreeMapValues
        | StandardOperation::BTreeMapIntoIter => {
            let kv = map_kv_full(cx)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            check_iter_struct_return(cx, kv.k_desc.id, kv.v_desc.id)
        }
        StandardOperation::BTreeMapIterNext
        | StandardOperation::BTreeMapIterNextBack
        | StandardOperation::BTreeMapKeysNext
        | StandardOperation::BTreeMapKeysNextBack
        | StandardOperation::BTreeMapValuesNext
        | StandardOperation::BTreeMapValuesNextBack
        | StandardOperation::BTreeMapIntoIterNext
        | StandardOperation::BTreeMapIntoIterNextBack => {
            let kv = iter_kv(cx, IterReceiver::Mutable)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            option_layout(
                cx,
                expected_iter_item_payload(family, kv.k_desc.id, kv.v_desc.id),
            )?;
            Ok(())
        }
        StandardOperation::BTreeMapIterSizeHint
        | StandardOperation::BTreeMapKeysSizeHint
        | StandardOperation::BTreeMapValuesSizeHint
        | StandardOperation::BTreeMapIntoIterSizeHint => {
            let kv = iter_kv(cx, IterReceiver::Shared)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            size_hint_layout(cx)?;
            Ok(())
        }
        StandardOperation::BTreeMapIterLen
        | StandardOperation::BTreeMapKeysLen
        | StandardOperation::BTreeMapValuesLen
        | StandardOperation::BTreeMapIntoIterLen => {
            let kv = iter_kv(cx, IterReceiver::Shared)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            check_usize_return(cx)
        }
        StandardOperation::BTreeMapIterClone
        | StandardOperation::BTreeMapKeysClone
        | StandardOperation::BTreeMapValuesClone => {
            let kv = iter_kv(cx, IterReceiver::Shared)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            if cx.table.peeled(cx.sig.result) != kv.owner_desc.id {
                return Err(SemanticDecline::WrongReturnType);
            }
            Ok(())
        }
        StandardOperation::BTreeMapIterDefault
        | StandardOperation::BTreeMapKeysDefault
        | StandardOperation::BTreeMapValuesDefault
        | StandardOperation::BTreeMapIntoIterDefault => {
            let kv = iter_kv(cx, IterReceiver::None)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)
        }
        StandardOperation::BTreeMapIntoIterDrop => {
            let kv = iter_kv(cx, IterReceiver::MutableOrValue)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            crate::lower::semantic_ops::legality_unit_return(cx)
        }
        _ => Err(SemanticDecline::UnsupportedOperation(op)),
    }
}

pub(in super::super) fn legality_with_config(
    cx: &LowerCx<'_>,
    op: StandardOperation,
    cfg: MapLowerConfig,
) -> Result<(), SemanticDecline> {
    match op {
        StandardOperation::BTreeMapNew => {
            let kv = map_kv_full(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)
        }
        StandardOperation::BTreeMapLen => {
            let kv = map_kv_full(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            check_usize_return(cx)
        }
        StandardOperation::BTreeMapIsEmpty => {
            let kv = map_kv_full(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            legality_is_empty(cx)
        }
        StandardOperation::BTreeMapClear | StandardOperation::BTreeMapDrop => {
            let kv = map_kv_full(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            crate::lower::semantic_ops::legality_unit_return(cx)
        }
        StandardOperation::BTreeMapContainsKey => {
            let kv = map_kv_full(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            legality_contains_key(cx)
        }
        StandardOperation::BTreeMapGet => {
            let kv = map_kv_full(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            legality_get(cx)
        }
        StandardOperation::BTreeMapGetMut => {
            let kv = map_kv_full(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            legality_get_mut(cx)
        }
        StandardOperation::BTreeMapInsert => {
            let kv = map_kv_full(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            legality_insert(cx)
        }
        StandardOperation::BTreeMapRemove => {
            let kv = map_kv_full(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            legality_remove(cx)
        }
        StandardOperation::BTreeMapClone => legality_clone(cx, cfg),
        _ => legality_iter_op(cx, op, cfg),
    }
}

pub(in super::super) fn legality_default(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let BodySemantic::Standard(op) = cx.semantic else {
        return Err(SemanticDecline::NotAStandardOperation);
    };
    legality_with_config(
        cx,
        op,
        MapLowerConfig {
            str_repr: cx.str_repr,
            preserve_key: false,
        },
    )
}

// -- Emitters (BTreeMap semantic_ops registry entry points) ----------------------------------

fn emit_btree_registry_op(
    cx: &LowerCx<'_>,
    op: MapOp,
    cfg: MapLowerConfig,
    values: JsMapValueMode,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let (map_ty, _) = collection_ty_from_sig(cx, op)?;
    let validated = validate_collection_desc(cx, NativeCollectionKind::BTreeMap, map_ty)?;
    emit_collection_op(CollectionOpCall {
        cx,
        kind: NativeCollectionKind::BTreeMap,
        op,
        storage: MapStorage::JsMap {
            values,
            iter: JsMapIterMode::Live,
        },
        cfg,
        validated: &validated,
        helpers,
        refs,
    })
}

pub(in super::super) fn btree_map_new(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    emit_btree_registry_op(
        cx,
        MapOp::New,
        MapLowerConfig::default(),
        JsMapValueMode::BoxedSlot,
        helpers,
        refs,
    )
}

pub(in super::super) fn btree_map_len(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    emit_btree_registry_op(
        cx,
        MapOp::Len,
        MapLowerConfig::default(),
        JsMapValueMode::BoxedSlot,
        helpers,
        refs,
    )
}

pub(in super::super) fn btree_map_is_empty(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    emit_btree_registry_op(
        cx,
        MapOp::IsEmpty,
        MapLowerConfig::default(),
        JsMapValueMode::BoxedSlot,
        helpers,
        refs,
    )
}

pub(in super::super) fn btree_map_clear(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let op = if matches!(
        cx.semantic,
        BodySemantic::DropGlue { .. } | BodySemantic::Standard(StandardOperation::BTreeMapDrop)
    ) {
        MapOp::Drop
    } else {
        MapOp::Clear
    };
    emit_btree_registry_op(
        cx,
        op,
        MapLowerConfig::default(),
        JsMapValueMode::BoxedSlot,
        helpers,
        refs,
    )
}

pub(in super::super) fn btree_map_contains_key(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    emit_btree_registry_op(
        cx,
        MapOp::ContainsKey,
        MapLowerConfig::default(),
        JsMapValueMode::BoxedSlot,
        helpers,
        refs,
    )
}

pub(in super::super) fn btree_map_get(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let op = if matches!(
        cx.semantic,
        BodySemantic::Standard(StandardOperation::BTreeMapGetMut)
    ) {
        MapOp::GetMut
    } else {
        MapOp::Get
    };
    emit_btree_registry_op(
        cx,
        op,
        MapLowerConfig::default(),
        JsMapValueMode::BoxedSlot,
        helpers,
        refs,
    )
}

pub(in super::super) fn btree_map_insert(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    emit_btree_registry_op(
        cx,
        MapOp::Insert,
        MapLowerConfig::default(),
        JsMapValueMode::BoxedSlot,
        helpers,
        refs,
    )
}

pub(in super::super) fn btree_map_remove(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    emit_btree_registry_op(
        cx,
        MapOp::Remove,
        MapLowerConfig::default(),
        JsMapValueMode::BoxedSlot,
        helpers,
        refs,
    )
}

fn clone_native_str_expr(expr: Expr) -> Expr {
    let s = jsast::member(expr, "s");
    jsast::object_of(vec![("s", s.clone()), ("cap", jsast::member(s, "length"))])
}

fn emit_btree_map_clone(
    cx: &LowerCx<'_>,
    cfg: MapLowerConfig,
    values: JsMapValueMode,
) -> Result<Vec<Stmt>, SemanticDecline> {
    legality_clone(cx, cfg)?;
    let kv = map_kv_full(cx)?;
    let unboxed_values = values.is_unboxed();
    if unboxed_values
        && (cfg.preserve_key
            || (!kv.v_desc.js.is_indirect
                && !value_is_provably_non_undefined(cx.table, kv.raw_v_ty, cx.str_repr)))
    {
        return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
    }
    let val_kind =
        classify_clone_val(cx, kv.v_desc, cfg).ok_or(SemanticDecline::WrongArgumentType(0))?;
    let entry_clone = if cfg.preserve_key {
        let cloned_k = clone_native_str_expr(jsast::index(jsast::id("$nv"), jsast::num(1)));
        let cloned_v = match val_kind {
            CloneValKind::Zst => jsast::num(0),
            CloneValKind::DirectCopy => jsast::index(jsast::id("$nv"), jsast::num(0)),
            CloneValKind::NativeString => {
                clone_native_str_expr(jsast::index(jsast::id("$nv"), jsast::num(0)))
            }
        };
        jsast::array(vec![cloned_v, cloned_k])
    } else {
        match val_kind {
            CloneValKind::Zst => jsast::num(0),
            CloneValKind::DirectCopy if unboxed_values => jsast::id("$nv"),
            CloneValKind::DirectCopy => {
                jsast::array(vec![jsast::index(jsast::id("$nv"), jsast::num(0))])
            }
            CloneValKind::NativeString => clone_native_str_expr(jsast::id("$nv")),
        }
    };
    let copy_fn = jsast::arrow_block(
        vec!["$nv".to_owned(), "$nk".to_owned()],
        vec![jsast::expr_stmt(jsast::method_call(
            jsast::id("$nm"),
            "set",
            vec![jsast::id("$nk"), entry_clone],
        ))],
    );
    Ok(vec![
        jsast::const_("$nm", jsast::new(jsast::id("Map"), vec![])),
        jsast::expr_stmt(jsast::method_call(receiver(), "forEach", vec![copy_fn])),
        jsast::ret(jsast::id("$nm")),
    ])
}

fn emit_sorted_snapshot(
    cx: &LowerCx<'_>,
    family: IterFamily,
    cfg: MapLowerConfig,
    values: JsMapValueMode,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let kv = map_kv_full(cx)?;
    check_ordered_config(cx, kv.k_kind, family, cfg)?;
    check_iter_struct_return(cx, kv.k_desc.id, kv.v_desc.id)?;
    if values.is_unboxed()
        && (cfg.preserve_key || matches!(family, IterFamily::Iter | IterFamily::Values))
    {
        return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
    }

    let fast_str_vals = cfg.preserve_key && cx.native_string_enabled;
    let keys_only = !cfg.preserve_key && family == IterFamily::Keys;
    let source = if fast_str_vals {
        jsast::method_call(receiver(), "values", vec![])
    } else if keys_only {
        jsast::method_call(receiver(), "keys", vec![])
    } else {
        receiver()
    };
    let arr_expr = jsast::method_call(jsast::id("Array"), "from", vec![source]);
    let key_of = |param: &str| {
        if fast_str_vals {
            jsast::member(jsast::index(jsast::id(param), jsast::num(1)), "s")
        } else if keys_only {
            jsast::id(param)
        } else {
            jsast::index(jsast::id(param), jsast::num(0))
        }
    };
    let cmp = jsast::arrow(
        vec!["$x".to_owned(), "$y".to_owned()],
        jsast::cond(
            jsast::binary(BinOp::Lt, key_of("$x"), key_of("$y")),
            jsast::num(-1),
            jsast::cond(
                jsast::binary(BinOp::Gt, key_of("$x"), key_of("$y")),
                jsast::num(1),
                jsast::num(0),
            ),
        ),
    );
    Ok(vec![
        jsast::const_("$na", arr_expr),
        jsast::if_(
            jsast::binary(
                BinOp::Gt,
                jsast::member(jsast::id("$na"), "length"),
                jsast::num(1),
            ),
            vec![jsast::expr_stmt(jsast::method_call(
                jsast::id("$na"),
                "sort",
                vec![cmp],
            ))],
        ),
        jsast::ret(jsast::object_of(vec![
            ("a", jsast::id("$na")),
            ("i", jsast::num(0)),
            ("e", jsast::member(jsast::id("$na"), "length")),
        ])),
    ])
}

fn emit_iter_step(
    cx: &LowerCx<'_>,
    family: IterFamily,
    reverse: bool,
    cfg: MapLowerConfig,
    values: JsMapValueMode,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let kv = iter_kv(cx, IterReceiver::Mutable)?;
    check_ordered_config(cx, kv.k_kind, family, cfg)?;
    let unboxed_values = values.is_unboxed();
    if unboxed_values
        && (cfg.preserve_key
            || matches!(family, IterFamily::Iter | IterFamily::Values)
            || (!kv.v_desc.js.is_indirect
                && !value_is_provably_non_undefined(cx.table, kv.raw_v_ty, cx.str_repr)))
    {
        return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
    }
    let (none_idx, some_idx, some_field) = option_layout(
        cx,
        expected_iter_item_payload(family, kv.k_desc.id, kv.v_desc.id),
    )?;
    let empty_guard = jsast::if_(
        jsast::binary(
            BinOp::Ge,
            jsast::member(receiver(), "i"),
            jsast::member(receiver(), "e"),
        ),
        vec![jsast::ret(none_expr(cx, none_idx)?)],
    );

    let fast_str_vals = cfg.preserve_key && cx.native_string_enabled;
    let keys_only = !cfg.preserve_key && family == IterFamily::Keys;
    if keys_only {
        let mut stmts = vec![empty_guard];
        if reverse {
            stmts.push(jsast::const_(
                "$ni",
                jsast::binary(BinOp::Sub, jsast::member(receiver(), "e"), jsast::num(1)),
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(receiver(), "e"),
                jsast::id("$ni"),
            ));
        } else {
            stmts.push(jsast::const_("$ni", jsast::member(receiver(), "i")));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(receiver(), "i"),
                jsast::binary(BinOp::Add, jsast::id("$ni"), jsast::num(1)),
            ));
        }
        let k_ref = ptr::slot(jsast::member(receiver(), "a"), jsast::id("$ni"));
        stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, k_ref)?));
        return Ok(stmts);
    }

    let mut stmts = vec![empty_guard];
    if reverse {
        stmts.push(jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Sub,
            jsast::AssignTarget::member(receiver(), "e"),
            jsast::num(1),
        )));
        stmts.push(jsast::const_(
            "$ne",
            jsast::index(
                jsast::member(receiver(), "a"),
                jsast::member(receiver(), "e"),
            ),
        ));
    } else {
        stmts.push(jsast::const_(
            "$ne",
            jsast::index(
                jsast::member(receiver(), "a"),
                jsast::member(receiver(), "i"),
            ),
        ));
        stmts.push(jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Add,
            jsast::AssignTarget::member(receiver(), "i"),
            jsast::num(1),
        )));
    }

    let v_zst = kv.v_desc.layout.is_zst();
    let v_indirect = kv.v_desc.js.is_indirect;
    let payload = if fast_str_vals {
        // `$ne` is `[v, orig_k]`
        let slot_val_ref = |base: Expr| {
            if v_zst {
                zst_ref_expr(kv.v_desc)
            } else if v_indirect {
                jsast::index(base, jsast::num(0))
            } else {
                ptr::slot(base, jsast::num(0))
            }
        };
        match family {
            IterFamily::Iter => jsast::array(vec![
                jsast::index(jsast::id("$ne"), jsast::num(1)),
                slot_val_ref(jsast::id("$ne")),
            ]),
            IterFamily::Keys => jsast::index(jsast::id("$ne"), jsast::num(1)),
            IterFamily::Values => slot_val_ref(jsast::id("$ne")),
            IterFamily::IntoIter => jsast::array(vec![
                jsast::index(jsast::id("$ne"), jsast::num(1)),
                if v_zst {
                    jsast::undefined()
                } else {
                    jsast::index(jsast::id("$ne"), jsast::num(0))
                },
            ]),
        }
    } else if cfg.preserve_key {
        // `$ne` is `[k_js, [v, orig_k]]`
        stmts.push(jsast::const_(
            "$ns",
            jsast::index(jsast::id("$ne"), jsast::num(1)),
        ));
        let slot_val_ref = |base: Expr| {
            if v_zst {
                zst_ref_expr(kv.v_desc)
            } else if v_indirect {
                jsast::index(base, jsast::num(0))
            } else {
                ptr::slot(base, jsast::num(0))
            }
        };
        match family {
            IterFamily::Iter => jsast::array(vec![
                jsast::index(jsast::id("$ns"), jsast::num(1)),
                slot_val_ref(jsast::id("$ns")),
            ]),
            IterFamily::Keys => jsast::index(jsast::id("$ns"), jsast::num(1)),
            IterFamily::Values => slot_val_ref(jsast::id("$ns")),
            IterFamily::IntoIter => jsast::array(vec![
                jsast::index(jsast::id("$ns"), jsast::num(1)),
                if v_zst {
                    jsast::undefined()
                } else {
                    jsast::index(jsast::id("$ns"), jsast::num(0))
                },
            ]),
        }
    } else {
        // `$ne` is `[k_js, val_or_box]`
        let val_ref = if v_zst {
            zst_ref_expr(kv.v_desc)
        } else if v_indirect {
            jsast::index(jsast::id("$ne"), jsast::num(1))
        } else {
            ptr::slot(jsast::index(jsast::id("$ne"), jsast::num(1)), jsast::num(0))
        };
        match family {
            IterFamily::Iter => {
                jsast::array(vec![ptr::slot(jsast::id("$ne"), jsast::num(0)), val_ref])
            }
            IterFamily::Values => val_ref,
            IterFamily::IntoIter => {
                let owned_v = if v_zst {
                    jsast::undefined()
                } else if v_indirect || unboxed_values {
                    jsast::index(jsast::id("$ne"), jsast::num(1))
                } else {
                    jsast::index(jsast::index(jsast::id("$ne"), jsast::num(1)), jsast::num(0))
                };
                jsast::array(vec![jsast::index(jsast::id("$ne"), jsast::num(0)), owned_v])
            }
            IterFamily::Keys => unreachable!("keys_only handled above"),
        }
    };

    stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
    Ok(stmts)
}

fn emit_iter_size_hint(
    cx: &LowerCx<'_>,
    family: IterFamily,
    cfg: MapLowerConfig,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let kv = iter_kv(cx, IterReceiver::Shared)?;
    check_ordered_config(cx, kv.k_kind, family, cfg)?;
    let (hi_ty, some_idx, some_field) = size_hint_layout(cx)?;
    let hi_some = some_expr_for(cx, hi_ty, some_idx, some_field, jsast::id("$nl"))?;
    Ok(vec![
        jsast::const_(
            "$nl",
            jsast::binary(
                BinOp::Sub,
                jsast::member(receiver(), "e"),
                jsast::member(receiver(), "i"),
            ),
        ),
        jsast::ret(jsast::array(vec![jsast::id("$nl"), hi_some])),
    ])
}

fn emit_iter_len(
    cx: &LowerCx<'_>,
    family: IterFamily,
    cfg: MapLowerConfig,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let kv = iter_kv(cx, IterReceiver::Shared)?;
    check_ordered_config(cx, kv.k_kind, family, cfg)?;
    check_usize_return(cx)?;
    Ok(vec![jsast::ret(jsast::binary(
        BinOp::Sub,
        jsast::member(receiver(), "e"),
        jsast::member(receiver(), "i"),
    ))])
}

fn emit_iter_clone(
    cx: &LowerCx<'_>,
    family: IterFamily,
    cfg: MapLowerConfig,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let kv = iter_kv(cx, IterReceiver::Shared)?;
    check_ordered_config(cx, kv.k_kind, family, cfg)?;
    if cx.table.peeled(cx.sig.result) != kv.owner_desc.id {
        return Err(SemanticDecline::WrongReturnType);
    }
    Ok(vec![jsast::ret(jsast::object_of(vec![
        ("a", jsast::member(receiver(), "a")),
        ("i", jsast::member(receiver(), "i")),
        ("e", jsast::member(receiver(), "e")),
    ]))])
}

fn emit_iter_default(
    cx: &LowerCx<'_>,
    family: IterFamily,
    cfg: MapLowerConfig,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let kv = iter_kv(cx, IterReceiver::None)?;
    check_ordered_config(cx, kv.k_kind, family, cfg)?;
    Ok(vec![jsast::ret(jsast::object_of(vec![
        ("a", jsast::array(vec![])),
        ("i", jsast::num(0)),
        ("e", jsast::num(0)),
    ]))])
}

fn emit_into_iter_drop(
    cx: &LowerCx<'_>,
    cfg: MapLowerConfig,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let kv = iter_kv(cx, IterReceiver::MutableOrValue)?;
    check_ordered_config(cx, kv.k_kind, IterFamily::IntoIter, cfg)?;
    crate::lower::semantic_ops::legality_unit_return(cx)?;
    Ok(vec![jsast::ret_void()])
}

pub(in super::super) fn lower_with_value_mode(
    cx: &LowerCx<'_>,
    op: StandardOperation,
    cfg: MapLowerConfig,
    values: JsMapValueMode,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    match op {
        StandardOperation::BTreeMapNew => {
            emit_btree_registry_op(cx, MapOp::New, cfg, values, helpers, refs)
        }
        StandardOperation::BTreeMapLen => {
            emit_btree_registry_op(cx, MapOp::Len, cfg, values, helpers, refs)
        }
        StandardOperation::BTreeMapIsEmpty => {
            emit_btree_registry_op(cx, MapOp::IsEmpty, cfg, values, helpers, refs)
        }
        StandardOperation::BTreeMapClear => {
            emit_btree_registry_op(cx, MapOp::Clear, cfg, values, helpers, refs)
        }
        StandardOperation::BTreeMapDrop => {
            emit_btree_registry_op(cx, MapOp::Drop, cfg, values, helpers, refs)
        }
        StandardOperation::BTreeMapContainsKey => {
            emit_btree_registry_op(cx, MapOp::ContainsKey, cfg, values, helpers, refs)
        }
        StandardOperation::BTreeMapGet => {
            emit_btree_registry_op(cx, MapOp::Get, cfg, values, helpers, refs)
        }
        StandardOperation::BTreeMapGetMut => {
            emit_btree_registry_op(cx, MapOp::GetMut, cfg, values, helpers, refs)
        }
        StandardOperation::BTreeMapInsert => {
            emit_btree_registry_op(cx, MapOp::Insert, cfg, values, helpers, refs)
        }
        StandardOperation::BTreeMapRemove => {
            emit_btree_registry_op(cx, MapOp::Remove, cfg, values, helpers, refs)
        }
        StandardOperation::BTreeMapClone => emit_btree_map_clone(cx, cfg, values),
        StandardOperation::BTreeMapIter
        | StandardOperation::BTreeMapKeys
        | StandardOperation::BTreeMapValues
        | StandardOperation::BTreeMapIntoIter => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            emit_sorted_snapshot(cx, family, cfg, values)
        }
        StandardOperation::BTreeMapIterNext
        | StandardOperation::BTreeMapKeysNext
        | StandardOperation::BTreeMapValuesNext
        | StandardOperation::BTreeMapIntoIterNext => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            emit_iter_step(cx, family, false, cfg, values)
        }
        StandardOperation::BTreeMapIterNextBack
        | StandardOperation::BTreeMapKeysNextBack
        | StandardOperation::BTreeMapValuesNextBack
        | StandardOperation::BTreeMapIntoIterNextBack => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            emit_iter_step(cx, family, true, cfg, values)
        }
        StandardOperation::BTreeMapIterSizeHint
        | StandardOperation::BTreeMapKeysSizeHint
        | StandardOperation::BTreeMapValuesSizeHint
        | StandardOperation::BTreeMapIntoIterSizeHint => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            emit_iter_size_hint(cx, family, cfg)
        }
        StandardOperation::BTreeMapIterLen
        | StandardOperation::BTreeMapKeysLen
        | StandardOperation::BTreeMapValuesLen
        | StandardOperation::BTreeMapIntoIterLen => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            emit_iter_len(cx, family, cfg)
        }
        StandardOperation::BTreeMapIterClone
        | StandardOperation::BTreeMapKeysClone
        | StandardOperation::BTreeMapValuesClone => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            emit_iter_clone(cx, family, cfg)
        }
        StandardOperation::BTreeMapIterDefault
        | StandardOperation::BTreeMapKeysDefault
        | StandardOperation::BTreeMapValuesDefault
        | StandardOperation::BTreeMapIntoIterDefault => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            emit_iter_default(cx, family, cfg)
        }
        StandardOperation::BTreeMapIntoIterDrop => emit_into_iter_drop(cx, cfg),
        _ => Err(SemanticDecline::UnsupportedOperation(op)),
    }
}

pub(in super::super) fn lower_default(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let BodySemantic::Standard(op) = cx.semantic else {
        return Err(SemanticDecline::NotAStandardOperation);
    };
    lower_with_value_mode(
        cx,
        op,
        MapLowerConfig {
            str_repr: cx.str_repr,
            preserve_key: false,
        },
        JsMapValueMode::BoxedSlot,
        helpers,
        refs,
    )
}
