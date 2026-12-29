//! `BTreeMap` semantic-op legality checks, `clone`, and ordered iterator (`Iter`/`Keys`/`Values`/`IntoIter`) emitters.

use std::collections::BTreeSet;

use mires_runtime::rt_helper::ShimHelper;

use crate::item::JsName;
use crate::jir::repr::Carrier;
use crate::jir::semantic::{BodySemantic, StandardOperation};
use crate::jir::types::{
    AdtKind, AllocatorIdentity, NominalAbi, PinnedBoundary, RepresentationCandidate, TypeId,
    TypeKind,
};
use crate::jsast::{self, BinOp, CompoundOp, Expr, Stmt};
use crate::lower::semantic_ops::{slot_type, type_get, LowerCx, SemanticDecline, SignatureSlot};
use crate::ptr;

use super::classify::{
    classify_key, collection_ty_from_sig, validate_collection_desc,
    value_is_provably_non_undefined, CloneValKind, IterFamily, IterReceiver, KeyKind,
};
use super::collection::{emit_collection_op, CollectionOpCall};
use super::key_layout::{
    bind_receiver, check_iter_struct_return, check_ordered_config, check_preserve_key_match,
    check_usize_return, classify_clone_val, emit_key, expected_iter_item_payload, iter_family_of,
    iter_kv, lookup_key_lowering, map_kv, map_kv_full, none_expr, option_layout,
    owned_key_lowering, size_hint_layout, some_expr, some_expr_for, zst_ref_expr, BTreeMapKv,
    ExpectedOptionPayload,
};
use super::{
    emit_rt_call, receiver, receiver_access, JsMapIterMode, JsMapValueMode, MapLowerConfig, MapOp,
    MapStorage, NativeCollectionKind,
};

fn validate_kv_allow_drop<'a>(
    cx: &LowerCx<'a>,
    args: &[TypeId],
) -> Result<
    (
        &'a crate::jir::types::TypeDescriptor,
        KeyKind,
        TypeId,
        &'a crate::jir::types::TypeDescriptor,
        bool,
    ),
    SemanticDecline,
> {
    let (Some(&k_ty), Some(&raw_v_ty)) = (args.first(), args.get(1)) else {
        return Err(SemanticDecline::UnknownElementLayout);
    };
    let k_desc = type_get(cx.table, k_ty)?;
    let Some(k_kind) = classify_key(cx.table, k_desc) else {
        return Err(SemanticDecline::WrongArgumentType(1));
    };
    let v_desc = type_get(cx.table, cx.table.peeled(raw_v_ty))?;
    if !v_desc.layout.is_sized() {
        return Err(SemanticDecline::ZeroSizedElement);
    }
    if v_desc.layout.size().is_none() || v_desc.layout.align().is_none() {
        return Err(SemanticDecline::UnknownElementLayout);
    }
    let v_needs_drop = !crate::lower::semantic_ops::drop::element_drop_is_trivially_nonthrowing(
        cx.table, cx.interns, raw_v_ty,
    );
    Ok((k_desc, k_kind, raw_v_ty, v_desc, v_needs_drop))
}

fn map_kv_allow_drop<'a>(cx: &LowerCx<'a>) -> Result<(BTreeMapKv<'a>, bool), SemanticDecline> {
    match map_kv_full(cx) {
        Ok(kv) => return Ok((kv, false)),
        Err(SemanticDecline::ElementHasOwnDrop) => {}
        Err(err) => return Err(err),
    }
    let mut map_ty = match cx.semantic {
        BodySemantic::DropGlue { ty: dropped, .. } => dropped,
        BodySemantic::Standard(StandardOperation::BTreeMapNew) => cx.sig.result,
        BodySemantic::Standard(op) if op.is_btree_map_direct_op() => cx
            .sig
            .arguments
            .first()
            .copied()
            .ok_or(SemanticDecline::WrongArgumentType(0))?,
        BodySemantic::Standard(op) => return Err(SemanticDecline::UnsupportedOperation(op)),
        BodySemantic::Ordinary
        | BodySemantic::StdContainerDrop
        | BodySemantic::PanicImpl
        | BodySemantic::JsExport
        | BodySemantic::JsExportUnchecked
        | BodySemantic::JsExportOut
        | BodySemantic::JsMarshalToJs
        | BodySemantic::JsMarshalFromJs
        | BodySemantic::JsCodecToJs
        | BodySemantic::JsCodecFromJs => {
            return Err(SemanticDecline::NotAStandardOperation);
        }
    };
    if let TypeKind::Reference { pointee, .. } = type_get(cx.table, map_ty)?.kind {
        map_ty = pointee;
    }
    let map_desc = type_get(cx.table, cx.table.peeled(map_ty))?;
    if map_desc.candidate() != RepresentationCandidate::BTreeMap
        || map_desc.abi() != NominalAbi::Rust
        || map_desc.allocator() != AllocatorIdentity::Global
        || map_desc.boundary() != PinnedBoundary::None
        || !map_desc.layout.is_sized()
        || map_desc.layout.is_zst()
    {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    }
    let TypeKind::Adt { args, .. } = &map_desc.kind else {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    };
    let (k_desc, k_kind, raw_v_ty, v_desc, v_needs_drop) = validate_kv_allow_drop(cx, args)?;
    Ok((
        BTreeMapKv {
            owner_desc: map_desc,
            k_desc,
            k_kind,
            raw_v_ty,
            v_desc,
        },
        v_needs_drop,
    ))
}

fn iter_kv_allow_drop<'a>(
    cx: &LowerCx<'a>,
    recv: IterReceiver,
) -> Result<(BTreeMapKv<'a>, bool), SemanticDecline> {
    match iter_kv(cx, recv) {
        Ok(kv) => return Ok((kv, false)),
        Err(SemanticDecline::ElementHasOwnDrop) => {}
        Err(err) => return Err(err),
    }
    let raw_ty = match recv {
        IterReceiver::None => cx.sig.result,
        IterReceiver::Shared | IterReceiver::Mutable | IterReceiver::MutableOrValue => {
            let arg0 = *cx
                .sig
                .arguments
                .first()
                .ok_or(SemanticDecline::WrongArgumentType(0))?;
            match (recv, &type_get(cx.table, cx.table.peeled(arg0))?.kind) {
                (
                    IterReceiver::Shared,
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    },
                ) => *pointee,
                (
                    IterReceiver::Mutable | IterReceiver::MutableOrValue,
                    TypeKind::Reference {
                        pointee,
                        mutable: true,
                    },
                ) => *pointee,
                (IterReceiver::MutableOrValue, TypeKind::Adt { .. }) => arg0,
                _ => {
                    return Err(SemanticDecline::WrongReferenceKind(
                        SignatureSlot::Argument(0),
                    ))
                }
            }
        }
    };
    let iter_desc = type_get(cx.table, cx.table.peeled(raw_ty))?;
    if !iter_desc.layout.is_sized() || iter_desc.layout.is_zst() {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    }
    let TypeKind::Adt {
        args,
        kind: AdtKind::Struct { .. },
        ..
    } = &iter_desc.kind
    else {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    };
    let (k_desc, k_kind, raw_v_ty, v_desc, v_needs_drop) = validate_kv_allow_drop(cx, args)?;
    Ok((
        BTreeMapKv {
            owner_desc: iter_desc,
            k_desc,
            k_kind,
            raw_v_ty,
            v_desc,
        },
        v_needs_drop,
    ))
}

// -- Legality checks (BTreeMap semantic_ops registry entry points) ---------------------------

pub(in super::super) fn legality_new(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    match map_kv(cx) {
        Ok(_) => Ok(()),
        Err(SemanticDecline::ElementHasOwnDrop) => map_kv_allow_drop(cx).map(|_| ()),
        Err(err) => Err(err),
    }
}

pub(in super::super) fn legality_len(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv_allow_drop(cx)?;
    check_usize_return(cx)
}

pub(in super::super) fn legality_is_empty(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv_allow_drop(cx)?;
    if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
        return Err(SemanticDecline::WrongReturnType);
    }
    Ok(())
}

pub(in super::super) fn legality_unit(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv_allow_drop(cx)?;
    crate::lower::semantic_ops::legality_unit_return(cx)
}

pub(in super::super) fn legality_contains_key(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (kv, _) = map_kv_allow_drop(cx)?;
    lookup_key_lowering(cx, kv.k_desc)?;
    if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
        return Err(SemanticDecline::WrongReturnType);
    }
    Ok(())
}

pub(in super::super) fn legality_get(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (kv, _) = map_kv_allow_drop(cx)?;
    lookup_key_lowering(cx, kv.k_desc)?;
    option_layout(
        cx,
        ExpectedOptionPayload::Ref {
            pointee: kv.v_desc.id,
            mutable: false,
        },
    )?;
    Ok(())
}

pub(in super::super) fn legality_get_mut(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (kv, _) = map_kv_allow_drop(cx)?;
    lookup_key_lowering(cx, kv.k_desc)?;
    option_layout(
        cx,
        ExpectedOptionPayload::Ref {
            pointee: kv.v_desc.id,
            mutable: true,
        },
    )?;
    Ok(())
}

pub(in super::super) fn legality_insert(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (kv, _) = map_kv_allow_drop(cx)?;
    owned_key_lowering(cx, kv.k_desc)?;
    let val_ty = cx
        .table
        .peeled(slot_type(cx.sig, SignatureSlot::Argument(2))?);
    if val_ty != kv.v_desc.id {
        return Err(SemanticDecline::WrongArgumentType(2));
    }
    option_layout(cx, ExpectedOptionPayload::Value(kv.v_desc.id))?;
    Ok(())
}

pub(in super::super) fn legality_remove(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (kv, _) = map_kv_allow_drop(cx)?;
    lookup_key_lowering(cx, kv.k_desc)?;
    option_layout(cx, ExpectedOptionPayload::Value(kv.v_desc.id))?;
    Ok(())
}

fn legality_clone(cx: &LowerCx<'_>, cfg: MapLowerConfig) -> Result<(), SemanticDecline> {
    let (kv, _) = map_kv_allow_drop(cx)?;
    check_preserve_key_match(kv.k_kind, cfg)?;
    if cx.table.peeled(cx.sig.result) != kv.owner_desc.id {
        return Err(SemanticDecline::WrongReturnType);
    }
    if cfg.preserve_key
        && !(cx.native_string_enabled && cfg.str_repr.is_bytes() && cx.str_repr.is_bytes())
    {
        return Err(SemanticDecline::WrongArgumentType(0));
    }
    if classify_clone_val(
        cx,
        kv.raw_v_ty,
        kv.v_desc,
        cfg,
        &super::MapProofs::default(),
    )
    .is_none()
    {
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
            let (kv, _) = map_kv_allow_drop(cx)?;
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
            let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::Mutable)?;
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
            let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::Shared)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            size_hint_layout(cx)?;
            Ok(())
        }
        StandardOperation::BTreeMapIterLen
        | StandardOperation::BTreeMapKeysLen
        | StandardOperation::BTreeMapValuesLen
        | StandardOperation::BTreeMapIntoIterLen => {
            let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::Shared)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            check_usize_return(cx)
        }
        StandardOperation::BTreeMapIterClone
        | StandardOperation::BTreeMapKeysClone
        | StandardOperation::BTreeMapValuesClone => {
            let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::Shared)?;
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
            let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::None)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)
        }
        StandardOperation::BTreeMapIntoIterDrop => {
            let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::MutableOrValue)?;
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
            let (kv, _) = map_kv_allow_drop(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)
        }
        StandardOperation::BTreeMapLen => {
            let (kv, _) = map_kv_allow_drop(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            check_usize_return(cx)
        }
        StandardOperation::BTreeMapIsEmpty => {
            let (kv, _) = map_kv_allow_drop(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            legality_is_empty(cx)
        }
        StandardOperation::BTreeMapClear | StandardOperation::BTreeMapDrop => {
            let (kv, _) = map_kv_allow_drop(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            crate::lower::semantic_ops::legality_unit_return(cx)
        }
        StandardOperation::BTreeMapContainsKey => {
            let (kv, _) = map_kv_allow_drop(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            legality_contains_key(cx)
        }
        StandardOperation::BTreeMapGet => {
            let (kv, _) = map_kv_allow_drop(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            legality_get(cx)
        }
        StandardOperation::BTreeMapGetMut => {
            let (kv, _) = map_kv_allow_drop(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            legality_get_mut(cx)
        }
        StandardOperation::BTreeMapInsert => {
            let (kv, _) = map_kv_allow_drop(cx)?;
            check_preserve_key_match(kv.k_kind, cfg)?;
            legality_insert(cx)
        }
        StandardOperation::BTreeMapRemove => {
            let (kv, _) = map_kv_allow_drop(cx)?;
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

fn bt_res(helpers: &mut BTreeSet<ShimHelper>, idx: u32) -> Expr {
    helpers.insert(ShimHelper::BtRes);
    jsast::index(
        jsast::member(jsast::id("__rt"), ShimHelper::BtRes.name()),
        jsast::num(f64::from(idx)),
    )
}

fn bt_cmp_expr(k_kind: KeyKind, cfg: MapLowerConfig) -> Expr {
    if k_kind == KeyKind::StrRef && !cfg.str_repr.is_bytes() {
        jsast::num(1)
    } else {
        jsast::null()
    }
}

fn bt_val_ref(
    node: Expr,
    idx: Expr,
    v_desc: &crate::jir::types::TypeDescriptor,
    preserve_key: bool,
) -> Expr {
    if v_desc.layout.is_zst() {
        zst_ref_expr(v_desc)
    } else if preserve_key {
        let pair = jsast::index(jsast::member(node, "v"), idx);
        if v_desc.js.is_indirect {
            jsast::index(pair, jsast::num(0))
        } else {
            ptr::slot(pair, jsast::num(0))
        }
    } else if v_desc.js.is_indirect {
        jsast::index(jsast::member(node, "v"), idx)
    } else {
        ptr::slot(jsast::member(node, "v"), idx)
    }
}

fn bt_key_ref(node: Expr, idx: Expr, preserve_key: bool) -> Expr {
    if preserve_key {
        jsast::index(jsast::index(jsast::member(node, "v"), idx), jsast::num(1))
    } else {
        ptr::slot(jsast::member(node, "k"), idx)
    }
}

fn bt_drop_cb(
    glue: &JsName,
    v_desc: &crate::jir::types::TypeDescriptor,
    preserve_key: bool,
) -> Expr {
    let arg = if v_desc.layout.is_zst() {
        zst_ref_expr(v_desc)
    } else if preserve_key {
        if v_desc.js.is_indirect {
            jsast::index(jsast::id("$dv"), jsast::num(0))
        } else {
            ptr::slot(jsast::id("$dv"), jsast::num(0))
        }
    } else if v_desc.js.is_indirect {
        jsast::id("$dv")
    } else {
        ptr::slot(jsast::array(vec![jsast::id("$dv")]), jsast::num(0))
    };
    jsast::arrow(
        vec!["$dv".to_owned()],
        jsast::call(jsast::id(glue.as_str()), vec![arg]),
    )
}

fn emit_hybrid_btree_basic_op(
    cx: &LowerCx<'_>,
    op: MapOp,
    cfg: MapLowerConfig,
    kv: &BTreeMapKv<'_>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let v_zst = kv.v_desc.layout.is_zst();
    let cmp = bt_cmp_expr(kv.k_kind, cfg);
    match op {
        MapOp::New => Ok(vec![jsast::ret(emit_rt_call(
            helpers,
            ShimHelper::BtNew,
            vec![jsast::boolean(v_zst && !cfg.preserve_key)],
        ))]),
        MapOp::Len => {
            let (recv, _) = receiver_access(cx)?;
            Ok(vec![jsast::ret(jsast::member(recv, "size"))])
        }
        MapOp::IsEmpty => {
            let (recv, _) = receiver_access(cx)?;
            Ok(vec![jsast::ret(jsast::binary(
                BinOp::StrictEq,
                jsast::member(recv, "size"),
                jsast::num(0),
            ))])
        }
        MapOp::Clear | MapOp::Drop => {
            let glue = cx
                .element_glue
                .ok_or(SemanticDecline::ElementDropRequired)?;
            refs.insert(glue.clone());
            let (recv, _) = receiver_access(cx)?;
            let cb = bt_drop_cb(glue, kv.v_desc, cfg.preserve_key);
            Ok(vec![
                jsast::expr_stmt(emit_rt_call(
                    helpers,
                    ShimHelper::BtClear,
                    vec![recv, jsast::null(), cb],
                )),
                jsast::ret_void(),
            ])
        }
        MapOp::ContainsKey => {
            let (setup, key) = emit_key(&lookup_key_lowering(cx, kv.k_desc)?, helpers);
            let (recv, _) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::ret(emit_rt_call(
                helpers,
                ShimHelper::BtHas,
                vec![recv, key, cmp],
            )));
            Ok(stmts)
        }
        MapOp::Get | MapOp::GetMut => {
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::Ref {
                    pointee: kv.v_desc.id,
                    mutable: op == MapOp::GetMut,
                },
            )?;
            let (setup, key) = emit_key(&lookup_key_lowering(cx, kv.k_desc)?, helpers);
            let (recv, _) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::if_(
                jsast::unary(
                    jsast::UnOp::Not,
                    emit_rt_call(helpers, ShimHelper::BtFind, vec![recv, key, cmp]),
                ),
                vec![jsast::ret(none_expr(cx, none_idx)?)],
            ));
            let val_ref = bt_val_ref(
                bt_res(helpers, 0),
                bt_res(helpers, 1),
                kv.v_desc,
                cfg.preserve_key,
            );
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, val_ref)?));
            Ok(stmts)
        }
        MapOp::Insert => {
            let (none_idx, some_idx, some_field) =
                option_layout(cx, ExpectedOptionPayload::Value(kv.v_desc.id))?;
            let (setup, key) = emit_key(&owned_key_lowering(cx, kv.k_desc)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            let val_arg = if v_zst {
                jsast::num(0)
            } else {
                jsast::id("$native2")
            };
            let mut set_args = vec![map_expr, key, val_arg, cmp];
            if cfg.preserve_key {
                set_args.push(jsast::id("$native1"));
            }
            stmts.push(jsast::const_(
                "$nh",
                emit_rt_call(helpers, ShimHelper::BtSet, set_args),
            ));
            let old_val = if v_zst {
                jsast::undefined()
            } else {
                bt_res(helpers, 2)
            };
            stmts.push(jsast::ret(jsast::cond(
                jsast::id("$nh"),
                some_expr(cx, some_idx, some_field, old_val)?,
                none_expr(cx, none_idx)?,
            )));
            Ok(stmts)
        }
        MapOp::Remove => {
            let (none_idx, some_idx, some_field) =
                option_layout(cx, ExpectedOptionPayload::Value(kv.v_desc.id))?;
            let (setup, key) = emit_key(&lookup_key_lowering(cx, kv.k_desc)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::if_(
                jsast::unary(
                    jsast::UnOp::Not,
                    emit_rt_call(helpers, ShimHelper::BtDel, vec![map_expr, key, cmp]),
                ),
                vec![jsast::ret(none_expr(cx, none_idx)?)],
            ));
            let old_val = if v_zst {
                jsast::undefined()
            } else if cfg.preserve_key {
                jsast::index(bt_res(helpers, 2), jsast::num(0))
            } else {
                bt_res(helpers, 2)
            };
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, old_val)?));
            Ok(stmts)
        }
        _ => Err(SemanticDecline::WrongArgumentType(0)),
    }
}

fn emit_hybrid_btree_iter_op(
    cx: &LowerCx<'_>,
    op: StandardOperation,
    cfg: MapLowerConfig,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
    match op {
        StandardOperation::BTreeMapIter
        | StandardOperation::BTreeMapKeys
        | StandardOperation::BTreeMapValues
        | StandardOperation::BTreeMapIntoIter => {
            let (kv, _) = map_kv_allow_drop(cx)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            check_iter_struct_return(cx, kv.k_desc.id, kv.v_desc.id)?;
            let (recv, _) = receiver_access(cx)?;
            Ok(vec![jsast::ret(emit_rt_call(
                helpers,
                ShimHelper::BtIter,
                vec![recv],
            ))])
        }
        StandardOperation::BTreeMapIterNext
        | StandardOperation::BTreeMapIterNextBack
        | StandardOperation::BTreeMapKeysNext
        | StandardOperation::BTreeMapKeysNextBack
        | StandardOperation::BTreeMapValuesNext
        | StandardOperation::BTreeMapValuesNextBack
        | StandardOperation::BTreeMapIntoIterNext
        | StandardOperation::BTreeMapIntoIterNextBack => {
            let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::Mutable)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                expected_iter_item_payload(family, kv.k_desc.id, kv.v_desc.id),
            )?;
            let reverse = matches!(
                op,
                StandardOperation::BTreeMapIterNextBack
                    | StandardOperation::BTreeMapKeysNextBack
                    | StandardOperation::BTreeMapValuesNextBack
                    | StandardOperation::BTreeMapIntoIterNextBack
            );
            let step_helper = if reverse {
                ShimHelper::BtNextBack
            } else {
                ShimHelper::BtNext
            };
            let v_zst = kv.v_desc.layout.is_zst();
            let it = receiver();
            let (cur_n_prop, cur_i_prop, opp_n_prop, opp_i_prop) = if reverse {
                ("bn", "bi", "fn", "fi")
            } else {
                ("fn", "fi", "bn", "bi")
            };
            let cur_n = jsast::id("$cn");
            let cur_top = jsast::id("$ct");
            let cur_i = jsast::id("$ci");
            let opp_n = jsast::id("$on");
            let opp_top = jsast::id("$ot");
            let nn = jsast::id("$nn");
            let ni = jsast::id("$ni");
            let opp_node_diff = jsast::binary(
                BinOp::StrictNe,
                jsast::index(opp_n, opp_top.clone()),
                nn.clone(),
            );
            let within_leaf = if reverse {
                jsast::cond(
                    opp_node_diff,
                    jsast::binary(BinOp::Gt, ni.clone(), jsast::num(0)),
                    jsast::binary(
                        BinOp::Gt,
                        ni.clone(),
                        jsast::index(jsast::member(it.clone(), opp_i_prop), opp_top),
                    ),
                )
            } else {
                jsast::cond(
                    opp_node_diff,
                    jsast::binary(
                        BinOp::Lt,
                        jsast::binary(BinOp::Add, ni.clone(), jsast::num(1)),
                        jsast::member(jsast::member(nn.clone(), "k"), "length"),
                    ),
                    jsast::binary(
                        BinOp::Lt,
                        ni.clone(),
                        jsast::index(jsast::member(it.clone(), opp_i_prop), opp_top),
                    ),
                )
            };
            let fast_cond = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(nn.clone(), "c"),
                    jsast::null(),
                ),
                within_leaf,
            );
            let next_idx = if reverse {
                jsast::binary(BinOp::Sub, ni.clone(), jsast::num(1))
            } else {
                jsast::binary(BinOp::Add, ni.clone(), jsast::num(1))
            };
            let fast_body = vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::index(cur_i.clone(), cur_top.clone()),
                    next_idx,
                ),
                jsast::if_(
                    jsast::binary(BinOp::Gt, jsast::member(it.clone(), "rem"), jsast::num(0)),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Sub,
                        jsast::AssignTarget::member(it.clone(), "rem"),
                        jsast::num(1),
                    ))],
                ),
            ];
            let slow_body = vec![jsast::expr_stmt(emit_rt_call(
                helpers,
                step_helper,
                vec![it.clone()],
            ))];
            let mut stmts = vec![
                jsast::const_("$cn", jsast::member(it.clone(), cur_n_prop)),
                jsast::const_(
                    "$ct",
                    jsast::binary(
                        BinOp::Sub,
                        jsast::member(cur_n.clone(), "length"),
                        jsast::num(1),
                    ),
                ),
                jsast::if_(
                    jsast::binary(BinOp::Lt, cur_top.clone(), jsast::num(0)),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::const_("$nn", jsast::index(cur_n, cur_top.clone())),
                jsast::const_("$ci", jsast::member(it.clone(), cur_i_prop)),
                jsast::const_("$ni", jsast::index(cur_i, cur_top)),
                jsast::const_("$on", jsast::member(it, opp_n_prop)),
                jsast::const_(
                    "$ot",
                    jsast::binary(
                        BinOp::Sub,
                        jsast::member(jsast::id("$on"), "length"),
                        jsast::num(1),
                    ),
                ),
                jsast::if_else(fast_cond, fast_body, slow_body),
            ];
            let payload = match family {
                IterFamily::Iter => jsast::array(vec![
                    bt_key_ref(nn.clone(), ni.clone(), cfg.preserve_key),
                    bt_val_ref(nn, ni, kv.v_desc, cfg.preserve_key),
                ]),
                IterFamily::Keys => bt_key_ref(nn, ni, cfg.preserve_key),
                IterFamily::Values => bt_val_ref(nn, ni, kv.v_desc, cfg.preserve_key),
                IterFamily::IntoIter => {
                    let owned_k = if cfg.preserve_key {
                        jsast::index(
                            jsast::index(jsast::member(nn.clone(), "v"), ni.clone()),
                            jsast::num(1),
                        )
                    } else {
                        jsast::index(jsast::member(nn.clone(), "k"), ni.clone())
                    };
                    let owned_v = if v_zst {
                        jsast::undefined()
                    } else if cfg.preserve_key {
                        jsast::index(jsast::index(jsast::member(nn, "v"), ni), jsast::num(0))
                    } else {
                        jsast::index(jsast::member(nn, "v"), ni)
                    };
                    jsast::array(vec![owned_k, owned_v])
                }
            };
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            Ok(stmts)
        }
        StandardOperation::BTreeMapIterSizeHint
        | StandardOperation::BTreeMapKeysSizeHint
        | StandardOperation::BTreeMapValuesSizeHint
        | StandardOperation::BTreeMapIntoIterSizeHint => {
            let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::Shared)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            let (hi_ty, some_idx, some_field) = size_hint_layout(cx)?;
            let hi_some = some_expr_for(cx, hi_ty, some_idx, some_field, jsast::id("$nl"))?;
            Ok(vec![
                jsast::const_("$nl", jsast::member(receiver(), "rem")),
                jsast::ret(jsast::array(vec![jsast::id("$nl"), hi_some])),
            ])
        }
        StandardOperation::BTreeMapIterLen
        | StandardOperation::BTreeMapKeysLen
        | StandardOperation::BTreeMapValuesLen
        | StandardOperation::BTreeMapIntoIterLen => {
            let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::Shared)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            check_usize_return(cx)?;
            Ok(vec![jsast::ret(jsast::member(receiver(), "rem"))])
        }
        StandardOperation::BTreeMapIterClone
        | StandardOperation::BTreeMapKeysClone
        | StandardOperation::BTreeMapValuesClone => {
            let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::Shared)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            if cx.table.peeled(cx.sig.result) != kv.owner_desc.id {
                return Err(SemanticDecline::WrongReturnType);
            }
            Ok(vec![jsast::ret(emit_rt_call(
                helpers,
                ShimHelper::BtIterClone,
                vec![receiver()],
            ))])
        }
        StandardOperation::BTreeMapIterDefault
        | StandardOperation::BTreeMapKeysDefault
        | StandardOperation::BTreeMapValuesDefault
        | StandardOperation::BTreeMapIntoIterDefault => {
            let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::None)?;
            check_ordered_config(cx, kv.k_kind, family, cfg)?;
            Ok(vec![jsast::ret(emit_rt_call(
                helpers,
                ShimHelper::BtIterEmpty,
                vec![],
            ))])
        }
        StandardOperation::BTreeMapIntoIterDrop => {
            let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::MutableOrValue)?;
            check_ordered_config(cx, kv.k_kind, IterFamily::IntoIter, cfg)?;
            crate::lower::semantic_ops::legality_unit_return(cx)?;
            let glue = cx
                .element_glue
                .ok_or(SemanticDecline::ElementDropRequired)?;
            refs.insert(glue.clone());
            let cb = bt_drop_cb(glue, kv.v_desc, cfg.preserve_key);
            Ok(vec![
                jsast::expr_stmt(emit_rt_call(
                    helpers,
                    ShimHelper::BtIterDrop,
                    vec![receiver(), jsast::null(), cb],
                )),
                jsast::ret_void(),
            ])
        }
        _ => Err(SemanticDecline::UnsupportedOperation(op)),
    }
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
    let (kv, v_needs_drop) = map_kv_allow_drop(cx)?;
    if v_needs_drop {
        return emit_hybrid_btree_basic_op(cx, op, cfg, &kv, helpers, refs);
    }
    let (map_ty, _) = collection_ty_from_sig(cx, op)?;
    let validated = validate_collection_desc(cx, NativeCollectionKind::BTreeMap, map_ty)?;
    let default_proofs = super::MapProofs::default();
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
        proofs: &default_proofs,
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
    let (kv, _) = map_kv_allow_drop(cx)?;
    let unboxed_values = values.is_unboxed();
    if unboxed_values
        && (cfg.preserve_key
            || (!kv.v_desc.js.is_indirect
                && !value_is_provably_non_undefined(cx.table, kv.raw_v_ty, cx.str_repr)))
    {
        return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
    }
    let val_kind = classify_clone_val(
        cx,
        kv.raw_v_ty,
        kv.v_desc,
        cfg,
        &super::MapProofs::default(),
    )
    .ok_or(SemanticDecline::WrongArgumentType(0))?;
    let entry_clone = if cfg.preserve_key {
        let cloned_k = clone_native_str_expr(jsast::index(jsast::id("$nv"), jsast::num(1)));
        let cloned_v = match val_kind {
            CloneValKind::Zst => jsast::num(0),
            CloneValKind::DirectCopy => jsast::index(jsast::id("$nv"), jsast::num(0)),
            CloneValKind::NativeString => {
                clone_native_str_expr(jsast::index(jsast::id("$nv"), jsast::num(0)))
            }
            CloneValKind::Plan(_) => return Err(SemanticDecline::WrongArgumentType(0)),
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
            CloneValKind::Plan(_) => return Err(SemanticDecline::WrongArgumentType(0)),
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
    let (kv, _) = map_kv_allow_drop(cx)?;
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
    let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::Mutable)?;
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
    let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::Shared)?;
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
    let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::Shared)?;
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
    let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::Shared)?;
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
    let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::None)?;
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
    let (kv, _) = iter_kv_allow_drop(cx, IterReceiver::MutableOrValue)?;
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
            if map_kv_allow_drop(cx)?.1 {
                emit_hybrid_btree_iter_op(cx, op, cfg, helpers, refs)
            } else {
                emit_sorted_snapshot(cx, family, cfg, values)
            }
        }
        StandardOperation::BTreeMapIterNext
        | StandardOperation::BTreeMapKeysNext
        | StandardOperation::BTreeMapValuesNext
        | StandardOperation::BTreeMapIntoIterNext => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            if iter_kv_allow_drop(cx, IterReceiver::Mutable)?.1 {
                emit_hybrid_btree_iter_op(cx, op, cfg, helpers, refs)
            } else {
                emit_iter_step(cx, family, false, cfg, values)
            }
        }
        StandardOperation::BTreeMapIterNextBack
        | StandardOperation::BTreeMapKeysNextBack
        | StandardOperation::BTreeMapValuesNextBack
        | StandardOperation::BTreeMapIntoIterNextBack => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            if iter_kv_allow_drop(cx, IterReceiver::Mutable)?.1 {
                emit_hybrid_btree_iter_op(cx, op, cfg, helpers, refs)
            } else {
                emit_iter_step(cx, family, true, cfg, values)
            }
        }
        StandardOperation::BTreeMapIterSizeHint
        | StandardOperation::BTreeMapKeysSizeHint
        | StandardOperation::BTreeMapValuesSizeHint
        | StandardOperation::BTreeMapIntoIterSizeHint => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            if iter_kv_allow_drop(cx, IterReceiver::Shared)?.1 {
                emit_hybrid_btree_iter_op(cx, op, cfg, helpers, refs)
            } else {
                emit_iter_size_hint(cx, family, cfg)
            }
        }
        StandardOperation::BTreeMapIterLen
        | StandardOperation::BTreeMapKeysLen
        | StandardOperation::BTreeMapValuesLen
        | StandardOperation::BTreeMapIntoIterLen => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            if iter_kv_allow_drop(cx, IterReceiver::Shared)?.1 {
                emit_hybrid_btree_iter_op(cx, op, cfg, helpers, refs)
            } else {
                emit_iter_len(cx, family, cfg)
            }
        }
        StandardOperation::BTreeMapIterClone
        | StandardOperation::BTreeMapKeysClone
        | StandardOperation::BTreeMapValuesClone => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            if iter_kv_allow_drop(cx, IterReceiver::Shared)?.1 {
                emit_hybrid_btree_iter_op(cx, op, cfg, helpers, refs)
            } else {
                emit_iter_clone(cx, family, cfg)
            }
        }
        StandardOperation::BTreeMapIterDefault
        | StandardOperation::BTreeMapKeysDefault
        | StandardOperation::BTreeMapValuesDefault
        | StandardOperation::BTreeMapIntoIterDefault => {
            let family = iter_family_of(op).ok_or(SemanticDecline::UnsupportedOperation(op))?;
            if iter_kv_allow_drop(cx, IterReceiver::None)?.1 {
                emit_hybrid_btree_iter_op(cx, op, cfg, helpers, refs)
            } else {
                emit_iter_default(cx, family, cfg)
            }
        }
        StandardOperation::BTreeMapIntoIterDrop => {
            if iter_kv_allow_drop(cx, IterReceiver::MutableOrValue)?.1 {
                emit_hybrid_btree_iter_op(cx, op, cfg, helpers, refs)
            } else {
                emit_into_iter_drop(cx, cfg)
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::interns::Interns;
    use crate::jir::semantic::{AbiSignature, DefinitionId, Signature};
    use crate::jir::types::{
        EnumBoundaryKind, EnumMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts,
        JsShape, LayoutFacts, StructBoundaryKind, StructMeta, TypeDescriptor, VariantDescriptor,
        WireEnumRepr,
    };
    use mires_object::index_vec::IndexVec;
    use test_node::Node;

    const RUNTIME: &str = include_str!("../../../../../runtime/shim.js");

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let shape = match kind {
            TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
            _ => JsShape::Plain,
        };
        let mut js = JsFacts::plain(tid);
        js.is_indirect = is_indirect;
        js.needs_clone = is_indirect;
        js.shape = shape;
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js,
        }
    }

    #[test]
    fn hybrid_btree_iter_next_and_next_back_fast_leaf_run_execute_in_node() {
        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_iter = interns.intern_str("Iter");
        let s_drop_val = interns.intern_str("DropVal");

        let t_u32 = TypeId(1);
        let t_val = TypeId(2);
        let t_iter = TypeId(3);
        let t_mut_iter = TypeId(4);
        let t_ref_k = TypeId(5);
        let t_ref_v = TypeId(6);
        let t_pair = TypeId(7);
        let t_opt_pair = TypeId(8);

        interns.types.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        let mut val_desc = mk_desc(
            2,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_drop_val,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        );
        val_desc.layout.drop = mires_object::jir::types::DropKind::Own;
        interns.types.insert(val_desc);
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 30,
                },
                args: vec![t_u32, t_val],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_iter,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::None,
                        ..StructMeta::default()
                    },
                },
            },
            16,
            true,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Reference {
                mutable: true,
                pointee: t_iter,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Reference {
                mutable: false,
                pointee: t_u32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Reference {
                mutable: false,
                pointee: t_val,
            },
            4,
            false,
        ));
        interns
            .types
            .insert(mk_desc(7, TypeKind::Tuple(vec![t_ref_k, t_ref_v]), 8, true));
        let mut opt_desc = mk_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 80,
                },
                args: vec![t_pair],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_pair,
                                offset: 0,
                            }]),
                        },
                    ]),
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        structural_eq: false,
                    },
                },
            },
            8,
            true,
        );
        opt_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(opt_desc);

        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![t_mut_iter],
            result: t_opt_pair,
        };
        let cfg = MapLowerConfig {
            str_repr: crate::lower::StrWireRepr::Bytes,
            preserve_key: false,
        };

        let emit_fn = |op: StandardOperation, fn_name: &str| {
            let cx = LowerCx {
                table: &interns.types,
                interns: &interns,
                sig: &sig,
                semantic: BodySemantic::Standard(op),
                str_repr: crate::lower::StrWireRepr::Bytes,
                element_glue: None,
                native_string_enabled: false,
                native_vec_enabled: false,
                utf16_str_enabled: false,
            };
            let mut helpers = BTreeSet::new();
            let mut refs = BTreeSet::new();
            let stmts = emit_hybrid_btree_iter_op(&cx, op, cfg, &mut helpers, &mut refs)
                .expect("emit hybrid btree iter next");
            assert!(
                !helpers.contains(&ShimHelper::BtRes),
                "{fn_name} should read $nn/$ni directly without global _bt_r"
            );
            let decl = jsast::function(fn_name, vec!["$native0".to_owned()], stmts);
            jsast::stmt_to_string(&decl)
        };

        let next_js = emit_fn(StandardOperation::BTreeMapIterNext, "bt_it_next");
        let next_back_js = emit_fn(StandardOperation::BTreeMapIterNextBack, "bt_it_nb");
        assert!(next_js.contains("$nn.c === null") && next_js.contains("__rt.bt_next("));
        assert!(
            next_back_js.contains("$nn.c === null") && next_back_js.contains("__rt.bt_next_back(")
        );

        // Execute against real `runtime/shim.js` on empty, single-leaf, multi-level (120 keys),
        // double-ended interleaved iteration, `bt_range`, and polluted `Object.prototype`.
        let script = format!(
            "{RUNTIME}\n\
             const assert = require('node:assert/strict');\n\
             Object.prototype.c = 'POISON';\n\
             Object.prototype.rem = 999;\n\
             {next_js}\n\
             {next_back_js}\n\
             function drainFwd(it) {{\n\
               const out = [];\n\
               for (;;) {{\n\
                 const r = bt_it_next(it);\n\
                 if (r.TAG === 'None') break;\n\
                 out.push([r._0[0].$b[r._0[0].$o], r._0[1]._0]);\n\
               }}\n\
               return out;\n\
             }}\n\
             function drainBwd(it) {{\n\
               const out = [];\n\
               for (;;) {{\n\
                 const r = bt_it_nb(it);\n\
                 if (r.TAG === 'None') break;\n\
                 out.push([r._0[0].$b[r._0[0].$o], r._0[1]._0]);\n\
               }}\n\
               return out;\n\
             }}\n\
             // 1. Empty map\n\
             const m0 = __rt.bt_new(false);\n\
             assert.deepStrictEqual(drainFwd(__rt.bt_iter(m0)), []);\n\
             assert.deepStrictEqual(drainBwd(__rt.bt_iter(m0)), []);\n\
             // 2. Single-leaf (12 keys)\n\
             const m1 = __rt.bt_new(false);\n\
             for (let k = 0; k < 12; k++) __rt.bt_set(m1, k * 2, {{ _0: k * 10 }}, null);\n\
             assert.strictEqual(m1.r.c, null);\n\
             const exp1 = Array.from({{ length: 12 }}, (_, k) => [k * 2, k * 10]);\n\
             assert.deepStrictEqual(drainFwd(__rt.bt_iter(m1)), exp1);\n\
             assert.deepStrictEqual(drainBwd(__rt.bt_iter(m1)), exp1.slice().reverse());\n\
             // 3. Multi-level B-Tree (120 keys) crossing internal nodes and rightmost leaf\n\
             const m2 = __rt.bt_new(false);\n\
             for (let k = 0; k < 120; k++) __rt.bt_set(m2, k, {{ _0: k + 1000 }}, null);\n\
             assert.notStrictEqual(m2.r.c, null);\n\
             const exp2 = Array.from({{ length: 120 }}, (_, k) => [k, k + 1000]);\n\
             assert.deepStrictEqual(drainFwd(__rt.bt_iter(m2)), exp2);\n\
             assert.deepStrictEqual(drainBwd(__rt.bt_iter(m2)), exp2.slice().reverse());\n\
             // 4. Interleaved next() + next_back() across multi-level tree\n\
             const itMix = __rt.bt_iter(m2);\n\
             const front = [], back = [];\n\
             for (let step = 0; step < 120; step++) {{\n\
               const r = (step & 1) === 0 ? bt_it_next(itMix) : bt_it_nb(itMix);\n\
               assert.strictEqual(r.TAG, 'Some');\n\
               const pair = [r._0[0].$b[r._0[0].$o], r._0[1]._0];\n\
               if ((step & 1) === 0) front.push(pair); else back.push(pair);\n\
             }}\n\
             assert.strictEqual(bt_it_next(itMix).TAG, 'None');\n\
             assert.strictEqual(bt_it_nb(itMix).TAG, 'None');\n\
             assert.strictEqual(itMix.rem, 0);\n\
             assert.deepStrictEqual(front.concat(back.reverse()), exp2);\n\
             // 5. Range iterator (rem === -1 across leaves, mid-leaf bounds)\n\
             const itRng = __rt.bt_range(m2, 17, 1, 83, 2, null);\n\
             assert.strictEqual(itRng.rem, -1);\n\
             const gotRng = drainFwd(itRng);\n\
             assert.strictEqual(itRng.rem, -1);\n\
             assert.deepStrictEqual(gotRng, exp2.slice(17, 83));\n\
             delete Object.prototype.c;\n\
             delete Object.prototype.rem;\n"
        );
        let out = test_node::run(Node::Stdin(&script)).expect("node");
        assert!(
            out.status.success(),
            "hybrid btree fast leaf-run Node execution failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
