//! Native JS `Map`/`Set` method emitters (`new`, `get`, `insert`, `remove`, `clear`, `drop`, etc.).

use std::collections::BTreeSet;

use mires_runtime::rt_helper::ShimHelper;

use crate::item::JsName;
use crate::jir::semantic::BodySemantic;
use crate::jir::types::{TypeDescriptor, TypeId, TypeKind};
use crate::jsast::{self, BinOp, CompoundOp, Expr, Stmt};
use crate::lower::semantic_ops::{slot_type, type_get, LowerCx, SemanticDecline, SignatureSlot};
use crate::ptr;

use super::classify::{
    collection_ty_from_sig, validate_collection_desc_with_rcfree, value_is_provably_non_undefined,
    CloneValKind, KeyKind, ValidatedCollection,
};
use super::key_layout::{
    bind_receiver, check_usize_return, check_usize_ty, classify_clone_val, emit_decode_owned_key,
    emit_key, entry_enum_layout, lookup_key_lowering_for, none_expr, option_layout,
    owned_key_lowering_for, size_hint_layout, some_expr, some_expr_for, zst_ref_expr,
    ExpectedOptionPayload,
};
use super::tier1::{emit_tier1_aux_op, emit_tier1_op};
use super::{
    emit_rt_call, receiver, receiver_access, CollectionRewrite, HashAuxOp, HashIterFamily,
    MapLowerConfig, MapOp, MapRewriteOpts, NativeCollectionKind, HASH_MAX_ITEMS_32,
};

#[expect(
    clippy::too_many_arguments,
    reason = "drop loop emission needs receiver, value descriptor, storage options, drop glue, and output sets"
)]
pub(super) fn emit_drop_values_loop(
    recv: Expr,
    recv_is_ident: bool,
    v_desc: &TypeDescriptor,
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
    glue: &JsName,
    clear_map: bool,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Vec<Stmt> {
    refs.insert(glue.clone());
    let mut stmts = Vec::new();
    let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
    stmts.push(jsast::if_(
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(map_expr.clone(), "size"),
            jsast::num(0),
        ),
        vec![jsast::ret_void()],
    ));
    stmts.push(jsast::const_(
        "$nma",
        jsast::method_call(
            jsast::id("Array"),
            "from",
            vec![jsast::method_call(map_expr.clone(), "values", vec![])],
        ),
    ));
    if clear_map {
        stmts.push(jsast::expr_stmt(jsast::method_call(
            map_expr,
            "clear",
            vec![],
        )));
    }
    stmts.push(jsast::let_("$nmi", jsast::num(0)));
    let make_loop = || {
        let glue_arg = if v_desc.js.is_indirect {
            if cfg.preserve_key {
                jsast::index(jsast::id("$nmv"), jsast::num(0))
            } else {
                jsast::id("$nmv")
            }
        } else if opts.unboxed_values {
            ptr::slot(jsast::array(vec![jsast::id("$nmv")]), jsast::num(0))
        } else {
            ptr::slot(jsast::id("$nmv"), jsast::num(0))
        };
        jsast::while_(
            jsast::binary(
                BinOp::Lt,
                jsast::id("$nmi"),
                jsast::member(jsast::id("$nma"), "length"),
            ),
            vec![
                jsast::const_("$nmv", jsast::index(jsast::id("$nma"), jsast::id("$nmi"))),
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("$nmi"),
                    jsast::binary(BinOp::Add, jsast::id("$nmi"), jsast::num(1)),
                ),
                jsast::expr_stmt(jsast::call(jsast::id(glue.as_str()), vec![glue_arg])),
            ],
        )
    };
    stmts.push(Stmt::TryCatch {
        body: vec![make_loop()],
        binding: "$nme".to_owned(),
        handler: vec![
            Stmt::TryCatch {
                body: vec![make_loop()],
                binding: "$nme2".to_owned(),
                handler: vec![jsast::expr_stmt(emit_rt_call(
                    helpers,
                    ShimHelper::JsAbort,
                    vec![jsast::string("panic in a destructor during cleanup")],
                ))],
            },
            jsast::throw(jsast::id("$nme")),
        ],
    });
    stmts.push(jsast::ret_void());
    stmts
}

pub(super) fn expected_param_count(kind: NativeCollectionKind, op: MapOp) -> u16 {
    match op {
        MapOp::New => 0,
        MapOp::WithCapacity
        | MapOp::WithHasher
        | MapOp::Clone
        | MapOp::Len
        | MapOp::IsEmpty
        | MapOp::Clear
        | MapOp::Iter
        | MapOp::IterMut
        | MapOp::Keys
        | MapOp::Values
        | MapOp::ValuesMut
        | MapOp::IntoIter
        | MapOp::IntoKeys
        | MapOp::IntoValues
        | MapOp::ShrinkToFit
        | MapOp::Drop => 1,
        MapOp::WithCapacityAndHasher
        | MapOp::ContainsKey
        | MapOp::Get
        | MapOp::GetKeyValue
        | MapOp::GetMut
        | MapOp::Remove
        | MapOp::RemoveEntry
        | MapOp::Entry
        | MapOp::Reserve
        | MapOp::ShrinkTo => 2,
        MapOp::Insert => match kind {
            NativeCollectionKind::StdHashSet => 2,
            NativeCollectionKind::BTreeMap
            | NativeCollectionKind::StdHashMap
            | NativeCollectionKind::HostHashMap => 3,
        },
    }
}

/// Validates and lowers any supported `BTreeMap`, `StdHashMap`, `StdHashSet`, or `HostHashMap`
/// operation into a native JS `Map` / `Set` or Tier-1 flat TypedArray body.
#[cfg(test)]
pub(crate) fn rewrite_collection(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    opts: MapRewriteOpts,
) -> Result<CollectionRewrite, SemanticDecline> {
    rewrite_collection_with_config(cx, kind, op, opts, MapLowerConfig::default())
}

/// Validates and lowers any supported collection operation using both `MapRewriteOpts` and
/// `MapLowerConfig`.
pub(crate) fn rewrite_collection_with_config(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
) -> Result<CollectionRewrite, SemanticDecline> {
    rewrite_collection_with_config_and_rcfree(cx, kind, op, opts, cfg, &BTreeSet::new())
}

pub(crate) fn rewrite_collection_with_config_and_rcfree(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
    committed_rcfree: &BTreeSet<TypeId>,
) -> Result<CollectionRewrite, SemanticDecline> {
    if cx.sig.abi.spread.is_some() {
        return Err(SemanticDecline::SpreadAbi);
    }
    if cx.sig.abi.caller_location {
        return Err(SemanticDecline::CallerLocationAbi);
    }
    let expected_params = expected_param_count(kind, op);
    let actual_params = cx.sig.abi.parameters;
    if actual_params != expected_params {
        return Err(SemanticDecline::ParameterCount {
            expected: expected_params,
            actual: actual_params,
        });
    }
    if cx.sig.arguments.len() != expected_params as usize {
        return Err(SemanticDecline::SignatureArgumentCount {
            expected: expected_params,
            actual: cx.sig.arguments.len() as u16,
        });
    }

    let (map_ty, recv_mut) = collection_ty_from_sig(cx, op)?;
    if let BodySemantic::DropGlue { ty: dropped, .. } = cx.semantic {
        let arg0 = slot_type(cx.sig, SignatureSlot::Argument(0))?;
        let arg0_target = match type_get(cx.table, arg0)?.kind {
            TypeKind::Reference { pointee, mutable } => {
                if !mutable {
                    return Err(SemanticDecline::WrongReferenceKind(
                        SignatureSlot::Argument(0),
                    ));
                }
                pointee
            }
            _ => arg0,
        };
        if arg0_target != dropped {
            return Err(SemanticDecline::WrongArgumentType(0));
        }
    }
    // Verify receiver reference mutability matches the operation contract.
    match op {
        MapOp::New | MapOp::WithCapacity | MapOp::WithHasher | MapOp::WithCapacityAndHasher => {
            if recv_mut.is_some() {
                return Err(SemanticDecline::WrongReferenceKind(SignatureSlot::Result));
            }
        }
        MapOp::Clone
        | MapOp::Len
        | MapOp::IsEmpty
        | MapOp::ContainsKey
        | MapOp::Get
        | MapOp::GetKeyValue
        | MapOp::Iter
        | MapOp::Keys
        | MapOp::Values => {
            if recv_mut != Some(false) {
                return Err(SemanticDecline::WrongReferenceKind(
                    SignatureSlot::Argument(0),
                ));
            }
        }
        MapOp::Clear
        | MapOp::GetMut
        | MapOp::Insert
        | MapOp::Remove
        | MapOp::RemoveEntry
        | MapOp::Entry
        | MapOp::IterMut
        | MapOp::ValuesMut
        | MapOp::Reserve
        | MapOp::ShrinkToFit
        | MapOp::ShrinkTo => {
            if recv_mut != Some(true) {
                return Err(SemanticDecline::WrongReferenceKind(
                    SignatureSlot::Argument(0),
                ));
            }
        }
        MapOp::IntoIter | MapOp::IntoKeys | MapOp::IntoValues => {
            if recv_mut.is_some() {
                return Err(SemanticDecline::WrongReferenceKind(
                    SignatureSlot::Argument(0),
                ));
            }
        }
        MapOp::Drop => {
            // `Drop::drop` takes `&mut self`; `DropGlue` may pass value or `&mut` depending on carrier.
            if recv_mut == Some(false) {
                return Err(SemanticDecline::WrongReferenceKind(
                    SignatureSlot::Argument(0),
                ));
            }
        }
    }

    let validated = validate_collection_desc_with_rcfree(cx, kind, map_ty, committed_rcfree)?;
    let mut helpers = BTreeSet::new();
    let mut refs = BTreeSet::new();
    let statements =
        emit_collection_op(cx, kind, op, opts, cfg, &validated, &mut helpers, &mut refs)?;
    let parameters = (0..expected_params)
        .map(|i| format!("$native{i}"))
        .collect();
    Ok(CollectionRewrite {
        parameters,
        statements,
        runtime_helpers: helpers,
        item_references: refs,
    })
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single dispatch table covering all 14 native Map/Set operations in one place"
)]
pub(super) fn emit_collection_op(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
    validated: &ValidatedCollection<'_>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let is_set = kind == NativeCollectionKind::StdHashSet;
    let ctor_name = if is_set { "Set" } else { "Map" };

    if let Some(layout) = opts.tier1 {
        if cfg.preserve_key {
            return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
        }
        return emit_tier1_op(cx, kind, op, layout, validated, helpers, refs);
    }

    if cfg.preserve_key {
        if !matches!(
            kind,
            NativeCollectionKind::BTreeMap | NativeCollectionKind::StdHashMap
        ) || !matches!(
            validated.k_kind,
            KeyKind::OwnedString | KeyKind::OwnedU16Vec | KeyKind::OwnedU8Vec
        ) {
            return Err(SemanticDecline::WrongArgumentType(0));
        }
        if opts.unboxed_values {
            return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
        }
    }

    let val_is_zst = validated.val.is_some_and(|(_, d)| d.layout.is_zst());

    // Defense-in-depth check on `opts.unboxed_values` for direct values.
    if let Some((raw_v_ty, v_desc)) = validated.val {
        if !val_is_zst {
            if opts.unboxed_values
                && !v_desc.js.is_indirect
                && !value_is_provably_non_undefined(cx.table, raw_v_ty, cx.fat_str)
            {
                return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
            }
            if matches!(op, MapOp::Entry | MapOp::IterMut | MapOp::ValuesMut)
                && opts.unboxed_values
                && !v_desc.js.is_indirect
            {
                return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
            }
        }
    }

    match op {
        MapOp::New | MapOp::WithHasher => {
            Ok(vec![jsast::ret(jsast::new(jsast::id(ctor_name), vec![]))])
        }
        MapOp::WithCapacity | MapOp::WithCapacityAndHasher => {
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(0))?)?;
            Ok(vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::id("$native0"),
                        jsast::num(HASH_MAX_ITEMS_32),
                    ),
                    vec![jsast::expr_stmt(emit_rt_call(
                        helpers,
                        ShimHelper::JsAbort,
                        vec![jsast::string("capacity overflow")],
                    ))],
                ),
                jsast::ret(jsast::new(jsast::id(ctor_name), vec![])),
            ])
        }
        MapOp::Clone => {
            let (recv, _) = receiver_access(cx)?;
            let (map_ty, _) = collection_ty_from_sig(cx, op)?;
            if cx.table.peeled(cx.sig.result) != cx.table.peeled(map_ty) {
                return Err(SemanticDecline::WrongReturnType);
            }
            if is_set {
                return Ok(vec![jsast::ret(jsast::new(jsast::id("Set"), vec![recv]))]);
            }
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let clone_cfg = MapLowerConfig {
                bstr: cfg.bstr || cx.native_string_enabled,
                preserve_key: false,
            };
            let val_kind = classify_clone_val(cx, v_desc, clone_cfg)
                .ok_or(SemanticDecline::WrongArgumentType(0))?;
            let entry_clone = if cfg.preserve_key {
                if validated.k_kind != KeyKind::OwnedString || !cx.native_string_enabled {
                    return Err(SemanticDecline::WrongArgumentType(0));
                }
                let ok_s = jsast::member(jsast::index(jsast::id("$nv"), jsast::num(1)), "s");
                let cloned_k = jsast::object_of(vec![
                    ("s", ok_s.clone()),
                    ("cap", jsast::member(ok_s, "length")),
                ]);
                let cloned_v = match val_kind {
                    CloneValKind::Zst => jsast::num(0),
                    CloneValKind::DirectCopy => jsast::index(jsast::id("$nv"), jsast::num(0)),
                    CloneValKind::NativeString => {
                        let vs = jsast::member(jsast::index(jsast::id("$nv"), jsast::num(0)), "s");
                        jsast::object_of(vec![
                            ("s", vs.clone()),
                            ("cap", jsast::member(vs, "length")),
                        ])
                    }
                };
                jsast::array(vec![cloned_v, cloned_k])
            } else {
                match val_kind {
                    CloneValKind::Zst => jsast::num(0),
                    CloneValKind::DirectCopy if opts.unboxed_values => jsast::id("$nv"),
                    CloneValKind::DirectCopy => {
                        jsast::array(vec![jsast::index(jsast::id("$nv"), jsast::num(0))])
                    }
                    CloneValKind::NativeString => jsast::object_of(vec![
                        ("s", jsast::member(jsast::id("$nv"), "s")),
                        (
                            "cap",
                            jsast::member(jsast::member(jsast::id("$nv"), "s"), "length"),
                        ),
                    ]),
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
                jsast::expr_stmt(jsast::method_call(recv, "forEach", vec![copy_fn])),
                jsast::ret(jsast::id("$nm")),
            ])
        }
        MapOp::Len => {
            check_usize_ty(cx.table, cx.sig.result)?;
            let (recv, _) = receiver_access(cx)?;
            Ok(vec![jsast::ret(jsast::member(recv, "size"))])
        }
        MapOp::IsEmpty => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let (recv, _) = receiver_access(cx)?;
            Ok(vec![jsast::ret(jsast::binary(
                BinOp::StrictEq,
                jsast::member(recv, "size"),
                jsast::num(0),
            ))])
        }
        MapOp::ShrinkToFit => {
            crate::lower::semantic_ops::legality_unit_return(cx)?;
            Ok(vec![jsast::ret_void()])
        }
        MapOp::ShrinkTo => {
            crate::lower::semantic_ops::legality_unit_return(cx)?;
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
            Ok(vec![jsast::ret_void()])
        }
        MapOp::Reserve => {
            crate::lower::semantic_ops::legality_unit_return(cx)?;
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
            let (recv, _) = receiver_access(cx)?;
            Ok(vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(recv, "size"),
                            jsast::id("$native1"),
                        ),
                        jsast::num(HASH_MAX_ITEMS_32),
                    ),
                    vec![jsast::expr_stmt(emit_rt_call(
                        helpers,
                        ShimHelper::JsAbort,
                        vec![jsast::string("capacity overflow")],
                    ))],
                ),
                jsast::ret_void(),
            ])
        }
        MapOp::Clear => {
            crate::lower::semantic_ops::legality_unit_return(cx)?;
            let (recv, recv_is_ident) = receiver_access(cx)?;
            if validated.trivially_nonthrowing_drop {
                Ok(vec![
                    jsast::expr_stmt(jsast::method_call(recv, "clear", vec![])),
                    jsast::ret_void(),
                ])
            } else {
                let Some((_, v_desc)) = validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                let glue = cx
                    .element_glue
                    .ok_or(SemanticDecline::ElementDropRequired)?;
                Ok(emit_drop_values_loop(
                    recv,
                    recv_is_ident,
                    v_desc,
                    opts,
                    cfg,
                    glue,
                    true,
                    helpers,
                    refs,
                ))
            }
        }
        MapOp::Drop => {
            crate::lower::semantic_ops::legality_unit_return(cx)?;
            if validated.trivially_nonthrowing_drop {
                return Ok(vec![jsast::ret_void()]);
            }
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let glue = cx
                .element_glue
                .ok_or(SemanticDecline::ElementDropRequired)?;
            let (recv, recv_is_ident) = receiver_access(cx)?;
            Ok(emit_drop_values_loop(
                recv,
                recv_is_ident,
                v_desc,
                opts,
                cfg,
                glue,
                false,
                helpers,
                refs,
            ))
        }
        MapOp::ContainsKey => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let (setup, key) = emit_key(
                &lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let (recv, _) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::ret(jsast::method_call(recv, "has", vec![key])));
            Ok(stmts)
        }
        MapOp::Get | MapOp::GetMut => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            };
            let mutable = op == MapOp::GetMut;
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::Ref {
                    pointee: v_desc.id,
                    mutable,
                },
            )?;
            let (setup, key) = emit_key(
                &lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let (recv, recv_is_ident) = receiver_access(cx)?;
            if mutable && opts.unboxed_values && !val_is_zst && !v_desc.js.is_indirect {
                let mut stmts = Vec::new();
                let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
                if let Some(s) = setup {
                    stmts.push(s);
                }
                stmts.push(jsast::const_("$nmk", key));
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")]),
                        jsast::undefined(),
                    ),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ));
                let null_proto =
                    || jsast::method_call(jsast::id("Object"), "create", vec![jsast::null()]);
                stmts.push(jsast::const_("$nmd", null_proto()));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(jsast::id("$nmd"), "get"),
                    jsast::arrow(
                        vec![],
                        jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")]),
                    ),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(jsast::id("$nmd"), "set"),
                    jsast::arrow(
                        vec!["$v".to_owned()],
                        jsast::method_call(
                            map_expr,
                            "set",
                            vec![jsast::id("$nmk"), jsast::id("$v")],
                        ),
                    ),
                ));
                let slot_obj = jsast::method_call(
                    jsast::id("Object"),
                    "defineProperty",
                    vec![null_proto(), jsast::string("_"), jsast::id("$nmd")],
                );
                let payload = ptr::slot(slot_obj, jsast::string("_"));
                stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
                return Ok(stmts);
            }
            let payload = if val_is_zst {
                zst_ref_expr(v_desc)
            } else if v_desc.js.is_indirect {
                if cfg.preserve_key {
                    jsast::index(jsast::id("$nmv"), jsast::num(0))
                } else {
                    jsast::id("$nmv")
                }
            } else if opts.unboxed_values {
                ptr::slot(jsast::array(vec![jsast::id("$nmv")]), jsast::num(0))
            } else {
                ptr::slot(jsast::id("$nmv"), jsast::num(0))
            };
            let mut stmts = Vec::new();
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_(
                "$nmv",
                jsast::method_call(recv, "get", vec![key]),
            ));
            stmts.push(jsast::ret(jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("$nmv"), jsast::undefined()),
                none_expr(cx, none_idx)?,
                some_expr(cx, some_idx, some_field, payload)?,
            )));
            Ok(stmts)
        }
        MapOp::Insert if is_set => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let (setup, key) = emit_key(
                &owned_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let set_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_(
                "$nms",
                jsast::member(set_expr.clone(), "size"),
            ));
            stmts.push(jsast::expr_stmt(jsast::method_call(
                set_expr.clone(),
                "add",
                vec![key],
            )));
            stmts.push(jsast::ret(jsast::binary(
                BinOp::StrictNe,
                jsast::member(set_expr, "size"),
                jsast::id("$nms"),
            )));
            Ok(stmts)
        }
        MapOp::Insert => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let val_ty = cx
                .table
                .peeled(slot_type(cx.sig, SignatureSlot::Argument(2))?);
            if val_ty != v_desc.id {
                return Err(SemanticDecline::WrongArgumentType(2));
            }
            let (none_idx, some_idx, some_field) =
                option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
            let (setup, key) = emit_key(
                &owned_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_("$nmk", key));
            if cfg.preserve_key {
                // Store `[value, original_key]`. On overwrite, update only slot 0 so Rust's
                // `BTreeMap::insert` / `HashMap::insert` semantics (original stored key is NOT
                // replaced) hold exactly.
                let insert_val = if val_is_zst {
                    jsast::num(0)
                } else {
                    jsast::id("$native2")
                };
                let unused_result_cond = || {
                    jsast::binary(
                        BinOp::Gt,
                        jsast::member(jsast::id("arguments"), "length"),
                        jsast::num(3),
                    )
                };
                stmts.push(jsast::const_(
                    "$nmp",
                    jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")]),
                ));
                let mut miss_stmts = vec![jsast::expr_stmt(jsast::method_call(
                    map_expr,
                    "set",
                    vec![
                        jsast::id("$nmk"),
                        jsast::array(vec![insert_val.clone(), jsast::id("$native1")]),
                    ],
                ))];
                if validated.trivially_nonthrowing_drop {
                    miss_stmts.push(jsast::if_(unused_result_cond(), vec![jsast::ret_void()]));
                }
                miss_stmts.push(jsast::ret(none_expr(cx, none_idx)?));
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                    miss_stmts,
                ));
                if validated.trivially_nonthrowing_drop {
                    stmts.push(jsast::if_(
                        unused_result_cond(),
                        vec![
                            jsast::assign_stmt(
                                jsast::AssignTarget::index(jsast::id("$nmp"), jsast::num(0)),
                                insert_val.clone(),
                            ),
                            jsast::ret_void(),
                        ],
                    ));
                }
                let old_payload = if val_is_zst {
                    jsast::undefined()
                } else {
                    stmts.push(jsast::const_(
                        "$nmo",
                        jsast::index(jsast::id("$nmp"), jsast::num(0)),
                    ));
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(jsast::id("$nmp"), jsast::num(0)),
                        insert_val,
                    ));
                    jsast::id("$nmo")
                };
                stmts.push(jsast::ret(some_expr(
                    cx,
                    some_idx,
                    some_field,
                    old_payload,
                )?));
                return Ok(stmts);
            }
            let store_direct = val_is_zst || v_desc.js.is_indirect || opts.unboxed_values;
            let insert_val_expr = if val_is_zst {
                jsast::num(0)
            } else {
                jsast::id("$native2")
            };
            if validated.trivially_nonthrowing_drop {
                let unused_result_cond = jsast::binary(
                    BinOp::Gt,
                    jsast::member(jsast::id("arguments"), "length"),
                    jsast::num(3),
                );
                let stored = if store_direct {
                    insert_val_expr.clone()
                } else {
                    jsast::array(vec![jsast::id("$native2")])
                };
                stmts.push(jsast::if_(
                    unused_result_cond,
                    vec![
                        jsast::expr_stmt(jsast::method_call(
                            map_expr.clone(),
                            "set",
                            vec![jsast::id("$nmk"), stored],
                        )),
                        jsast::ret_void(),
                    ],
                ));
            }
            stmts.push(jsast::const_(
                "$nmp",
                jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")]),
            ));
            if store_direct {
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    map_expr,
                    "set",
                    vec![jsast::id("$nmk"), insert_val_expr],
                )));
                let old_payload = if val_is_zst {
                    jsast::undefined()
                } else {
                    jsast::id("$nmp")
                };
                stmts.push(jsast::ret(jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                    none_expr(cx, none_idx)?,
                    some_expr(cx, some_idx, some_field, old_payload)?,
                )));
            } else {
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                    vec![
                        jsast::expr_stmt(jsast::method_call(
                            map_expr,
                            "set",
                            vec![jsast::id("$nmk"), jsast::array(vec![jsast::id("$native2")])],
                        )),
                        jsast::ret(none_expr(cx, none_idx)?),
                    ],
                ));
                stmts.push(jsast::const_(
                    "$nmo",
                    jsast::index(jsast::id("$nmp"), jsast::num(0)),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(jsast::id("$nmp"), jsast::num(0)),
                    jsast::id("$native2"),
                ));
                stmts.push(jsast::ret(some_expr(
                    cx,
                    some_idx,
                    some_field,
                    jsast::id("$nmo"),
                )?));
            }
            Ok(stmts)
        }
        MapOp::Remove if is_set => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let (setup, key) = emit_key(
                &lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let (recv, _) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::ret(jsast::method_call(recv, "delete", vec![key])));
            Ok(stmts)
        }
        MapOp::Remove => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let (none_idx, some_idx, some_field) =
                option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
            let (setup, key) = emit_key(
                &lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let store_direct = !cfg.preserve_key && (v_desc.js.is_indirect || opts.unboxed_values);
            let payload = if val_is_zst {
                jsast::undefined()
            } else if store_direct {
                jsast::id("$nmp")
            } else {
                jsast::index(jsast::id("$nmp"), jsast::num(0))
            };
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_("$nmk", key));
            if validated.trivially_nonthrowing_drop {
                let unused_result_cond = jsast::binary(
                    BinOp::Gt,
                    jsast::member(jsast::id("arguments"), "length"),
                    jsast::num(2),
                );
                stmts.push(jsast::if_(
                    unused_result_cond,
                    vec![
                        jsast::expr_stmt(jsast::method_call(
                            map_expr.clone(),
                            "delete",
                            vec![jsast::id("$nmk")],
                        )),
                        jsast::ret_void(),
                    ],
                ));
            }
            stmts.push(jsast::const_(
                "$nmp",
                jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                vec![jsast::ret(none_expr(cx, none_idx)?)],
            ));
            stmts.push(jsast::expr_stmt(jsast::method_call(
                map_expr,
                "delete",
                vec![jsast::id("$nmk")],
            )));
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            Ok(stmts)
        }
        MapOp::GetKeyValue => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            };
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::RefPair {
                    first: validated.k_desc.id,
                    second: v_desc.id,
                },
            )?;
            let (setup, key) = emit_key(
                &lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let (recv, _) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_("$nmk", key));
            stmts.push(jsast::const_(
                "$nmv",
                jsast::method_call(recv, "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$nmv"), jsast::undefined()),
                vec![jsast::ret(none_expr(cx, none_idx)?)],
            ));
            let k_ref = tier2_key_ref(
                cx,
                jsast::id("$nmk"),
                jsast::id("$nmv"),
                validated.k_desc,
                validated.k_kind,
                cfg,
            )?;
            let v_ref = tier2_val_ref(jsast::id("$nmv"), v_desc, opts, cfg);
            stmts.push(jsast::ret(some_expr(
                cx,
                some_idx,
                some_field,
                jsast::array(vec![k_ref, v_ref]),
            )?));
            Ok(stmts)
        }
        MapOp::RemoveEntry => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            };
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::ValuePair {
                    first: validated.k_desc.id,
                    second: v_desc.id,
                },
            )?;
            let (setup, key) = emit_key(
                &lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_("$nmk", key));
            stmts.push(jsast::const_(
                "$nmp",
                jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                vec![jsast::ret(none_expr(cx, none_idx)?)],
            ));
            stmts.push(jsast::expr_stmt(jsast::method_call(
                map_expr,
                "delete",
                vec![jsast::id("$nmk")],
            )));
            let owned_k = tier2_key_owned(
                cx,
                jsast::id("$nmk"),
                jsast::id("$nmp"),
                validated.k_kind,
                cfg,
            )?;
            let owned_v = tier2_val_owned(jsast::id("$nmp"), v_desc, opts, cfg);
            stmts.push(jsast::ret(some_expr(
                cx,
                some_idx,
                some_field,
                jsast::array(vec![owned_k, owned_v]),
            )?));
            Ok(stmts)
        }
        MapOp::Entry => {
            if is_set {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
            let (occ_idx, occ_field, _occ_ty, vac_idx, vac_field, _vac_ty) =
                entry_enum_layout(cx, cx.sig.result)?;
            let (setup, key) = emit_key(
                &owned_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_("$nmk", key));
            stmts.push(jsast::const_(
                "$nmv",
                jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")]),
            ));
            let mut vac_fields = vec![("m", map_expr.clone()), ("k", jsast::id("$nmk"))];
            if cfg.preserve_key {
                vac_fields.push(("rk", jsast::id("$native1")));
            }
            let vac_obj = jsast::object_of(vac_fields);
            let occ_obj = jsast::object_of(vec![
                ("m", map_expr),
                ("k", jsast::id("$nmk")),
                ("v", jsast::id("$nmv")),
            ]);
            let vac_enum = crate::lower::js::value::enum_value(
                cx.table,
                cx.interns,
                cx.sig.result,
                vac_idx,
                vec![(vac_field, vac_obj)],
            )
            .ok_or(SemanticDecline::WrongReturnType)?;
            let occ_enum = crate::lower::js::value::enum_value(
                cx.table,
                cx.interns,
                cx.sig.result,
                occ_idx,
                vec![(occ_field, occ_obj)],
            )
            .ok_or(SemanticDecline::WrongReturnType)?;
            stmts.push(jsast::ret(jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("$nmv"), jsast::undefined()),
                vac_enum,
                occ_enum,
            )));
            Ok(stmts)
        }
        MapOp::Iter
        | MapOp::IterMut
        | MapOp::Keys
        | MapOp::Values
        | MapOp::ValuesMut
        | MapOp::IntoIter
        | MapOp::IntoKeys
        | MapOp::IntoValues => {
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            let method = if is_set {
                "values"
            } else {
                match op {
                    MapOp::Keys | MapOp::IntoKeys if !cfg.preserve_key => "keys",
                    MapOp::Values | MapOp::ValuesMut | MapOp::IntoValues => "values",
                    _ if cfg.preserve_key => "values",
                    _ => "entries",
                }
            };
            if opts.iter_snapshot {
                let arr = jsast::method_call(
                    jsast::id("Array"),
                    "from",
                    vec![jsast::method_call(map_expr, method, vec![])],
                );
                stmts.push(jsast::ret(jsast::object_of(vec![
                    ("a", arr),
                    ("i", jsast::num(0)),
                ])));
            } else {
                stmts.push(jsast::ret(jsast::object_of(vec![
                    ("it", jsast::method_call(map_expr.clone(), method, vec![])),
                    ("n", jsast::member(map_expr, "size")),
                ])));
            }
            Ok(stmts)
        }
    }
}

fn tier2_val_ref(
    entry_expr: Expr,
    v_desc: &TypeDescriptor,
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
) -> Expr {
    if v_desc.layout.is_zst() {
        zst_ref_expr(v_desc)
    } else if v_desc.js.is_indirect {
        if cfg.preserve_key {
            jsast::index(entry_expr, jsast::num(0))
        } else {
            entry_expr
        }
    } else if opts.unboxed_values {
        ptr::slot(jsast::array(vec![entry_expr]), jsast::num(0))
    } else {
        ptr::slot(entry_expr, jsast::num(0))
    }
}

fn tier2_val_owned(
    entry_expr: Expr,
    v_desc: &TypeDescriptor,
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
) -> Expr {
    if v_desc.layout.is_zst() {
        jsast::undefined()
    } else if cfg.preserve_key {
        jsast::index(entry_expr, jsast::num(0))
    } else if v_desc.js.is_indirect || opts.unboxed_values {
        entry_expr
    } else {
        jsast::index(entry_expr, jsast::num(0))
    }
}

fn tier2_key_owned(
    cx: &LowerCx<'_>,
    js_key: Expr,
    entry_expr: Expr,
    k_kind: KeyKind,
    cfg: MapLowerConfig,
) -> Result<Expr, SemanticDecline> {
    if cfg.preserve_key {
        Ok(jsast::index(entry_expr, jsast::num(1)))
    } else {
        emit_decode_owned_key(cx, js_key, k_kind, false).ok_or(SemanticDecline::WrongReturnType)
    }
}

fn tier2_key_ref(
    cx: &LowerCx<'_>,
    js_key: Expr,
    entry_expr: Expr,
    k_desc: &TypeDescriptor,
    k_kind: KeyKind,
    cfg: MapLowerConfig,
) -> Result<Expr, SemanticDecline> {
    let owned = tier2_key_owned(cx, js_key, entry_expr, k_kind, cfg)?;
    if k_desc.js.is_indirect {
        Ok(owned)
    } else {
        Ok(ptr::slot(jsast::array(vec![owned]), jsast::num(0)))
    }
}

/// Validates and lowers auxiliary `HashMap` / `HashSet` / `HostHashMap` `Entry` and iterator
/// operations (`OccupiedEntry::*`, `VacantEntry::*`, `Iter::next`, `size_hint`, `len`, `clone`,
/// `default`, `DropGlue`).
pub(crate) fn rewrite_hash_aux(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    aux_op: HashAuxOp,
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
) -> Result<CollectionRewrite, SemanticDecline> {
    rewrite_hash_aux_with_rcfree(cx, kind, map_ty, aux_op, opts, cfg, &BTreeSet::new())
}

pub(crate) fn rewrite_hash_aux_with_rcfree(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    aux_op: HashAuxOp,
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
    committed_rcfree: &BTreeSet<TypeId>,
) -> Result<CollectionRewrite, SemanticDecline> {
    if cx.sig.abi.spread.is_some() {
        return Err(SemanticDecline::SpreadAbi);
    }
    if cx.sig.abi.caller_location {
        return Err(SemanticDecline::CallerLocationAbi);
    }
    let expected_params: u16 = match aux_op {
        HashAuxOp::IterDefault(_) => 0,
        HashAuxOp::OccupiedInsert | HashAuxOp::VacantInsert | HashAuxOp::VacantInsertEntry => 2,
        _ => 1,
    };
    if cx.sig.abi.parameters != expected_params {
        return Err(SemanticDecline::ParameterCount {
            expected: expected_params,
            actual: cx.sig.abi.parameters,
        });
    }
    let mut helpers = BTreeSet::new();
    let mut refs = BTreeSet::new();
    let statements = if let Some(layout) = opts.tier1 {
        emit_tier1_aux_op(cx, kind, map_ty, aux_op, layout, &mut helpers, &mut refs)?
    } else {
        emit_tier2_aux_op(
            cx,
            kind,
            map_ty,
            aux_op,
            opts,
            cfg,
            committed_rcfree,
            &mut helpers,
            &mut refs,
        )?
    };
    let parameters = (0..expected_params)
        .map(|i| format!("$native{i}"))
        .collect();
    Ok(CollectionRewrite {
        parameters,
        statements,
        runtime_helpers: helpers,
        item_references: refs,
    })
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single dispatch for Tier-2 JS Map/Set Entry and Iterator methods"
)]
fn emit_tier2_aux_op(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    aux_op: HashAuxOp,
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
    committed_rcfree: &BTreeSet<TypeId>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let validated = validate_collection_desc_with_rcfree(cx, kind, map_ty, committed_rcfree)?;
    let is_set = kind == NativeCollectionKind::StdHashSet;
    let e = receiver();

    match aux_op {
        HashAuxOp::OccupiedKey => {
            let k_ref = tier2_key_ref(
                cx,
                jsast::member(e.clone(), "k"),
                jsast::member(e, "v"),
                validated.k_desc,
                validated.k_kind,
                cfg,
            )?;
            Ok(vec![jsast::ret(k_ref)])
        }
        HashAuxOp::OccupiedGet | HashAuxOp::OccupiedGetMut | HashAuxOp::OccupiedIntoMut => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            Ok(vec![jsast::ret(tier2_val_ref(
                jsast::member(e, "v"),
                v_desc,
                opts,
                cfg,
            ))])
        }
        HashAuxOp::OccupiedInsert => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            if v_desc.layout.is_zst() {
                return Ok(vec![jsast::ret(jsast::undefined())]);
            }
            if cfg.preserve_key || !v_desc.js.is_indirect {
                let slot = jsast::id("$nv");
                Ok(vec![
                    jsast::const_("$nv", jsast::member(e, "v")),
                    jsast::const_("$nmo", jsast::index(slot.clone(), jsast::num(0))),
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(slot, jsast::num(0)),
                        jsast::id("$native1"),
                    ),
                    jsast::ret(jsast::id("$nmo")),
                ])
            } else {
                Ok(vec![
                    jsast::const_("$nmo", jsast::member(e.clone(), "v")),
                    jsast::assign_stmt(
                        jsast::AssignTarget::member(e.clone(), "v"),
                        jsast::id("$native1"),
                    ),
                    jsast::expr_stmt(jsast::method_call(
                        jsast::member(e.clone(), "m"),
                        "set",
                        vec![jsast::member(e, "k"), jsast::id("$native1")],
                    )),
                    jsast::ret(jsast::id("$nmo")),
                ])
            }
        }
        HashAuxOp::OccupiedRemove | HashAuxOp::OccupiedRemoveEntry => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let owned_v = tier2_val_owned(jsast::member(e.clone(), "v"), v_desc, opts, cfg);
            let ret_expr = if aux_op == HashAuxOp::OccupiedRemoveEntry {
                let owned_k = tier2_key_owned(
                    cx,
                    jsast::member(e.clone(), "k"),
                    jsast::member(e.clone(), "v"),
                    validated.k_kind,
                    cfg,
                )?;
                jsast::array(vec![owned_k, owned_v])
            } else {
                owned_v
            };
            Ok(vec![
                jsast::expr_stmt(jsast::method_call(
                    jsast::member(e.clone(), "m"),
                    "delete",
                    vec![jsast::member(e, "k")],
                )),
                jsast::ret(ret_expr),
            ])
        }
        HashAuxOp::VacantKey => {
            let owned = if cfg.preserve_key {
                jsast::member(e, "rk")
            } else {
                emit_decode_owned_key(cx, jsast::member(e, "k"), validated.k_kind, false)
                    .ok_or(SemanticDecline::WrongReturnType)?
            };
            let k_ref = if validated.k_desc.js.is_indirect {
                owned
            } else {
                ptr::slot(jsast::array(vec![owned]), jsast::num(0))
            };
            Ok(vec![jsast::ret(k_ref)])
        }
        HashAuxOp::VacantIntoKey => {
            let owned = if cfg.preserve_key {
                jsast::member(e, "rk")
            } else {
                emit_decode_owned_key(cx, jsast::member(e, "k"), validated.k_kind, false)
                    .ok_or(SemanticDecline::WrongReturnType)?
            };
            Ok(vec![jsast::ret(owned)])
        }
        HashAuxOp::VacantInsert | HashAuxOp::VacantInsertEntry => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let stored = if cfg.preserve_key {
                let v_expr = if v_desc.layout.is_zst() {
                    jsast::num(0)
                } else {
                    jsast::id("$native1")
                };
                jsast::array(vec![v_expr, jsast::member(e.clone(), "rk")])
            } else if v_desc.layout.is_zst() {
                jsast::num(0)
            } else if v_desc.js.is_indirect {
                jsast::id("$native1")
            } else {
                jsast::array(vec![jsast::id("$native1")])
            };
            let mut stmts = vec![
                jsast::const_("$nv", stored),
                jsast::expr_stmt(jsast::method_call(
                    jsast::member(e.clone(), "m"),
                    "set",
                    vec![jsast::member(e.clone(), "k"), jsast::id("$nv")],
                )),
            ];
            if aux_op == HashAuxOp::VacantInsertEntry {
                stmts.push(jsast::ret(jsast::object_of(vec![
                    ("m", jsast::member(e.clone(), "m")),
                    ("k", jsast::member(e, "k")),
                    ("v", jsast::id("$nv")),
                ])));
            } else {
                stmts.push(jsast::ret(tier2_val_ref(
                    jsast::id("$nv"),
                    v_desc,
                    opts,
                    cfg,
                )));
            }
            Ok(stmts)
        }
        HashAuxOp::VacantDrop => {
            // Only trivially non-throwing key drops are admitted when `VacantEntry` may drop.
            if !crate::lower::semantic_ops::drop::element_drop_is_trivially_nonthrowing(
                cx.table,
                cx.interns,
                validated.k_desc.id,
            ) {
                return Err(SemanticDecline::ElementHasOwnDrop);
            }
            Ok(vec![jsast::ret_void()])
        }
        HashAuxOp::IterSizeHint(_) => {
            let (hi_ty, some_idx, some_field) = size_hint_layout(cx)?;
            let hi_some = some_expr_for(cx, hi_ty, some_idx, some_field, jsast::id("$nl"))?;
            let rem = if opts.iter_snapshot {
                jsast::binary(
                    BinOp::Sub,
                    jsast::member(jsast::member(e.clone(), "a"), "length"),
                    jsast::member(e, "i"),
                )
            } else {
                jsast::member(e, "n")
            };
            Ok(vec![
                jsast::const_("$nl", rem),
                jsast::ret(jsast::array(vec![jsast::id("$nl"), hi_some])),
            ])
        }
        HashAuxOp::IterLen(_) => {
            check_usize_return(cx)?;
            let rem = if opts.iter_snapshot {
                jsast::binary(
                    BinOp::Sub,
                    jsast::member(jsast::member(e.clone(), "a"), "length"),
                    jsast::member(e, "i"),
                )
            } else {
                jsast::member(e, "n")
            };
            Ok(vec![jsast::ret(rem)])
        }
        HashAuxOp::IterClone(_) => {
            if !opts.iter_snapshot {
                return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
            }
            Ok(vec![jsast::ret(jsast::object_of(vec![
                ("a", jsast::member(e.clone(), "a")),
                ("i", jsast::member(e, "i")),
            ]))])
        }
        HashAuxOp::IterDefault(_) => {
            if opts.iter_snapshot {
                Ok(vec![jsast::ret(jsast::object_of(vec![
                    ("a", jsast::array(vec![])),
                    ("i", jsast::num(0)),
                ]))])
            } else {
                Ok(vec![jsast::ret(jsast::object_of(vec![
                    (
                        "it",
                        jsast::method_call(
                            jsast::new(jsast::id(if is_set { "Set" } else { "Map" }), vec![]),
                            "values",
                            vec![],
                        ),
                    ),
                    ("n", jsast::num(0)),
                ]))])
            }
        }
        HashAuxOp::IterDrop(family) => {
            if matches!(
                family,
                HashIterFamily::MapIntoIter | HashIterFamily::MapIntoValues
            ) && !validated.trivially_nonthrowing_drop
            {
                let Some((_, v_desc)) = validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                let glue = cx
                    .element_glue
                    .ok_or(SemanticDecline::ElementDropRequired)?;
                refs.insert(glue.clone());
                let is_val_only = family == HashIterFamily::MapIntoValues || cfg.preserve_key;
                let mut stmts = Vec::new();
                if opts.iter_snapshot {
                    stmts.push(jsast::const_("$nma", jsast::member(e.clone(), "a")));
                    stmts.push(jsast::let_("$nmi", jsast::member(e, "i")));
                } else {
                    stmts.push(jsast::const_(
                        "$nma",
                        jsast::method_call(
                            jsast::id("Array"),
                            "from",
                            vec![jsast::member(e, "it")],
                        ),
                    ));
                    stmts.push(jsast::let_("$nmi", jsast::num(0)));
                }
                let make_loop = || {
                    let raw = if is_val_only {
                        jsast::id("$nmr")
                    } else {
                        jsast::index(jsast::id("$nmr"), jsast::num(1))
                    };
                    let val_slot = if v_desc.js.is_indirect {
                        if cfg.preserve_key {
                            jsast::index(raw, jsast::num(0))
                        } else {
                            raw
                        }
                    } else if opts.unboxed_values {
                        ptr::slot(jsast::array(vec![raw]), jsast::num(0))
                    } else {
                        ptr::slot(raw, jsast::num(0))
                    };
                    jsast::while_(
                        jsast::binary(
                            BinOp::Lt,
                            jsast::id("$nmi"),
                            jsast::member(jsast::id("$nma"), "length"),
                        ),
                        vec![
                            jsast::const_(
                                "$nmr",
                                jsast::index(jsast::id("$nma"), jsast::id("$nmi")),
                            ),
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("$nmi"),
                                jsast::binary(BinOp::Add, jsast::id("$nmi"), jsast::num(1)),
                            ),
                            jsast::expr_stmt(jsast::call(jsast::id(glue.as_str()), vec![val_slot])),
                        ],
                    )
                };
                stmts.push(Stmt::TryCatch {
                    body: vec![make_loop()],
                    binding: "$nme".to_owned(),
                    handler: vec![
                        Stmt::TryCatch {
                            body: vec![make_loop()],
                            binding: "$nme2".to_owned(),
                            handler: vec![jsast::expr_stmt(emit_rt_call(
                                helpers,
                                ShimHelper::JsAbort,
                                vec![jsast::string("panic in a destructor during cleanup")],
                            ))],
                        },
                        jsast::throw(jsast::id("$nme")),
                    ],
                });
                stmts.push(jsast::ret_void());
                Ok(stmts)
            } else {
                Ok(vec![jsast::ret_void()])
            }
        }
        HashAuxOp::IterNext(family) => {
            // `HostHashMap::{iter,iter_mut,keys}` yield `&K::Class` (where `K::Class` is `str`
            // for `String`/`&str`, and `K` itself for primitive keys).
            let host_k_class_ty = || -> Result<TypeId, SemanticDecline> {
                if matches!(validated.k_kind, KeyKind::OwnedString | KeyKind::StrRef) {
                    cx.table
                        .iter()
                        .find(|d| d.kind == TypeKind::Str)
                        .map(|d| d.id)
                        .ok_or(SemanticDecline::WrongReturnType)
                } else {
                    Ok(validated.k_desc.id)
                }
            };
            let expected = match family {
                HashIterFamily::HostIter => {
                    let Some((_, v_desc)) = validated.val else {
                        return Err(SemanticDecline::UnknownElementLayout);
                    };
                    ExpectedOptionPayload::RefPair {
                        first: host_k_class_ty()?,
                        second: v_desc.id,
                    }
                }
                HashIterFamily::HostIterMut => {
                    let Some((_, v_desc)) = validated.val else {
                        return Err(SemanticDecline::UnknownElementLayout);
                    };
                    ExpectedOptionPayload::RefMutPair {
                        first: host_k_class_ty()?,
                        second: v_desc.id,
                    }
                }
                HashIterFamily::HostKeys => ExpectedOptionPayload::Ref {
                    pointee: host_k_class_ty()?,
                    mutable: false,
                },
                HashIterFamily::MapIter => {
                    let Some((_, v_desc)) = validated.val else {
                        return Err(SemanticDecline::UnknownElementLayout);
                    };
                    ExpectedOptionPayload::RefPair {
                        first: validated.k_desc.id,
                        second: v_desc.id,
                    }
                }
                HashIterFamily::MapIterMut => {
                    let Some((_, v_desc)) = validated.val else {
                        return Err(SemanticDecline::UnknownElementLayout);
                    };
                    ExpectedOptionPayload::RefMutPair {
                        first: validated.k_desc.id,
                        second: v_desc.id,
                    }
                }
                HashIterFamily::MapKeys | HashIterFamily::SetIter => ExpectedOptionPayload::Ref {
                    pointee: validated.k_desc.id,
                    mutable: false,
                },
                HashIterFamily::MapValues => {
                    let Some((_, v_desc)) = validated.val else {
                        return Err(SemanticDecline::UnknownElementLayout);
                    };
                    ExpectedOptionPayload::Ref {
                        pointee: v_desc.id,
                        mutable: false,
                    }
                }
                HashIterFamily::MapValuesMut => {
                    let Some((_, v_desc)) = validated.val else {
                        return Err(SemanticDecline::UnknownElementLayout);
                    };
                    ExpectedOptionPayload::Ref {
                        pointee: v_desc.id,
                        mutable: true,
                    }
                }
                HashIterFamily::MapIntoIter => {
                    let Some((_, v_desc)) = validated.val else {
                        return Err(SemanticDecline::UnknownElementLayout);
                    };
                    ExpectedOptionPayload::ValuePair {
                        first: validated.k_desc.id,
                        second: v_desc.id,
                    }
                }
                HashIterFamily::MapIntoKeys | HashIterFamily::SetIntoIter => {
                    ExpectedOptionPayload::Value(validated.k_desc.id)
                }
                HashIterFamily::MapIntoValues => {
                    let Some((_, v_desc)) = validated.val else {
                        return Err(SemanticDecline::UnknownElementLayout);
                    };
                    ExpectedOptionPayload::Value(v_desc.id)
                }
            };
            let (none_idx, some_idx, some_field) = option_layout(cx, expected)?;
            let mut stmts = Vec::new();
            let direct_snapshot_key_slot = opts.iter_snapshot
                && !cfg.preserve_key
                && validated.k_kind == KeyKind::Primitive
                && !validated.k_desc.js.is_indirect
                && matches!(
                    family,
                    HashIterFamily::HostKeys | HashIterFamily::MapKeys | HashIterFamily::SetIter
                );
            let raw_item = if opts.iter_snapshot {
                stmts.push(jsast::const_("$ni", jsast::member(e.clone(), "i")));
                stmts.push(jsast::const_("$na", jsast::member(e.clone(), "a")));
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::Ge,
                        jsast::id("$ni"),
                        jsast::member(jsast::id("$na"), "length"),
                    ),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(e, "i"),
                    jsast::binary(BinOp::Add, jsast::id("$ni"), jsast::num(1)),
                ));
                if direct_snapshot_key_slot {
                    jsast::undefined()
                } else {
                    stmts.push(jsast::const_(
                        "$ne",
                        jsast::index(jsast::id("$na"), jsast::id("$ni")),
                    ));
                    jsast::id("$ne")
                }
            } else {
                stmts.push(jsast::const_(
                    "$nr",
                    jsast::method_call(jsast::member(e.clone(), "it"), "next", vec![]),
                ));
                stmts.push(jsast::if_(
                    jsast::member(jsast::id("$nr"), "done"),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ));
                stmts.push(jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Sub,
                    jsast::AssignTarget::member(e, "n"),
                    jsast::num(1),
                )));
                stmts.push(jsast::const_(
                    "$ne",
                    jsast::member(jsast::id("$nr"), "value"),
                ));
                jsast::id("$ne")
            };
            let payload = match family {
                HashIterFamily::HostIter | HashIterFamily::HostIterMut => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    let is_host_str_key =
                        matches!(validated.k_kind, KeyKind::OwnedString | KeyKind::StrRef);
                    if is_host_str_key && cx.fat_str {
                        return Err(SemanticDecline::WrongReturnType);
                    }
                    // When `!opts.iter_snapshot`, `$ne` is a fresh unshared `[key, val]` pair from
                    // `Map.prototype.entries().next()`. If `K::Class` is `str` (direct JS string)
                    // and `V` is indirect, `$ne` is already `[&str, &V]` / `[&str, &mut V]`.
                    if is_host_str_key && v_desc.js.is_indirect && !opts.iter_snapshot {
                        raw_item
                    } else {
                        let k_raw = jsast::index(raw_item.clone(), jsast::num(0));
                        let v_raw = jsast::index(raw_item.clone(), jsast::num(1));
                        let k_ref = if is_host_str_key {
                            k_raw
                        } else if !cfg.preserve_key
                            && validated.k_kind == KeyKind::Primitive
                            && !validated.k_desc.js.is_indirect
                        {
                            // Reuse `$ne` (`[k, v]`) at index 0 as the immutable `&K` slot backing
                            // array instead of allocating an extra `[k]` wrapper per entry.
                            ptr::slot(raw_item.clone(), jsast::num(0))
                        } else {
                            tier2_key_ref(
                                cx,
                                k_raw,
                                v_raw.clone(),
                                validated.k_desc,
                                validated.k_kind,
                                cfg,
                            )?
                        };
                        let v_ref = if !cfg.preserve_key
                            && opts.unboxed_values
                            && !v_desc.js.is_indirect
                            && !v_desc.layout.is_zst()
                        {
                            ptr::slot(raw_item, jsast::num(1))
                        } else {
                            tier2_val_ref(v_raw, v_desc, opts, cfg)
                        };
                        jsast::array(vec![k_ref, v_ref])
                    }
                }
                HashIterFamily::HostKeys => {
                    if matches!(validated.k_kind, KeyKind::OwnedString | KeyKind::StrRef) {
                        if cx.fat_str {
                            return Err(SemanticDecline::WrongReturnType);
                        }
                        raw_item
                    } else if direct_snapshot_key_slot {
                        ptr::slot(jsast::id("$na"), jsast::id("$ni"))
                    } else {
                        tier2_key_ref(
                            cx,
                            raw_item,
                            jsast::undefined(),
                            validated.k_desc,
                            validated.k_kind,
                            cfg,
                        )?
                    }
                }
                HashIterFamily::MapIter | HashIterFamily::MapIterMut => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    let (k_js, v_entry) = if cfg.preserve_key {
                        (jsast::undefined(), raw_item.clone())
                    } else {
                        (
                            jsast::index(raw_item.clone(), jsast::num(0)),
                            jsast::index(raw_item.clone(), jsast::num(1)),
                        )
                    };
                    let k_ref = if !cfg.preserve_key
                        && validated.k_kind == KeyKind::Primitive
                        && !validated.k_desc.js.is_indirect
                    {
                        ptr::slot(raw_item.clone(), jsast::num(0))
                    } else {
                        tier2_key_ref(
                            cx,
                            k_js,
                            v_entry.clone(),
                            validated.k_desc,
                            validated.k_kind,
                            cfg,
                        )?
                    };
                    let v_ref = if !cfg.preserve_key
                        && opts.unboxed_values
                        && !v_desc.js.is_indirect
                        && !v_desc.layout.is_zst()
                    {
                        ptr::slot(raw_item, jsast::num(1))
                    } else {
                        tier2_val_ref(v_entry, v_desc, opts, cfg)
                    };
                    jsast::array(vec![k_ref, v_ref])
                }
                HashIterFamily::MapKeys | HashIterFamily::SetIter => {
                    if direct_snapshot_key_slot {
                        ptr::slot(jsast::id("$na"), jsast::id("$ni"))
                    } else if cfg.preserve_key {
                        tier2_key_ref(
                            cx,
                            jsast::undefined(),
                            raw_item,
                            validated.k_desc,
                            validated.k_kind,
                            cfg,
                        )?
                    } else {
                        tier2_key_ref(
                            cx,
                            raw_item,
                            jsast::undefined(),
                            validated.k_desc,
                            validated.k_kind,
                            cfg,
                        )?
                    }
                }
                HashIterFamily::MapValues | HashIterFamily::MapValuesMut => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    tier2_val_ref(raw_item, v_desc, opts, cfg)
                }
                HashIterFamily::MapIntoIter => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    let (k_js, v_entry) = if cfg.preserve_key {
                        (jsast::undefined(), raw_item)
                    } else {
                        (
                            jsast::index(raw_item.clone(), jsast::num(0)),
                            jsast::index(raw_item, jsast::num(1)),
                        )
                    };
                    let owned_k =
                        tier2_key_owned(cx, k_js, v_entry.clone(), validated.k_kind, cfg)?;
                    let owned_v = tier2_val_owned(v_entry, v_desc, opts, cfg);
                    jsast::array(vec![owned_k, owned_v])
                }
                HashIterFamily::MapIntoKeys | HashIterFamily::SetIntoIter => {
                    if cfg.preserve_key {
                        tier2_key_owned(cx, jsast::undefined(), raw_item, validated.k_kind, cfg)?
                    } else {
                        tier2_key_owned(cx, raw_item, jsast::undefined(), validated.k_kind, cfg)?
                    }
                }
                HashIterFamily::MapIntoValues => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    tier2_val_owned(raw_item, v_desc, opts, cfg)
                }
            };
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            Ok(stmts)
        }
    }
}
