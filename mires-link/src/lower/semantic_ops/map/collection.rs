//! Native JS `Map`/`Set` method emitters (`new`, `get`, `insert`, `remove`, `clear`, `drop`, etc.).

use std::collections::BTreeSet;

use mires_runtime::rt_helper::ShimHelper;

use crate::item::JsName;
use crate::jir::semantic::BodySemantic;
use crate::jir::types::{TypeDescriptor, TypeKind};
use crate::jsast::{self, BinOp, Expr, Stmt};
use crate::lower::semantic_ops::{slot_type, type_get, LowerCx, SemanticDecline, SignatureSlot};
use crate::ptr;

use super::classify::{
    collection_ty_from_sig, validate_collection_desc, value_is_provably_non_undefined,
    CloneValKind, KeyKind, ValidatedCollection,
};
use super::key_layout::{
    bind_receiver, check_usize_ty, classify_clone_val, emit_key, lookup_key_lowering_for,
    none_expr, option_layout, owned_key_lowering_for, some_expr, ExpectedOptionPayload,
};
use super::{
    emit_rt_call, receiver_access, CollectionRewrite, MapLowerConfig, MapOp, MapRewriteOpts,
    NativeCollectionKind, HASH_MAX_ITEMS_32,
};

#[expect(
    clippy::too_many_arguments,
    reason = "drop loop emission needs receiver, value descriptor, storage policy, drop glue, and output sets"
)]
pub(super) fn emit_drop_values_loop(
    recv: Expr,
    recv_is_ident: bool,
    v_desc: &TypeDescriptor,
    unboxed: bool,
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
            jsast::id("$nmv")
        } else if unboxed {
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
        | MapOp::ShrinkToFit
        | MapOp::Drop => 1,
        MapOp::WithCapacityAndHasher
        | MapOp::ContainsKey
        | MapOp::Get
        | MapOp::GetMut
        | MapOp::Remove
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
/// operation into a native JS `Map` / `Set` body.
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
fn rewrite_collection_with_config(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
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
        MapOp::Clone | MapOp::Len | MapOp::IsEmpty | MapOp::ContainsKey | MapOp::Get => {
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
        | MapOp::Reserve
        | MapOp::ShrinkToFit
        | MapOp::ShrinkTo => {
            if recv_mut != Some(true) {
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

    let validated = validate_collection_desc(cx, kind, map_ty)?;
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

    if cfg.preserve_key {
        if kind != NativeCollectionKind::BTreeMap || validated.k_kind != KeyKind::OwnedString {
            return Err(SemanticDecline::WrongArgumentType(0));
        }
        if opts.unboxed_values {
            return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
        }
    }

    // Defense-in-depth check on `opts.unboxed_values` for direct values.
    if let Some((raw_v_ty, v_desc)) = validated.val {
        if opts.unboxed_values
            && !v_desc.js.is_indirect
            && !value_is_provably_non_undefined(cx.table, raw_v_ty, cx.fat_str)
        {
            return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
        }
        if op == MapOp::GetMut && opts.unboxed_values && !v_desc.js.is_indirect {
            return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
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
            let entry_clone = match val_kind {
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
                    opts.unboxed_values,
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
                opts.unboxed_values,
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
            let (recv, _) = receiver_access(cx)?;
            let payload = if v_desc.js.is_indirect {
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
                // `BTreeMap::insert` semantics (original stored key is NOT replaced) hold exactly.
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
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                    vec![
                        jsast::expr_stmt(jsast::method_call(
                            map_expr,
                            "set",
                            vec![
                                jsast::id("$nmk"),
                                jsast::array(vec![jsast::id("$native2"), jsast::id("$native1")]),
                            ],
                        )),
                        jsast::if_(unused_result_cond(), vec![jsast::ret_void()]),
                        jsast::ret(none_expr(cx, none_idx)?),
                    ],
                ));
                stmts.push(jsast::if_(
                    unused_result_cond(),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(jsast::id("$nmp"), jsast::num(0)),
                            jsast::id("$native2"),
                        ),
                        jsast::ret_void(),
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
                return Ok(stmts);
            }
            let store_direct = v_desc.js.is_indirect || opts.unboxed_values;
            if validated.trivially_nonthrowing_drop {
                let unused_result_cond = jsast::binary(
                    BinOp::Gt,
                    jsast::member(jsast::id("arguments"), "length"),
                    jsast::num(3),
                );
                let stored = if store_direct {
                    jsast::id("$native2")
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
                    vec![jsast::id("$nmk"), jsast::id("$native2")],
                )));
                stmts.push(jsast::ret(jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                    none_expr(cx, none_idx)?,
                    some_expr(cx, some_idx, some_field, jsast::id("$nmp"))?,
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
            let payload = if store_direct {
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
    }
}
