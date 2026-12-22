//! Tier-1 flat TypedArray open-addressed hash table emitters (`StdHashMap`, `StdHashSet`, and
//! non-iterated numeric `HostHashMap`).
//!
//! Table object layout (monomorphic across all Tier-1 maps/sets):
//! `{ c: Uint8Array, k: KArray, v: VArray | null, m: mask, size: number, tomb: number, s: seed }`
//! where `c[i]` is `0` (empty), `1` (tombstone), or `0x80 | tag7` (occupied).
//!
//! Because `m.v` is a flat TypedArray (or dense JS `Array`) indexed directly by slot `i`, `&mut V`
//! references returned by `get_mut`, `entry`, `iter_mut`, and `values_mut` use `{ $b: m.v, $o: i }`
//! directly with ZERO per-entry `[v]` box allocations.

use std::collections::BTreeSet;

use mires_runtime::rt_helper::ShimHelper;

use crate::item::JsName;
use crate::jir::types::{TypeDescriptor, TypeId, TypeKind};
use crate::jsast::{self, BinOp, CompoundOp, Expr, Stmt};
use crate::lower::semantic_ops::{slot_type, type_get, LowerCx, SemanticDecline, SignatureSlot};
use crate::ptr;

use super::classify::{
    collection_ty_from_sig, validate_collection_desc, CloneValKind, KeyKind, ValidatedCollection,
};
use super::key_layout::{
    bind_receiver, check_usize_return, check_usize_ty, classify_clone_val, emit_decode_owned_key,
    emit_key, entry_enum_layout, lookup_key_lowering_for, none_expr, option_layout,
    owned_key_lowering_for, size_hint_layout, some_expr, some_expr_for, zst_ref_expr,
    ExpectedOptionPayload,
};
use super::{
    emit_rt_call, receiver, receiver_access, HashAuxOp, HashIterFamily, MapLowerConfig, MapOp,
    NativeCollectionKind, Tier1KeyHelpers as _, Tier1Layout,
};

fn coerce_tier1_key(expr: Expr, layout: Tier1Layout) -> Expr {
    if layout.key_is_bool {
        jsast::cond(expr, jsast::num(1), jsast::num(0))
    } else {
        expr
    }
}

fn tier1_val_ref(map_expr: Expr, slot_expr: Expr, v_desc: &TypeDescriptor) -> Expr {
    if v_desc.layout.is_zst() {
        zst_ref_expr(v_desc)
    } else if v_desc.js.is_indirect {
        jsast::index(jsast::member(map_expr, "v"), slot_expr)
    } else {
        ptr::slot(jsast::member(map_expr, "v"), slot_expr)
    }
}

fn tier1_val_owned(map_expr: Expr, slot_expr: Expr, v_desc: &TypeDescriptor) -> Expr {
    if v_desc.layout.is_zst() {
        jsast::undefined()
    } else {
        jsast::index(jsast::member(map_expr, "v"), slot_expr)
    }
}

fn tier1_key_ref(
    cx: &LowerCx<'_>,
    map_expr: Expr,
    slot_expr: Expr,
    k_desc: &TypeDescriptor,
    k_kind: KeyKind,
    layout: Tier1Layout,
) -> Result<Expr, SemanticDecline> {
    if matches!(k_kind, KeyKind::PackedIntTuple(_))
        || layout.key_is_bool
        || k_desc.layout.size() != Some(4)
    {
        let raw = jsast::index(jsast::member(map_expr, "k"), slot_expr);
        let decoded = emit_decode_owned_key(cx, raw, k_kind, layout.key_is_bool)
            .ok_or(SemanticDecline::WrongReturnType)?;
        if k_desc.js.is_indirect {
            Ok(decoded)
        } else {
            Ok(ptr::slot(jsast::array(vec![decoded]), jsast::num(0)))
        }
    } else {
        Ok(ptr::slot(jsast::member(map_expr, "k"), slot_expr))
    }
}

fn tier1_key_owned(
    cx: &LowerCx<'_>,
    map_expr: Expr,
    slot_expr: Expr,
    k_kind: KeyKind,
    layout: Tier1Layout,
) -> Result<Expr, SemanticDecline> {
    let raw = jsast::index(jsast::member(map_expr, "k"), slot_expr);
    emit_decode_owned_key(cx, raw, k_kind, layout.key_is_bool)
        .ok_or(SemanticDecline::WrongReturnType)
}

struct Tier1DropLoop<'a> {
    recv: Expr,
    recv_is_ident: bool,
    start_idx: Expr,
    layout: Tier1Layout,
    v_desc: &'a TypeDescriptor,
    glue: &'a JsName,
    clear_map: bool,
}

fn emit_tier1_drop_loop(
    spec: Tier1DropLoop<'_>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Vec<Stmt> {
    let Tier1DropLoop {
        recv,
        recv_is_ident,
        start_idx,
        layout,
        v_desc,
        glue,
        clear_map,
    } = spec;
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
    stmts.push(jsast::const_("$nmc", jsast::member(map_expr.clone(), "c")));
    stmts.push(jsast::const_("$nmv", jsast::member(map_expr.clone(), "v")));
    stmts.push(jsast::const_(
        "$nmn",
        jsast::member(jsast::id("$nmc"), "length"),
    ));
    stmts.push(jsast::let_("$nmi", start_idx));
    let mut snap_body = vec![
        jsast::const_("$nma", jsast::array(vec![])),
        jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("$nmi"), jsast::id("$nmn")),
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Ge,
                        jsast::index(jsast::id("$nmc"), jsast::id("$nmi")),
                        jsast::num(128),
                    ),
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::id("$nma"),
                        "push",
                        vec![jsast::index(jsast::id("$nmv"), jsast::id("$nmi"))],
                    ))],
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::ident("$nmi"),
                    jsast::num(1),
                )),
            ],
        ),
    ];
    if clear_map {
        snap_body.push(jsast::expr_stmt(emit_rt_call(
            helpers,
            ShimHelper::T1Clear,
            vec![map_expr, jsast::boolean(layout.val.is_js_array())],
        )));
    }
    stmts.extend(snap_body);
    stmts.push(jsast::let_("$nmj", jsast::num(0)));
    let make_loop = || {
        let glue_arg = if v_desc.js.is_indirect {
            jsast::id("$nmx")
        } else {
            ptr::slot(jsast::array(vec![jsast::id("$nmx")]), jsast::num(0))
        };
        jsast::while_(
            jsast::binary(
                BinOp::Lt,
                jsast::id("$nmj"),
                jsast::member(jsast::id("$nma"), "length"),
            ),
            vec![
                jsast::const_("$nmx", jsast::index(jsast::id("$nma"), jsast::id("$nmj"))),
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("$nmj"),
                    jsast::binary(BinOp::Add, jsast::id("$nmj"), jsast::num(1)),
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

#[expect(
    clippy::too_many_lines,
    reason = "single dispatch table covering all Tier-1 flat TypedArray collection operations"
)]
pub(super) fn emit_tier1_op(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    layout: Tier1Layout,
    validated: &ValidatedCollection<'_>,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let is_set = kind == NativeCollectionKind::StdHashSet;
    let k_code = jsast::num(f64::from(layout.key.code()));
    let v_code = jsast::num(f64::from(layout.val.code()));

    match op {
        MapOp::New | MapOp::WithHasher => Ok(vec![jsast::ret(emit_rt_call(
            helpers,
            ShimHelper::T1New,
            vec![k_code, v_code, jsast::num(0)],
        ))]),
        MapOp::WithCapacity | MapOp::WithCapacityAndHasher => {
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(0))?)?;
            Ok(vec![jsast::ret(emit_rt_call(
                helpers,
                ShimHelper::T1New,
                vec![k_code, v_code, jsast::id("$native0")],
            ))])
        }
        MapOp::Clone => {
            let (recv, _) = receiver_access(cx)?;
            let (map_ty, _) = collection_ty_from_sig(cx, op)?;
            if cx.table.peeled(cx.sig.result) != cx.table.peeled(map_ty) {
                return Err(SemanticDecline::WrongReturnType);
            }
            if is_set {
                return Ok(vec![jsast::ret(emit_rt_call(
                    helpers,
                    ShimHelper::T1Clone,
                    vec![recv, k_code, v_code],
                ))]);
            }
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let clone_cfg = MapLowerConfig {
                str_repr: if cx.native_string_enabled {
                    crate::lower::StrWireRepr::Bytes
                } else {
                    cx.str_repr
                },
                preserve_key: false,
            };
            let val_kind = classify_clone_val(cx, v_desc, clone_cfg)
                .ok_or(SemanticDecline::WrongArgumentType(0))?;
            let args = match val_kind {
                CloneValKind::Zst | CloneValKind::DirectCopy => vec![recv, k_code, v_code],
                CloneValKind::NativeString => {
                    let clone_str = jsast::arrow(
                        vec!["$nv".to_owned()],
                        jsast::object_of(vec![
                            ("s", jsast::member(jsast::id("$nv"), "s")),
                            (
                                "cap",
                                jsast::member(jsast::member(jsast::id("$nv"), "s"), "length"),
                            ),
                        ]),
                    );
                    vec![recv, k_code, v_code, clone_str]
                }
            };
            Ok(vec![jsast::ret(emit_rt_call(
                helpers,
                ShimHelper::T1Clone,
                args,
            ))])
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
                jsast::expr_stmt(emit_rt_call(
                    helpers,
                    ShimHelper::T1Reserve,
                    vec![recv, k_code, v_code, jsast::id("$native1")],
                )),
                jsast::ret_void(),
            ])
        }
        MapOp::Clear => {
            crate::lower::semantic_ops::legality_unit_return(cx)?;
            let (recv, recv_is_ident) = receiver_access(cx)?;
            if validated.trivially_nonthrowing_drop {
                Ok(vec![
                    jsast::expr_stmt(emit_rt_call(
                        helpers,
                        ShimHelper::T1Clear,
                        vec![recv, jsast::boolean(layout.val.is_js_array())],
                    )),
                    jsast::ret_void(),
                ])
            } else {
                let Some((_, v_desc)) = validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                let glue = cx
                    .element_glue
                    .ok_or(SemanticDecline::ElementDropRequired)?;
                Ok(emit_tier1_drop_loop(
                    Tier1DropLoop {
                        recv,
                        recv_is_ident,
                        start_idx: jsast::num(0),
                        layout,
                        v_desc,
                        glue,
                        clear_map: true,
                    },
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
            Ok(emit_tier1_drop_loop(
                Tier1DropLoop {
                    recv,
                    recv_is_ident,
                    start_idx: jsast::num(0),
                    layout,
                    v_desc,
                    glue,
                    clear_map: false,
                },
                helpers,
                refs,
            ))
        }
        MapOp::ContainsKey => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let (setup, raw_k) = emit_key(
                &lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let key = coerce_tier1_key(raw_k, layout);
            let (recv, _) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::ret(jsast::binary(
                BinOp::Ge,
                emit_rt_call(helpers, layout.key.find_helper(), vec![recv, key]),
                jsast::num(0),
            )));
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
            let (setup, raw_k) = emit_key(
                &lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let key = coerce_tier1_key(raw_k, layout);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_(
                "$nms",
                emit_rt_call(
                    helpers,
                    layout.key.find_helper(),
                    vec![map_expr.clone(), key],
                ),
            ));
            let payload = tier1_val_ref(map_expr, jsast::id("$nms"), v_desc);
            stmts.push(jsast::ret(jsast::cond(
                jsast::binary(BinOp::Lt, jsast::id("$nms"), jsast::num(0)),
                none_expr(cx, none_idx)?,
                some_expr(cx, some_idx, some_field, payload)?,
            )));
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
            let (setup, raw_k) = emit_key(
                &lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let key = coerce_tier1_key(raw_k, layout);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_(
                "$nms",
                emit_rt_call(
                    helpers,
                    layout.key.find_helper(),
                    vec![map_expr.clone(), key],
                ),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::Lt, jsast::id("$nms"), jsast::num(0)),
                vec![jsast::ret(none_expr(cx, none_idx)?)],
            ));
            let k_ref = tier1_key_ref(
                cx,
                map_expr.clone(),
                jsast::id("$nms"),
                validated.k_desc,
                validated.k_kind,
                layout,
            )?;
            let v_ref = tier1_val_ref(map_expr, jsast::id("$nms"), v_desc);
            stmts.push(jsast::ret(some_expr(
                cx,
                some_idx,
                some_field,
                jsast::array(vec![k_ref, v_ref]),
            )?));
            Ok(stmts)
        }
        MapOp::Insert if is_set => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let (setup, raw_k) = emit_key(
                &owned_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let key = coerce_tier1_key(raw_k, layout);
            let (recv, _) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::ret(jsast::binary(
                BinOp::Lt,
                emit_rt_call(helpers, layout.key.put_helper(), vec![recv, key, v_code]),
                jsast::num(0),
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
            let (setup, raw_k) = emit_key(
                &owned_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let key = coerce_tier1_key(raw_k, layout);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_(
                "$nms",
                emit_rt_call(
                    helpers,
                    layout.key.put_helper(),
                    vec![map_expr.clone(), key, v_code],
                ),
            ));
            if v_desc.layout.is_zst() {
                stmts.push(jsast::ret(jsast::cond(
                    jsast::binary(BinOp::Lt, jsast::id("$nms"), jsast::num(0)),
                    none_expr(cx, none_idx)?,
                    some_expr(cx, some_idx, some_field, jsast::undefined())?,
                )));
                return Ok(stmts);
            }
            if validated.trivially_nonthrowing_drop {
                let unused_result_cond = jsast::binary(
                    BinOp::Gt,
                    jsast::member(jsast::id("arguments"), "length"),
                    jsast::num(3),
                );
                let slot_idx = jsast::cond(
                    jsast::binary(BinOp::Lt, jsast::id("$nms"), jsast::num(0)),
                    jsast::unary(jsast::UnOp::BitNot, jsast::id("$nms")),
                    jsast::id("$nms"),
                );
                stmts.push(jsast::if_(
                    unused_result_cond,
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(
                                jsast::member(map_expr.clone(), "v"),
                                slot_idx,
                            ),
                            jsast::id("$native2"),
                        ),
                        jsast::ret_void(),
                    ],
                ));
            }
            stmts.push(jsast::if_(
                jsast::binary(BinOp::Lt, jsast::id("$nms"), jsast::num(0)),
                vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(
                            jsast::member(map_expr.clone(), "v"),
                            jsast::unary(jsast::UnOp::BitNot, jsast::id("$nms")),
                        ),
                        jsast::id("$native2"),
                    ),
                    jsast::ret(none_expr(cx, none_idx)?),
                ],
            ));
            stmts.push(jsast::const_(
                "$nmo",
                jsast::index(jsast::member(map_expr.clone(), "v"), jsast::id("$nms")),
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::member(map_expr, "v"), jsast::id("$nms")),
                jsast::id("$native2"),
            ));
            stmts.push(jsast::ret(some_expr(
                cx,
                some_idx,
                some_field,
                jsast::id("$nmo"),
            )?));
            Ok(stmts)
        }
        MapOp::Remove if is_set => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let (setup, raw_k) = emit_key(
                &lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let key = coerce_tier1_key(raw_k, layout);
            let (recv, _) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::ret(jsast::binary(
                BinOp::Ge,
                emit_rt_call(helpers, layout.key.del_helper(), vec![recv, key]),
                jsast::num(0),
            )));
            Ok(stmts)
        }
        MapOp::Remove | MapOp::RemoveEntry => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let is_entry = op == MapOp::RemoveEntry;
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                if is_entry {
                    ExpectedOptionPayload::ValuePair {
                        first: validated.k_desc.id,
                        second: v_desc.id,
                    }
                } else {
                    ExpectedOptionPayload::Value(v_desc.id)
                },
            )?;
            let (setup, raw_k) = emit_key(
                &lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let key = coerce_tier1_key(raw_k, layout);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_(
                "$nms",
                emit_rt_call(
                    helpers,
                    layout.key.del_helper(),
                    vec![map_expr.clone(), key],
                ),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::Lt, jsast::id("$nms"), jsast::num(0)),
                vec![jsast::ret(none_expr(cx, none_idx)?)],
            ));
            let val_expr = if v_desc.layout.is_zst() {
                jsast::undefined()
            } else {
                stmts.push(jsast::const_(
                    "$nmo",
                    jsast::index(jsast::member(map_expr.clone(), "v"), jsast::id("$nms")),
                ));
                if layout.val.is_js_array() {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(
                            jsast::member(map_expr.clone(), "v"),
                            jsast::id("$nms"),
                        ),
                        jsast::undefined(),
                    ));
                }
                jsast::id("$nmo")
            };
            let payload = if is_entry {
                let owned_k =
                    tier1_key_owned(cx, map_expr, jsast::id("$nms"), validated.k_kind, layout)?;
                jsast::array(vec![owned_k, val_expr])
            } else {
                val_expr
            };
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            Ok(stmts)
        }
        MapOp::Entry => {
            if is_set {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
            let (occ_idx, occ_field, _occ_ty, vac_idx, vac_field, _vac_ty) =
                entry_enum_layout(cx, cx.sig.result)?;
            let (setup, raw_k) = emit_key(
                &owned_key_lowering_for(cx, validated.k_desc, validated.k_kind)?,
                helpers,
            );
            let key = coerce_tier1_key(raw_k, layout);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_("$nmk", key));
            stmts.push(jsast::const_(
                "$nms",
                emit_rt_call(
                    helpers,
                    layout.key.find_helper(),
                    vec![map_expr.clone(), jsast::id("$nmk")],
                ),
            ));
            let vac_obj = jsast::object_of(vec![("m", map_expr.clone()), ("k", jsast::id("$nmk"))]);
            let occ_obj = jsast::object_of(vec![("m", map_expr), ("i", jsast::id("$nms"))]);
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
                jsast::binary(BinOp::Lt, jsast::id("$nms"), jsast::num(0)),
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
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("m", map_expr.clone()),
                ("i", jsast::num(0)),
                ("n", jsast::member(map_expr, "size")),
            ])));
            Ok(stmts)
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "single dispatch covering all Tier-1 OccupiedEntry, VacantEntry, and Iterator methods"
)]
pub(super) fn emit_tier1_aux_op(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    aux_op: HashAuxOp,
    layout: Tier1Layout,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let validated = validate_collection_desc(cx, kind, map_ty)?;
    let k_code = jsast::num(f64::from(layout.key.code()));
    let v_code = jsast::num(f64::from(layout.val.code()));
    let e = receiver();

    match aux_op {
        HashAuxOp::OccupiedKey => {
            let k_ref = tier1_key_ref(
                cx,
                jsast::member(e.clone(), "m"),
                jsast::member(e, "i"),
                validated.k_desc,
                validated.k_kind,
                layout,
            )?;
            Ok(vec![jsast::ret(k_ref)])
        }
        HashAuxOp::OccupiedGet | HashAuxOp::OccupiedGetMut | HashAuxOp::OccupiedIntoMut => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            Ok(vec![jsast::ret(tier1_val_ref(
                jsast::member(e.clone(), "m"),
                jsast::member(e, "i"),
                v_desc,
            ))])
        }
        HashAuxOp::OccupiedInsert => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            if v_desc.layout.is_zst() {
                return Ok(vec![jsast::ret(jsast::undefined())]);
            }
            let m = jsast::id("$nm");
            let i = jsast::id("$ni");
            Ok(vec![
                jsast::const_("$nm", jsast::member(e.clone(), "m")),
                jsast::const_("$ni", jsast::member(e, "i")),
                jsast::const_(
                    "$nmo",
                    jsast::index(jsast::member(m.clone(), "v"), i.clone()),
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::index(jsast::member(m, "v"), i),
                    jsast::id("$native1"),
                ),
                jsast::ret(jsast::id("$nmo")),
            ])
        }
        HashAuxOp::OccupiedRemove | HashAuxOp::OccupiedRemoveEntry => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let m = jsast::id("$nm");
            let i = jsast::id("$ni");
            let mut stmts = vec![
                jsast::const_("$nm", jsast::member(e.clone(), "m")),
                jsast::const_("$ni", jsast::member(e, "i")),
            ];
            let old_val = if v_desc.layout.is_zst() {
                jsast::undefined()
            } else {
                stmts.push(jsast::const_(
                    "$nmo",
                    jsast::index(jsast::member(m.clone(), "v"), i.clone()),
                ));
                if layout.val.is_js_array() {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(jsast::member(m.clone(), "v"), i.clone()),
                        jsast::undefined(),
                    ));
                }
                jsast::id("$nmo")
            };
            let ret_expr = if aux_op == HashAuxOp::OccupiedRemoveEntry {
                let owned_k = tier1_key_owned(cx, m.clone(), i.clone(), validated.k_kind, layout)?;
                jsast::array(vec![owned_k, old_val])
            } else {
                old_val
            };
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::member(m.clone(), "c"), i),
                jsast::num(1),
            ));
            stmts.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Sub,
                jsast::AssignTarget::member(m.clone(), "size"),
                jsast::num(1),
            )));
            stmts.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::AssignTarget::member(m, "tomb"),
                jsast::num(1),
            )));
            stmts.push(jsast::ret(ret_expr));
            Ok(stmts)
        }
        HashAuxOp::VacantKey => {
            let decoded = emit_decode_owned_key(
                cx,
                jsast::member(e, "k"),
                validated.k_kind,
                layout.key_is_bool,
            )
            .ok_or(SemanticDecline::WrongReturnType)?;
            let k_ref = if validated.k_desc.js.is_indirect {
                decoded
            } else {
                ptr::slot(jsast::array(vec![decoded]), jsast::num(0))
            };
            Ok(vec![jsast::ret(k_ref)])
        }
        HashAuxOp::VacantIntoKey => {
            let decoded = emit_decode_owned_key(
                cx,
                jsast::member(e, "k"),
                validated.k_kind,
                layout.key_is_bool,
            )
            .ok_or(SemanticDecline::WrongReturnType)?;
            Ok(vec![jsast::ret(decoded)])
        }
        HashAuxOp::VacantInsert | HashAuxOp::VacantInsertEntry => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let m = jsast::id("$nm");
            let mut stmts = vec![
                jsast::const_("$nm", jsast::member(e.clone(), "m")),
                jsast::const_(
                    "$ns",
                    emit_rt_call(
                        helpers,
                        layout.key.put_helper(),
                        vec![m.clone(), jsast::member(e, "k"), v_code],
                    ),
                ),
                jsast::const_(
                    "$ni",
                    jsast::cond(
                        jsast::binary(BinOp::Lt, jsast::id("$ns"), jsast::num(0)),
                        jsast::unary(jsast::UnOp::BitNot, jsast::id("$ns")),
                        jsast::id("$ns"),
                    ),
                ),
            ];
            if !v_desc.layout.is_zst() {
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(jsast::member(m.clone(), "v"), jsast::id("$ni")),
                    jsast::id("$native1"),
                ));
            }
            if aux_op == HashAuxOp::VacantInsertEntry {
                stmts.push(jsast::ret(jsast::object_of(vec![
                    ("m", m),
                    ("i", jsast::id("$ni")),
                ])));
            } else {
                stmts.push(jsast::ret(tier1_val_ref(m, jsast::id("$ni"), v_desc)));
            }
            Ok(stmts)
        }
        HashAuxOp::VacantDrop => Ok(vec![jsast::ret_void()]),
        HashAuxOp::IterSizeHint(_) => {
            let (hi_ty, some_idx, some_field) = size_hint_layout(cx)?;
            let hi_some = some_expr_for(cx, hi_ty, some_idx, some_field, jsast::id("$nl"))?;
            Ok(vec![
                jsast::const_("$nl", jsast::member(e, "n")),
                jsast::ret(jsast::array(vec![jsast::id("$nl"), hi_some])),
            ])
        }
        HashAuxOp::IterLen(_) => {
            check_usize_return(cx)?;
            Ok(vec![jsast::ret(jsast::member(e, "n"))])
        }
        HashAuxOp::IterClone(_) => Ok(vec![jsast::ret(jsast::object_of(vec![
            ("m", jsast::member(e.clone(), "m")),
            ("i", jsast::member(e.clone(), "i")),
            ("n", jsast::member(e, "n")),
        ]))]),
        HashAuxOp::IterDefault(_) => Ok(vec![jsast::ret(jsast::object_of(vec![
            (
                "m",
                emit_rt_call(
                    helpers,
                    ShimHelper::T1New,
                    vec![k_code, v_code, jsast::num(0)],
                ),
            ),
            ("i", jsast::num(0)),
            ("n", jsast::num(0)),
        ]))]),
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
                Ok(emit_tier1_drop_loop(
                    Tier1DropLoop {
                        recv: jsast::member(e.clone(), "m"),
                        recv_is_ident: false,
                        start_idx: jsast::member(e, "i"),
                        layout,
                        v_desc,
                        glue,
                        clear_map: false,
                    },
                    helpers,
                    refs,
                ))
            } else {
                Ok(vec![jsast::ret_void()])
            }
        }
        HashAuxOp::IterNext(family) => {
            let expected = match family {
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
                HashIterFamily::HostIter
                | HashIterFamily::HostIterMut
                | HashIterFamily::HostKeys => {
                    return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
                }
            };
            let (none_idx, some_idx, some_field) = option_layout(cx, expected)?;
            let m = jsast::id("$nm");
            let i = jsast::id("$ni");
            let mut stmts = vec![
                jsast::const_("$nm", jsast::member(e.clone(), "m")),
                jsast::const_(
                    "$ni",
                    emit_rt_call(
                        helpers,
                        ShimHelper::T1NextSlot,
                        vec![m.clone(), jsast::member(e.clone(), "i")],
                    ),
                ),
                jsast::if_(
                    jsast::binary(BinOp::Lt, i.clone(), jsast::num(0)),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::member(e.clone(), "i"),
                    jsast::binary(BinOp::Add, i.clone(), jsast::num(1)),
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Sub,
                    jsast::AssignTarget::member(e, "n"),
                    jsast::num(1),
                )),
            ];
            let payload = match family {
                HashIterFamily::MapIter | HashIterFamily::MapIterMut => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    let k_ref = tier1_key_ref(
                        cx,
                        m.clone(),
                        i.clone(),
                        validated.k_desc,
                        validated.k_kind,
                        layout,
                    )?;
                    let v_ref = tier1_val_ref(m, i, v_desc);
                    jsast::array(vec![k_ref, v_ref])
                }
                HashIterFamily::MapKeys | HashIterFamily::SetIter => {
                    tier1_key_ref(cx, m, i, validated.k_desc, validated.k_kind, layout)?
                }
                HashIterFamily::MapValues | HashIterFamily::MapValuesMut => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    tier1_val_ref(m, i, v_desc)
                }
                HashIterFamily::MapIntoIter => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    let owned_k =
                        tier1_key_owned(cx, m.clone(), i.clone(), validated.k_kind, layout)?;
                    let owned_v = tier1_val_owned(m, i, v_desc);
                    jsast::array(vec![owned_k, owned_v])
                }
                HashIterFamily::MapIntoKeys | HashIterFamily::SetIntoIter => {
                    tier1_key_owned(cx, m, i, validated.k_kind, layout)?
                }
                HashIterFamily::MapIntoValues => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    tier1_val_owned(m, i, v_desc)
                }
                HashIterFamily::HostIter
                | HashIterFamily::HostIterMut
                | HashIterFamily::HostKeys => unreachable!("rejected above"),
            };
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            Ok(stmts)
        }
    }
}
