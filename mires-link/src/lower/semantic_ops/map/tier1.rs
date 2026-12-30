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
    collection_ty_from_sig, validate_collection_desc_with_proofs, CloneValKind, KeyKind,
    ValidatedCollection,
};
use super::key_layout::{
    bind_receiver, check_usize_return, check_usize_ty, classify_clone_val,
    classify_from_iter_source, decode_part, emit_clone_val_expr,
    emit_decode_owned_key_for_validated, emit_key, entry_enum_layout,
    lookup_key_lowering_for_validated, none_expr, option_layout, owned_key_lowering_for_validated,
    size_hint_layout, some_expr, some_expr_for, unsigned_part, zst_ref_expr, ExpectedOptionPayload,
    FromIterElem, FromIterSource,
};
use super::{
    emit_rt_call, receiver, receiver_access, HashAuxOp, HashIterFamily, MapLowerConfig, MapOp,
    MapProofs, NativeCollectionKind, Tier1KeyHelpers as _, Tier1Layout, Tier1ValKind,
    TypedArrayKind, ValueClonePlan, HASH_MAX_ITEMS_32,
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
    validated: &ValidatedCollection<'_>,
    layout: Tier1Layout,
) -> Result<Expr, SemanticDecline> {
    if validated.newtype_wrapper_prop().is_some()
        || matches!(validated.k_kind, KeyKind::PackedIntTuple(_))
        || layout.key_is_bool
        || validated.k_desc.layout.size() != Some(4)
    {
        let raw = jsast::index(jsast::member(map_expr, "k"), slot_expr);
        let decoded = emit_decode_owned_key_for_validated(cx, raw, validated, layout.key_is_bool)
            .ok_or(SemanticDecline::WrongReturnType)?;
        if validated.k_outer_desc.js.is_indirect {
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
    validated: &ValidatedCollection<'_>,
    layout: Tier1Layout,
) -> Result<Expr, SemanticDecline> {
    let raw = jsast::index(jsast::member(map_expr, "k"), slot_expr);
    emit_decode_owned_key_for_validated(cx, raw, validated, layout.key_is_bool)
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
    stmts.push(jsast::const_(
        "$nmn",
        jsast::member(jsast::id("$nmc"), "length"),
    ));
    stmts.push(jsast::let_("$nmi", start_idx));
    if v_desc.layout.is_zst() {
        // ZST values have `m.v === null` (`Tier1ValKind::None`); never index `m.v`. Count live
        // slots, clear the map if requested, and invoke drop glue with a dangling aligned ZST ptr.
        stmts.push(jsast::let_("$nmk", jsast::num(0)));
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("$nmi"), jsast::id("$nmn")),
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Ge,
                        jsast::index(jsast::id("$nmc"), jsast::id("$nmi")),
                        jsast::num(128),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::AssignTarget::ident("$nmk"),
                        jsast::num(1),
                    ))],
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::ident("$nmi"),
                    jsast::num(1),
                )),
            ],
        ));
        if clear_map {
            stmts.push(jsast::expr_stmt(emit_rt_call(
                helpers,
                ShimHelper::T1Clear,
                vec![map_expr, jsast::boolean(layout.val.is_js_array())],
            )));
        }
        stmts.push(jsast::let_("$nmj", jsast::num(0)));
        let make_loop = || {
            jsast::while_(
                jsast::binary(BinOp::Lt, jsast::id("$nmj"), jsast::id("$nmk")),
                vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("$nmj"),
                        jsast::binary(BinOp::Add, jsast::id("$nmj"), jsast::num(1)),
                    ),
                    jsast::expr_stmt(jsast::call(
                        jsast::id(glue.as_str()),
                        vec![zst_ref_expr(v_desc)],
                    )),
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
        return stmts;
    }
    stmts.push(jsast::const_("$nmv", jsast::member(map_expr.clone(), "v")));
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
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single dispatch table covering all Tier-1 flat TypedArray collection operations"
)]
pub(super) fn emit_tier1_op(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    layout: Tier1Layout,
    validated: &ValidatedCollection<'_>,
    proofs: &MapProofs,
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
        MapOp::FromIter => {
            if !is_set || validated.newtype_wrapper_prop().is_some() {
                return Err(SemanticDecline::WrongArgumentType(0));
            }
            let (source, elem) = classify_from_iter_source(cx, validated.k_desc, validated.k_kind)?;
            if !matches!(elem, FromIterElem::Direct) {
                return Err(SemanticDecline::WrongArgumentType(0));
            }
            let mut stmts = Vec::new();
            let (buf_expr, len_expr) = match source {
                FromIterSource::Array { len: 0 } => {
                    return Ok(vec![jsast::ret(emit_rt_call(
                        helpers,
                        ShimHelper::T1New,
                        vec![k_code, v_code, jsast::num(0)],
                    ))]);
                }
                FromIterSource::Array { len } => (jsast::id("$native0"), jsast::num(len as f64)),
                FromIterSource::NativeVec => (
                    jsast::member(jsast::id("$native0"), "buf"),
                    jsast::member(jsast::id("$native0"), "len"),
                ),
            };
            stmts.push(jsast::const_("$nb", buf_expr));
            stmts.push(jsast::const_("$nl", len_expr));
            stmts.push(jsast::const_(
                "$nm",
                emit_rt_call(
                    helpers,
                    ShimHelper::T1New,
                    vec![k_code, v_code, jsast::id("$nl")],
                ),
            ));
            stmts.push(jsast::let_("$ni", jsast::num(0)));
            let k_elem = coerce_tier1_key(jsast::index(jsast::id("$nb"), jsast::id("$ni")), layout);
            stmts.push(jsast::while_(
                jsast::binary(BinOp::Lt, jsast::id("$ni"), jsast::id("$nl")),
                vec![
                    jsast::expr_stmt(emit_rt_call(
                        helpers,
                        layout.key.put_helper(),
                        vec![jsast::id("$nm"), k_elem, jsast::num(0)],
                    )),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("$ni"),
                        jsast::binary(BinOp::Add, jsast::id("$ni"), jsast::num(1)),
                    ),
                ],
            ));
            stmts.push(jsast::ret(jsast::id("$nm")));
            Ok(stmts)
        }
        MapOp::Clone => {
            if matches!(validated.k_kind, KeyKind::FieldlessEnum) {
                return Err(SemanticDecline::WrongArgumentType(0));
            }
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let (map_ty, _) = collection_ty_from_sig(cx, op)?;
            if cx.table.peeled(cx.sig.result) != cx.table.peeled(map_ty) {
                return Err(SemanticDecline::WrongReturnType);
            }
            if is_set {
                let mut stmts = Vec::new();
                let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(map_expr.clone(), "size"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret(emit_rt_call(
                        helpers,
                        ShimHelper::T1New,
                        vec![k_code.clone(), v_code.clone(), jsast::num(0)],
                    ))],
                ));
                stmts.push(jsast::ret(emit_rt_call(
                    helpers,
                    ShimHelper::T1Clone,
                    vec![map_expr, k_code, v_code],
                )));
                return Ok(stmts);
            }
            let Some((raw_v_ty, v_desc)) = validated.val else {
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
            let val_kind = classify_clone_val(cx, raw_v_ty, v_desc, clone_cfg, proofs)
                .ok_or(SemanticDecline::WrongArgumentType(0))?;
            if let (CloneValKind::Plan(ValueClonePlan::CallFn { .. }), Some(glue)) =
                (&val_kind, cx.element_glue)
            {
                // Throwing `V::clone` with non-trivial `V::drop` needs an unwind guard to drop
                // already-cloned slots before rethrowing.
                if layout.val != Tier1ValKind::JsArray {
                    return Err(SemanticDecline::WrongArgumentType(0));
                }
                refs.insert(glue.clone());
                let (clone_stmts, clone_expr) = emit_clone_val_expr(
                    &val_kind,
                    jsast::index(jsast::id("$ov"), jsast::id("$ci")),
                    false,
                    refs,
                );
                let mut stmts = vec![
                    jsast::const_("$om", recv),
                    jsast::if_(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(jsast::id("$om"), "size"),
                            jsast::num(0),
                        ),
                        vec![jsast::ret(emit_rt_call(
                            helpers,
                            ShimHelper::T1New,
                            vec![k_code, v_code, jsast::num(0)],
                        ))],
                    ),
                    jsast::const_(
                        "$oc",
                        jsast::method_call(jsast::member(jsast::id("$om"), "c"), "slice", vec![]),
                    ),
                    jsast::const_(
                        "$ok",
                        jsast::method_call(jsast::member(jsast::id("$om"), "k"), "slice", vec![]),
                    ),
                    jsast::const_("$ov", jsast::member(jsast::id("$om"), "v")),
                    jsast::const_("$len", jsast::member(jsast::id("$ov"), "length")),
                    jsast::const_(
                        "$nv",
                        jsast::new(jsast::id("Array"), vec![jsast::id("$len")]),
                    ),
                    jsast::let_("$ci", jsast::num(0)),
                ];
                let mut inner = clone_stmts;
                inner.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(jsast::id("$nv"), jsast::id("$ci")),
                    clone_expr,
                ));
                let clone_loop = jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("$ci"), jsast::id("$len")),
                    vec![
                        jsast::if_(
                            jsast::binary(
                                BinOp::Ge,
                                jsast::index(jsast::id("$oc"), jsast::id("$ci")),
                                jsast::num(128),
                            ),
                            inner,
                        ),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident("$ci"),
                            jsast::binary(BinOp::Add, jsast::id("$ci"), jsast::num(1)),
                        ),
                    ],
                );
                let make_drop_loop = || {
                    jsast::while_(
                        jsast::binary(BinOp::Lt, jsast::id("$di"), jsast::id("$ci")),
                        vec![
                            jsast::const_("$cur", jsast::id("$di")),
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("$di"),
                                jsast::binary(BinOp::Add, jsast::id("$di"), jsast::num(1)),
                            ),
                            jsast::if_(
                                jsast::binary(
                                    BinOp::Ge,
                                    jsast::index(jsast::id("$oc"), jsast::id("$cur")),
                                    jsast::num(128),
                                ),
                                vec![jsast::expr_stmt(jsast::call(
                                    jsast::id(glue.as_str()),
                                    vec![if v_desc.js.is_indirect {
                                        jsast::index(jsast::id("$nv"), jsast::id("$cur"))
                                    } else {
                                        ptr::slot(jsast::id("$nv"), jsast::id("$cur"))
                                    }],
                                ))],
                            ),
                        ],
                    )
                };
                stmts.push(Stmt::TryCatch {
                    body: vec![clone_loop],
                    binding: "$ce".to_owned(),
                    handler: vec![
                        jsast::let_("$di", jsast::num(0)),
                        Stmt::TryCatch {
                            body: vec![make_drop_loop()],
                            binding: "$ce2".to_owned(),
                            handler: vec![jsast::expr_stmt(emit_rt_call(
                                helpers,
                                ShimHelper::JsAbort,
                                vec![jsast::string("panic in a destructor during cleanup")],
                            ))],
                        },
                        jsast::throw(jsast::id("$ce")),
                    ],
                });
                stmts.push(jsast::ret(jsast::object_of(vec![
                    ("c", jsast::id("$oc")),
                    ("k", jsast::id("$ok")),
                    ("v", jsast::id("$nv")),
                    ("m", jsast::member(jsast::id("$om"), "m")),
                    ("size", jsast::member(jsast::id("$om"), "size")),
                    ("tomb", jsast::member(jsast::id("$om"), "tomb")),
                    ("s", jsast::member(jsast::id("$om"), "s")),
                ])));
                return Ok(stmts);
            }
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(map_expr.clone(), "size"),
                    jsast::num(0),
                ),
                vec![jsast::ret(emit_rt_call(
                    helpers,
                    ShimHelper::T1New,
                    vec![k_code.clone(), v_code.clone(), jsast::num(0)],
                ))],
            ));
            let args = match val_kind {
                CloneValKind::Zst | CloneValKind::DirectCopy => vec![map_expr, k_code, v_code],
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
                    vec![map_expr, k_code, v_code, clone_str]
                }
                CloneValKind::Plan(_) => {
                    if layout.val != Tier1ValKind::JsArray {
                        return Err(SemanticDecline::WrongArgumentType(0));
                    }
                    let (mut body, expr) =
                        emit_clone_val_expr(&val_kind, jsast::id("$nv"), false, refs);
                    let clone_fn = if body.is_empty() {
                        jsast::arrow(vec!["$nv".to_owned()], expr)
                    } else {
                        body.push(jsast::ret(expr));
                        jsast::arrow_block(vec!["$nv".to_owned()], body)
                    };
                    vec![map_expr, k_code, v_code, clone_fn]
                }
            };
            stmts.push(jsast::ret(emit_rt_call(helpers, ShimHelper::T1Clone, args)));
            Ok(stmts)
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
            let (setup, raw_k) =
                emit_key(&lookup_key_lowering_for_validated(cx, validated)?, helpers);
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
            let (setup, raw_k) =
                emit_key(&lookup_key_lowering_for_validated(cx, validated)?, helpers);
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
                    first: validated.k_sig_ty(cx.table),
                    second: v_desc.id,
                },
            )?;
            let (setup, raw_k) =
                emit_key(&lookup_key_lowering_for_validated(cx, validated)?, helpers);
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
            let k_ref = tier1_key_ref(cx, map_expr.clone(), jsast::id("$nms"), validated, layout)?;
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
            let (setup, raw_k) =
                emit_key(&owned_key_lowering_for_validated(cx, validated)?, helpers);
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
            let (setup, raw_k) =
                emit_key(&owned_key_lowering_for_validated(cx, validated)?, helpers);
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
            let (setup, raw_k) =
                emit_key(&lookup_key_lowering_for_validated(cx, validated)?, helpers);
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
                        first: validated.k_sig_ty(cx.table),
                        second: v_desc.id,
                    }
                } else {
                    ExpectedOptionPayload::Value(v_desc.id)
                },
            )?;
            let (setup, raw_k) =
                emit_key(&lookup_key_lowering_for_validated(cx, validated)?, helpers);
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
                let owned_k = tier1_key_owned(cx, map_expr, jsast::id("$nms"), validated, layout)?;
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
            let (setup, raw_k) =
                emit_key(&owned_key_lowering_for_validated(cx, validated)?, helpers);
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
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single dispatch covering all Tier-1 OccupiedEntry, VacantEntry, and Iterator methods"
)]
pub(super) fn emit_tier1_aux_op(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    aux_op: HashAuxOp,
    layout: Tier1Layout,
    committed_rcfree: &BTreeSet<TypeId>,
    proofs: &MapProofs,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let validated =
        validate_collection_desc_with_proofs(cx, kind, map_ty, committed_rcfree, proofs)?;
    let k_code = jsast::num(f64::from(layout.key.code()));
    let v_code = jsast::num(f64::from(layout.val.code()));
    let e = receiver();

    match aux_op {
        HashAuxOp::OccupiedKey => {
            let k_ref = tier1_key_ref(
                cx,
                jsast::member(e.clone(), "m"),
                jsast::member(e, "i"),
                &validated,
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
                let owned_k = tier1_key_owned(cx, m.clone(), i.clone(), &validated, layout)?;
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
            let decoded = emit_decode_owned_key_for_validated(
                cx,
                jsast::member(e, "k"),
                &validated,
                layout.key_is_bool,
            )
            .ok_or(SemanticDecline::WrongReturnType)?;
            let k_ref = if validated.k_outer_desc.js.is_indirect {
                decoded
            } else {
                ptr::slot(jsast::array(vec![decoded]), jsast::num(0))
            };
            Ok(vec![jsast::ret(k_ref)])
        }
        HashAuxOp::VacantIntoKey => {
            let decoded = emit_decode_owned_key_for_validated(
                cx,
                jsast::member(e, "k"),
                &validated,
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
                HashIterFamily::MapIntoIter
                    | HashIterFamily::MapIntoValues
                    | HashIterFamily::MapIntoKeys
            ) && !validated.trivially_nonthrowing_drop
            {
                let Some((_, v_desc)) = validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                let glue = cx
                    .element_glue
                    .ok_or(SemanticDecline::ElementDropRequired)?;
                let mut stmts = vec![jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(e.clone(), "n"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret_void()],
                )];
                stmts.extend(emit_tier1_drop_loop(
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
                ));
                Ok(stmts)
            } else {
                Ok(vec![jsast::ret_void()])
            }
        }
        HashAuxOp::IterNext(family) => {
            let k_sig_ty = validated.k_sig_ty(cx.table);
            let expected = match family {
                HashIterFamily::MapIter => {
                    let Some((_, v_desc)) = validated.val else {
                        return Err(SemanticDecline::UnknownElementLayout);
                    };
                    ExpectedOptionPayload::RefPair {
                        first: k_sig_ty,
                        second: v_desc.id,
                    }
                }
                HashIterFamily::MapIterMut => {
                    let Some((_, v_desc)) = validated.val else {
                        return Err(SemanticDecline::UnknownElementLayout);
                    };
                    ExpectedOptionPayload::RefMutPair {
                        first: k_sig_ty,
                        second: v_desc.id,
                    }
                }
                HashIterFamily::MapKeys | HashIterFamily::SetIter => ExpectedOptionPayload::Ref {
                    pointee: k_sig_ty,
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
                        first: k_sig_ty,
                        second: v_desc.id,
                    }
                }
                HashIterFamily::MapIntoKeys | HashIterFamily::SetIntoIter => {
                    ExpectedOptionPayload::Value(k_sig_ty)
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
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(e.clone(), "n"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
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
                    let k_ref = tier1_key_ref(cx, m.clone(), i.clone(), &validated, layout)?;
                    let v_ref = tier1_val_ref(m, i, v_desc);
                    jsast::array(vec![k_ref, v_ref])
                }
                HashIterFamily::MapKeys | HashIterFamily::SetIter => {
                    tier1_key_ref(cx, m, i, &validated, layout)?
                }
                HashIterFamily::MapValues | HashIterFamily::MapValuesMut => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    tier1_val_ref(m, i, v_desc)
                }
                HashIterFamily::MapIntoIter => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    let owned_k = tier1_key_owned(cx, m.clone(), i.clone(), &validated, layout)?;
                    let owned_v = tier1_val_owned(m, i, v_desc);
                    jsast::array(vec![owned_k, owned_v])
                }
                HashIterFamily::MapIntoKeys => {
                    let owned_k = tier1_key_owned(cx, m.clone(), i.clone(), &validated, layout)?;
                    if !validated.trivially_nonthrowing_drop {
                        let Some((_, v_desc)) = validated.val else {
                            return Err(SemanticDecline::UnknownElementLayout);
                        };
                        let glue = cx
                            .element_glue
                            .ok_or(SemanticDecline::ElementDropRequired)?;
                        refs.insert(glue.clone());
                        stmts.push(jsast::const_("$nk", owned_k));
                        let drop_arg = if v_desc.layout.is_zst() {
                            zst_ref_expr(v_desc)
                        } else {
                            stmts.push(jsast::const_(
                                "$nv",
                                jsast::index(jsast::member(m.clone(), "v"), i.clone()),
                            ));
                            if layout.val.is_js_array() {
                                stmts.push(jsast::assign_stmt(
                                    jsast::AssignTarget::index(jsast::member(m, "v"), i),
                                    jsast::undefined(),
                                ));
                            }
                            if v_desc.js.is_indirect {
                                jsast::id("$nv")
                            } else {
                                ptr::slot(jsast::array(vec![jsast::id("$nv")]), jsast::num(0))
                            }
                        };
                        stmts.push(jsast::expr_stmt(jsast::call(
                            jsast::id(glue.as_str()),
                            vec![drop_arg],
                        )));
                        jsast::id("$nk")
                    } else {
                        owned_k
                    }
                }
                HashIterFamily::SetIntoIter => tier1_key_owned(cx, m, i, &validated, layout)?,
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

// ---------------------------------------------------------------------------
// Tier-1 Split `(lo, hi)` `Uint32Array`x2 for `u64`/`i64` keys (ZERO BigUint64Array)
// ---------------------------------------------------------------------------

fn ta_ctor_name(ta: TypedArrayKind) -> &'static str {
    match ta {
        TypedArrayKind::U8 => "Uint8Array",
        TypedArrayKind::I8 => "Int8Array",
        TypedArrayKind::U16 => "Uint16Array",
        TypedArrayKind::I16 => "Int16Array",
        TypedArrayKind::U32 => "Uint32Array",
        TypedArrayKind::I32 => "Int32Array",
        TypedArrayKind::F32 => "Float32Array",
        TypedArrayKind::F64 => "Float64Array",
    }
}

fn emit_val_array_new(val: Tier1ValKind, cap: Expr) -> Expr {
    match val {
        Tier1ValKind::None => jsast::null(),
        Tier1ValKind::JsArray => jsast::new(jsast::id("Array"), vec![cap]),
        Tier1ValKind::Typed(ta) => jsast::new(jsast::id(ta_ctor_name(ta)), vec![cap]),
    }
}

fn emit_val_array_clone(val: Tier1ValKind, src_v: Expr) -> Expr {
    match val {
        Tier1ValKind::None => jsast::null(),
        Tier1ValKind::JsArray => jsast::method_call(src_v, "slice", vec![]),
        Tier1ValKind::Typed(ta) => jsast::new(jsast::id(ta_ctor_name(ta)), vec![src_v]),
    }
}

fn emit_i64_table_object(val: Tier1ValKind, cap: Expr) -> Expr {
    jsast::object_of(vec![
        ("c", jsast::new(jsast::id("Uint8Array"), vec![cap.clone()])),
        (
            "kl",
            jsast::new(jsast::id("Uint32Array"), vec![cap.clone()]),
        ),
        (
            "kh",
            jsast::new(jsast::id("Uint32Array"), vec![cap.clone()]),
        ),
        ("v", emit_val_array_new(val, cap.clone())),
        ("m", jsast::binary(BinOp::Sub, cap, jsast::num(1))),
        ("size", jsast::num(0)),
        ("tomb", jsast::num(0)),
        ("s", jsast::num(0x9e37_79b1u32 as f64)),
    ])
}

/// Splits a 64-bit key into two unsigned 32-bit halves (`$lo`, `$hi`):
/// - for `KeyKind::IntPair64(spec)` (`(u32, u32)`, `(i32, i32)`, `(usize, usize)`, etc.): pure
///   32-bit element extraction with ZERO `BigInt` and ZERO f64 precision loss;
/// - for `u64`/`i64`: ES2018-safe `BigInt.asUintN(32, key)` / `BigInt.asUintN(32, key >> 32n)`.
fn emit_i64_split_key_for(
    key_expr: Expr,
    validated: &ValidatedCollection<'_>,
    stmts: &mut Vec<Stmt>,
) {
    stmts.push(jsast::const_("$nmk", key_expr));
    let k = jsast::id("$nmk");
    if let KeyKind::IntPair64(spec) = validated.k_kind {
        stmts.push(jsast::const_(
            "$lo",
            unsigned_part(
                jsast::index(k.clone(), jsast::num(0)),
                spec.a.bits,
                spec.a.is_bool(),
            ),
        ));
        stmts.push(jsast::const_(
            "$hi",
            unsigned_part(
                jsast::index(k, jsast::num(1)),
                spec.b.bits,
                spec.b.is_bool(),
            ),
        ));
        return;
    }
    let lo_bi = jsast::method_call(
        jsast::id("BigInt"),
        "asUintN",
        vec![jsast::num(32), k.clone()],
    );
    let hi_bi = jsast::method_call(
        jsast::id("BigInt"),
        "asUintN",
        vec![
            jsast::num(32),
            jsast::binary(BinOp::Shr, k, Expr::BigInt("32".to_owned())),
        ],
    );
    stmts.push(jsast::const_(
        "$lo",
        jsast::binary(
            BinOp::UShr,
            jsast::call(jsast::id("Number"), vec![lo_bi]),
            jsast::num(0),
        ),
    ));
    stmts.push(jsast::const_(
        "$hi",
        jsast::binary(
            BinOp::UShr,
            jsast::call(jsast::id("Number"), vec![hi_bi]),
            jsast::num(0),
        ),
    ));
}

/// Emits pure 32-bit `Math.imul` hash (`$h`) and 7-bit control tag (`$tg = 128 | ($h >>> 25)`).
fn emit_i64_hash_and_tag(
    lo: Expr,
    hi: Expr,
    seed: Expr,
    h_name: &str,
    tg_name: Option<&str>,
) -> Vec<Stmt> {
    let part_lo = jsast::method_call(
        jsast::id("Math"),
        "imul",
        vec![
            jsast::binary(
                BinOp::UShr,
                jsast::binary(BinOp::BitXor, lo, seed),
                jsast::num(0),
            ),
            jsast::num(0x9e37_79b1u32 as f64),
        ],
    );
    let part_hi = jsast::method_call(
        jsast::id("Math"),
        "imul",
        vec![
            jsast::binary(
                BinOp::UShr,
                jsast::binary(BinOp::BitXor, hi, jsast::num(0x85eb_ca6bu32 as f64)),
                jsast::num(0),
            ),
            jsast::num(0xc2b2_ae35u32 as f64),
        ],
    );
    let h = jsast::id(h_name);
    let mut stmts = vec![
        jsast::let_(
            h_name,
            jsast::binary(
                BinOp::UShr,
                jsast::binary(BinOp::BitXor, part_lo, part_hi),
                jsast::num(0),
            ),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(h_name),
            jsast::binary(
                BinOp::UShr,
                jsast::method_call(
                    jsast::id("Math"),
                    "imul",
                    vec![
                        jsast::binary(
                            BinOp::BitXor,
                            h.clone(),
                            jsast::binary(BinOp::UShr, h.clone(), jsast::num(16)),
                        ),
                        jsast::num(0x85eb_ca6bu32 as f64),
                    ],
                ),
                jsast::num(0),
            ),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(h_name),
            jsast::binary(
                BinOp::UShr,
                jsast::binary(
                    BinOp::BitXor,
                    h.clone(),
                    jsast::binary(BinOp::UShr, h.clone(), jsast::num(13)),
                ),
                jsast::num(0),
            ),
        ),
    ];
    if let Some(tg) = tg_name {
        stmts.push(jsast::const_(
            tg,
            jsast::binary(
                BinOp::BitOr,
                jsast::num(128),
                jsast::binary(BinOp::UShr, h, jsast::num(25)),
            ),
        ));
    }
    stmts
}

fn emit_i64_reconstruct_key(
    map_expr: Expr,
    slot_expr: Expr,
    signed: bool,
    validated: &ValidatedCollection<'_>,
) -> Expr {
    if let KeyKind::IntPair64(spec) = validated.k_kind {
        let a = decode_part(
            jsast::index(jsast::member(map_expr.clone(), "kl"), slot_expr.clone()),
            spec.a.bits,
            spec.a.is_signed(),
            spec.a.is_bool(),
        );
        let b = decode_part(
            jsast::index(jsast::member(map_expr, "kh"), slot_expr),
            spec.b.bits,
            spec.b.is_signed(),
            spec.b.is_bool(),
        );
        let tuple = jsast::array(vec![a, b]);
        return if let Some(prop) = validated.newtype_wrapper_prop() {
            jsast::object_of(vec![(prop, tuple)])
        } else {
            tuple
        };
    }
    let hi_bi = jsast::call(
        jsast::id("BigInt"),
        vec![jsast::index(
            jsast::member(map_expr.clone(), "kh"),
            slot_expr.clone(),
        )],
    );
    let lo_bi = jsast::call(
        jsast::id("BigInt"),
        vec![jsast::index(jsast::member(map_expr, "kl"), slot_expr)],
    );
    let combined = jsast::binary(
        BinOp::BitOr,
        jsast::binary(BinOp::Shl, hi_bi, Expr::BigInt("32".to_owned())),
        lo_bi,
    );
    let decoded = if signed {
        jsast::method_call(
            jsast::id("BigInt"),
            "asIntN",
            vec![jsast::num(64), combined],
        )
    } else {
        combined
    };
    if let Some(prop) = validated.newtype_wrapper_prop() {
        jsast::object_of(vec![(prop, decoded)])
    } else {
        decoded
    }
}

fn emit_i64_key_ref(
    map_expr: Expr,
    slot_expr: Expr,
    signed: bool,
    validated: &ValidatedCollection<'_>,
) -> Expr {
    let owned = emit_i64_reconstruct_key(map_expr, slot_expr, signed, validated);
    if validated.k_outer_desc.js.is_indirect {
        owned
    } else {
        ptr::slot(jsast::array(vec![owned]), jsast::num(0))
    }
}

/// Emits linear probe finding `($lo, $hi)` with tag `$tg` in `map_expr`, binding slot index `$nms` (`-1` on miss).
fn emit_i64_find(map_expr: Expr, stmts: &mut Vec<Stmt>) {
    stmts.extend(emit_i64_hash_and_tag(
        jsast::id("$lo"),
        jsast::id("$hi"),
        jsast::member(map_expr.clone(), "s"),
        "$h",
        Some("$tg"),
    ));
    stmts.push(jsast::const_("$c", jsast::member(map_expr.clone(), "c")));
    stmts.push(jsast::const_("$kl", jsast::member(map_expr.clone(), "kl")));
    stmts.push(jsast::const_("$kh", jsast::member(map_expr.clone(), "kh")));
    stmts.push(jsast::const_("$mk", jsast::member(map_expr, "m")));
    stmts.push(jsast::let_(
        "$i",
        jsast::binary(BinOp::BitAnd, jsast::id("$h"), jsast::id("$mk")),
    ));
    stmts.push(jsast::let_("$nms", jsast::num(-1)));
    let b = jsast::id("$b");
    let i = jsast::id("$i");
    stmts.push(jsast::while_(
        jsast::boolean(true),
        vec![
            jsast::const_("$b", jsast::index(jsast::id("$c"), i.clone())),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, b.clone(), jsast::num(0)),
                vec![Stmt::Break(None)],
            ),
            jsast::if_(
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictEq, b, jsast::id("$tg")),
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::index(jsast::id("$kl"), i.clone()),
                            jsast::id("$lo"),
                        ),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::index(jsast::id("$kh"), i.clone()),
                            jsast::id("$hi"),
                        ),
                    ),
                ),
                vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident("$nms"), i.clone()),
                    Stmt::Break(None),
                ],
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("$i"),
                jsast::binary(
                    BinOp::BitAnd,
                    jsast::binary(BinOp::Add, i, jsast::num(1)),
                    jsast::id("$mk"),
                ),
            ),
        ],
    ));
}

/// Emits rehash of `map_expr` into capacity `$ncap` (must be power of two >= 8).
fn emit_i64_rehash_to(map_expr: Expr, val: Tier1ValKind, ncap_expr: Expr) -> Vec<Stmt> {
    let mut body = vec![
        jsast::const_("$oc", jsast::member(map_expr.clone(), "c")),
        jsast::const_("$okl", jsast::member(map_expr.clone(), "kl")),
        jsast::const_("$okh", jsast::member(map_expr.clone(), "kh")),
        jsast::const_("$ov", jsast::member(map_expr.clone(), "v")),
        jsast::const_("$ncap", ncap_expr),
        jsast::const_(
            "$nc",
            jsast::new(jsast::id("Uint8Array"), vec![jsast::id("$ncap")]),
        ),
        jsast::const_(
            "$nkl",
            jsast::new(jsast::id("Uint32Array"), vec![jsast::id("$ncap")]),
        ),
        jsast::const_(
            "$nkh",
            jsast::new(jsast::id("Uint32Array"), vec![jsast::id("$ncap")]),
        ),
        jsast::const_("$nv", emit_val_array_new(val, jsast::id("$ncap"))),
        jsast::const_(
            "$nmask",
            jsast::binary(BinOp::Sub, jsast::id("$ncap"), jsast::num(1)),
        ),
        jsast::const_("$os", jsast::member(map_expr.clone(), "s")),
        jsast::let_("$rj", jsast::num(0)),
    ];
    let mut inner_body = vec![
        jsast::const_("$rlo", jsast::index(jsast::id("$okl"), jsast::id("$rj"))),
        jsast::const_("$rhi", jsast::index(jsast::id("$okh"), jsast::id("$rj"))),
    ];
    inner_body.extend(emit_i64_hash_and_tag(
        jsast::id("$rlo"),
        jsast::id("$rhi"),
        jsast::id("$os"),
        "$rh",
        None,
    ));
    inner_body.push(jsast::let_(
        "$ri",
        jsast::binary(BinOp::BitAnd, jsast::id("$rh"), jsast::id("$nmask")),
    ));
    inner_body.push(jsast::while_(
        jsast::binary(
            BinOp::StrictNe,
            jsast::index(jsast::id("$nc"), jsast::id("$ri")),
            jsast::num(0),
        ),
        vec![jsast::assign_stmt(
            jsast::AssignTarget::ident("$ri"),
            jsast::binary(
                BinOp::BitAnd,
                jsast::binary(BinOp::Add, jsast::id("$ri"), jsast::num(1)),
                jsast::id("$nmask"),
            ),
        )],
    ));
    inner_body.push(jsast::assign_stmt(
        jsast::AssignTarget::index(jsast::id("$nc"), jsast::id("$ri")),
        jsast::index(jsast::id("$oc"), jsast::id("$rj")),
    ));
    inner_body.push(jsast::assign_stmt(
        jsast::AssignTarget::index(jsast::id("$nkl"), jsast::id("$ri")),
        jsast::id("$rlo"),
    ));
    inner_body.push(jsast::assign_stmt(
        jsast::AssignTarget::index(jsast::id("$nkh"), jsast::id("$ri")),
        jsast::id("$rhi"),
    ));
    if !matches!(val, Tier1ValKind::None) {
        inner_body.push(jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id("$nv"), jsast::id("$ri")),
            jsast::index(jsast::id("$ov"), jsast::id("$rj")),
        ));
    }
    body.push(jsast::while_(
        jsast::binary(
            BinOp::Lt,
            jsast::id("$rj"),
            jsast::member(jsast::id("$oc"), "length"),
        ),
        vec![
            jsast::if_(
                jsast::binary(
                    BinOp::Ge,
                    jsast::index(jsast::id("$oc"), jsast::id("$rj")),
                    jsast::num(128),
                ),
                inner_body,
            ),
            jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::AssignTarget::ident("$rj"),
                jsast::num(1),
            )),
        ],
    ));
    body.push(jsast::assign_stmt(
        jsast::AssignTarget::member(map_expr.clone(), "c"),
        jsast::id("$nc"),
    ));
    body.push(jsast::assign_stmt(
        jsast::AssignTarget::member(map_expr.clone(), "kl"),
        jsast::id("$nkl"),
    ));
    body.push(jsast::assign_stmt(
        jsast::AssignTarget::member(map_expr.clone(), "kh"),
        jsast::id("$nkh"),
    ));
    body.push(jsast::assign_stmt(
        jsast::AssignTarget::member(map_expr.clone(), "v"),
        jsast::id("$nv"),
    ));
    body.push(jsast::assign_stmt(
        jsast::AssignTarget::member(map_expr.clone(), "m"),
        jsast::id("$nmask"),
    ));
    body.push(jsast::assign_stmt(
        jsast::AssignTarget::member(map_expr, "tomb"),
        jsast::num(0),
    ));
    body
}

/// Emits grow-if-needed + probe/insert of `($lo, $hi)`, binding `$nms` (`>= 0` if hit, `~slot` if newly inserted).
fn emit_i64_put(map_expr: Expr, val: Tier1ValKind, stmts: &mut Vec<Stmt>) {
    let need_grow = jsast::binary(
        BinOp::Gt,
        jsast::binary(
            BinOp::Mul,
            jsast::binary(
                BinOp::Add,
                jsast::binary(
                    BinOp::Add,
                    jsast::member(map_expr.clone(), "size"),
                    jsast::member(map_expr.clone(), "tomb"),
                ),
                jsast::num(1),
            ),
            jsast::num(4),
        ),
        jsast::binary(
            BinOp::Mul,
            jsast::member(jsast::member(map_expr.clone(), "c"), "length"),
            jsast::num(3),
        ),
    );
    let next_cap = jsast::cond(
        jsast::binary(
            BinOp::Ge,
            jsast::binary(
                BinOp::Mul,
                jsast::binary(
                    BinOp::Add,
                    jsast::member(map_expr.clone(), "size"),
                    jsast::num(1),
                ),
                jsast::num(2),
            ),
            jsast::member(jsast::member(map_expr.clone(), "c"), "length"),
        ),
        jsast::binary(
            BinOp::Mul,
            jsast::member(jsast::member(map_expr.clone(), "c"), "length"),
            jsast::num(2),
        ),
        jsast::member(jsast::member(map_expr.clone(), "c"), "length"),
    );
    stmts.push(jsast::if_(
        need_grow,
        emit_i64_rehash_to(map_expr.clone(), val, next_cap),
    ));
    stmts.extend(emit_i64_hash_and_tag(
        jsast::id("$lo"),
        jsast::id("$hi"),
        jsast::member(map_expr.clone(), "s"),
        "$h",
        Some("$tg"),
    ));
    stmts.push(jsast::const_("$c", jsast::member(map_expr.clone(), "c")));
    stmts.push(jsast::const_("$kl", jsast::member(map_expr.clone(), "kl")));
    stmts.push(jsast::const_("$kh", jsast::member(map_expr.clone(), "kh")));
    stmts.push(jsast::const_("$mk", jsast::member(map_expr.clone(), "m")));
    stmts.push(jsast::let_(
        "$i",
        jsast::binary(BinOp::BitAnd, jsast::id("$h"), jsast::id("$mk")),
    ));
    stmts.push(jsast::let_("$ft", jsast::num(-1)));
    stmts.push(jsast::let_("$nms", jsast::num(0)));
    let b = jsast::id("$b");
    let i = jsast::id("$i");
    let ft = jsast::id("$ft");
    let target_slot = jsast::cond(
        jsast::binary(BinOp::Ge, ft.clone(), jsast::num(0)),
        ft.clone(),
        i.clone(),
    );
    stmts.push(jsast::while_(
        jsast::boolean(true),
        vec![
            jsast::const_("$b", jsast::index(jsast::id("$c"), i.clone())),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, b.clone(), jsast::num(0)),
                vec![
                    jsast::const_("$ts", target_slot),
                    jsast::if_(
                        jsast::binary(BinOp::Ge, ft.clone(), jsast::num(0)),
                        vec![jsast::expr_stmt(jsast::compound_assign(
                            CompoundOp::Sub,
                            jsast::AssignTarget::member(map_expr.clone(), "tomb"),
                            jsast::num(1),
                        ))],
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(jsast::id("$c"), jsast::id("$ts")),
                        jsast::id("$tg"),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(jsast::id("$kl"), jsast::id("$ts")),
                        jsast::id("$lo"),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(jsast::id("$kh"), jsast::id("$ts")),
                        jsast::id("$hi"),
                    ),
                    jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::AssignTarget::member(map_expr, "size"),
                        jsast::num(1),
                    )),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("$nms"),
                        jsast::unary(jsast::UnOp::BitNot, jsast::id("$ts")),
                    ),
                    Stmt::Break(None),
                ],
            ),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, b.clone(), jsast::num(1)),
                vec![jsast::if_(
                    jsast::binary(BinOp::Lt, ft, jsast::num(0)),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("$ft"),
                        i.clone(),
                    )],
                )],
            ),
            jsast::if_(
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictEq, b, jsast::id("$tg")),
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::index(jsast::id("$kl"), i.clone()),
                            jsast::id("$lo"),
                        ),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::index(jsast::id("$kh"), i.clone()),
                            jsast::id("$hi"),
                        ),
                    ),
                ),
                vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident("$nms"), i.clone()),
                    Stmt::Break(None),
                ],
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("$i"),
                jsast::binary(
                    BinOp::BitAnd,
                    jsast::binary(BinOp::Add, i, jsast::num(1)),
                    jsast::id("$mk"),
                ),
            ),
        ],
    ));
}

fn emit_i64_clear_stmts(map_expr: Expr, val: Tier1ValKind) -> Vec<Stmt> {
    let mut stmts = vec![
        jsast::expr_stmt(jsast::method_call(
            jsast::member(map_expr.clone(), "c"),
            "fill",
            vec![jsast::num(0)],
        )),
        jsast::assign_stmt(
            jsast::AssignTarget::member(map_expr.clone(), "size"),
            jsast::num(0),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::member(map_expr.clone(), "tomb"),
            jsast::num(0),
        ),
    ];
    if val.is_js_array() {
        stmts.push(jsast::expr_stmt(jsast::method_call(
            jsast::member(map_expr, "v"),
            "fill",
            vec![jsast::undefined()],
        )));
    }
    stmts
}

#[expect(
    clippy::too_many_arguments,
    reason = "drop-loop emission takes receiver, value descriptor, drop glue, and output sets"
)]
fn emit_i64_drop_loop(
    recv: Expr,
    recv_is_ident: bool,
    start_idx: Expr,
    val: Tier1ValKind,
    v_desc: &TypeDescriptor,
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
    stmts.push(jsast::const_("$nmc", jsast::member(map_expr.clone(), "c")));
    stmts.push(jsast::const_(
        "$nmn",
        jsast::member(jsast::id("$nmc"), "length"),
    ));
    stmts.push(jsast::let_("$nmi", start_idx));
    if v_desc.layout.is_zst() {
        stmts.push(jsast::let_("$nmk", jsast::num(0)));
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("$nmi"), jsast::id("$nmn")),
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Ge,
                        jsast::index(jsast::id("$nmc"), jsast::id("$nmi")),
                        jsast::num(128),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::AssignTarget::ident("$nmk"),
                        jsast::num(1),
                    ))],
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::ident("$nmi"),
                    jsast::num(1),
                )),
            ],
        ));
        if clear_map {
            stmts.extend(emit_i64_clear_stmts(map_expr, val));
        }
        stmts.push(jsast::let_("$nmj", jsast::num(0)));
        let make_loop = || {
            jsast::while_(
                jsast::binary(BinOp::Lt, jsast::id("$nmj"), jsast::id("$nmk")),
                vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("$nmj"),
                        jsast::binary(BinOp::Add, jsast::id("$nmj"), jsast::num(1)),
                    ),
                    jsast::expr_stmt(jsast::call(
                        jsast::id(glue.as_str()),
                        vec![zst_ref_expr(v_desc)],
                    )),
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
        return stmts;
    }
    stmts.push(jsast::const_("$nmv", jsast::member(map_expr.clone(), "v")));
    stmts.push(jsast::const_("$nma", jsast::array(vec![])));
    stmts.push(jsast::while_(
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
    ));
    if clear_map {
        stmts.extend(emit_i64_clear_stmts(map_expr, val));
    }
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
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single dispatch table covering all split-(lo, hi) u64/i64 Tier-1 collection ops"
)]
pub(super) fn emit_tier1_i64_op(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    val: Tier1ValKind,
    signed: bool,
    validated: &ValidatedCollection<'_>,
    proofs: &MapProofs,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let is_set = kind == NativeCollectionKind::StdHashSet;

    match op {
        MapOp::New | MapOp::WithHasher => {
            Ok(vec![jsast::ret(emit_i64_table_object(val, jsast::num(8)))])
        }
        MapOp::FromIter => Err(SemanticDecline::WrongArgumentType(0)),
        MapOp::WithCapacity | MapOp::WithCapacityAndHasher => {
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(0))?)?;
            let mut stmts = vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::id("$native0"),
                        jsast::num(HASH_MAX_ITEMS_32),
                    ),
                    vec![jsast::expr_stmt(emit_rt_call(
                        helpers,
                        ShimHelper::CapOverflow,
                        vec![],
                    ))],
                ),
                jsast::let_("$cap", jsast::num(8)),
                jsast::const_(
                    "$need",
                    jsast::binary(
                        BinOp::Add,
                        jsast::method_call(
                            jsast::id("Math"),
                            "ceil",
                            vec![jsast::binary(
                                BinOp::Div,
                                jsast::binary(BinOp::Mul, jsast::id("$native0"), jsast::num(4)),
                                jsast::num(3),
                            )],
                        ),
                        jsast::num(1),
                    ),
                ),
                jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("$cap"), jsast::id("$need")),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("$cap"),
                        jsast::binary(BinOp::Mul, jsast::id("$cap"), jsast::num(2)),
                    )],
                ),
            ];
            stmts.push(jsast::ret(emit_i64_table_object(val, jsast::id("$cap"))));
            Ok(stmts)
        }
        MapOp::Clone => {
            if matches!(validated.k_kind, KeyKind::FieldlessEnum) {
                return Err(SemanticDecline::WrongArgumentType(0));
            }
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let (map_ty, _) = collection_ty_from_sig(cx, op)?;
            if cx.table.peeled(cx.sig.result) != cx.table.peeled(map_ty) {
                return Err(SemanticDecline::WrongReturnType);
            }
            let mut stmts = Vec::new();
            let m = bind_receiver(recv, recv_is_ident, &mut stmts);
            let cloned_v = if is_set {
                jsast::null()
            } else {
                let Some((raw_v_ty, v_desc)) = validated.val else {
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
                let val_kind = classify_clone_val(cx, raw_v_ty, v_desc, clone_cfg, proofs)
                    .ok_or(SemanticDecline::WrongArgumentType(0))?;
                match val_kind {
                    CloneValKind::Zst | CloneValKind::DirectCopy => {
                        emit_val_array_clone(val, jsast::member(m.clone(), "v"))
                    }
                    CloneValKind::Plan(_) if val != Tier1ValKind::JsArray => {
                        return Err(SemanticDecline::WrongArgumentType(0));
                    }
                    CloneValKind::Plan(ValueClonePlan::CallFn { .. })
                        if cx.element_glue.is_some() =>
                    {
                        return Err(SemanticDecline::WrongArgumentType(0));
                    }
                    CloneValKind::Plan(_) => {
                        stmts.push(jsast::const_("$oc", jsast::member(m.clone(), "c")));
                        stmts.push(jsast::const_("$ov", jsast::member(m.clone(), "v")));
                        stmts.push(jsast::const_(
                            "$nv",
                            jsast::new(
                                jsast::id("Array"),
                                vec![jsast::member(jsast::id("$oc"), "length")],
                            ),
                        ));
                        stmts.push(jsast::let_("$ci", jsast::num(0)));
                        let (mut inner, cloned) = emit_clone_val_expr(
                            &val_kind,
                            jsast::index(jsast::id("$ov"), jsast::id("$ci")),
                            false,
                            refs,
                        );
                        inner.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(jsast::id("$nv"), jsast::id("$ci")),
                            cloned,
                        ));
                        stmts.push(jsast::while_(
                            jsast::binary(
                                BinOp::Lt,
                                jsast::id("$ci"),
                                jsast::member(jsast::id("$oc"), "length"),
                            ),
                            vec![
                                jsast::if_(
                                    jsast::binary(
                                        BinOp::Ge,
                                        jsast::index(jsast::id("$oc"), jsast::id("$ci")),
                                        jsast::num(128),
                                    ),
                                    inner,
                                ),
                                jsast::assign_stmt(
                                    jsast::AssignTarget::ident("$ci"),
                                    jsast::binary(BinOp::Add, jsast::id("$ci"), jsast::num(1)),
                                ),
                            ],
                        ));
                        jsast::id("$nv")
                    }
                    CloneValKind::NativeString => {
                        stmts.push(jsast::const_("$oc", jsast::member(m.clone(), "c")));
                        stmts.push(jsast::const_("$ov", jsast::member(m.clone(), "v")));
                        stmts.push(jsast::const_(
                            "$nv",
                            jsast::new(
                                jsast::id("Array"),
                                vec![jsast::member(jsast::id("$oc"), "length")],
                            ),
                        ));
                        stmts.push(jsast::let_("$ci", jsast::num(0)));
                        stmts.push(jsast::while_(
                            jsast::binary(
                                BinOp::Lt,
                                jsast::id("$ci"),
                                jsast::member(jsast::id("$oc"), "length"),
                            ),
                            vec![
                                jsast::if_(
                                    jsast::binary(
                                        BinOp::Ge,
                                        jsast::index(jsast::id("$oc"), jsast::id("$ci")),
                                        jsast::num(128),
                                    ),
                                    vec![
                                        jsast::const_(
                                            "$sv",
                                            jsast::member(
                                                jsast::index(jsast::id("$ov"), jsast::id("$ci")),
                                                "s",
                                            ),
                                        ),
                                        jsast::assign_stmt(
                                            jsast::AssignTarget::index(
                                                jsast::id("$nv"),
                                                jsast::id("$ci"),
                                            ),
                                            jsast::object_of(vec![
                                                ("s", jsast::id("$sv")),
                                                ("cap", jsast::member(jsast::id("$sv"), "length")),
                                            ]),
                                        ),
                                    ],
                                ),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    jsast::AssignTarget::ident("$ci"),
                                    jsast::num(1),
                                )),
                            ],
                        ));
                        jsast::id("$nv")
                    }
                }
            };
            stmts.push(jsast::ret(jsast::object_of(vec![
                (
                    "c",
                    jsast::new(jsast::id("Uint8Array"), vec![jsast::member(m.clone(), "c")]),
                ),
                (
                    "kl",
                    jsast::new(
                        jsast::id("Uint32Array"),
                        vec![jsast::member(m.clone(), "kl")],
                    ),
                ),
                (
                    "kh",
                    jsast::new(
                        jsast::id("Uint32Array"),
                        vec![jsast::member(m.clone(), "kh")],
                    ),
                ),
                ("v", cloned_v),
                ("m", jsast::member(m.clone(), "m")),
                ("size", jsast::member(m.clone(), "size")),
                ("tomb", jsast::member(m.clone(), "tomb")),
                ("s", jsast::member(m, "s")),
            ])));
            Ok(stmts)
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
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            stmts.push(jsast::const_(
                "$tot",
                jsast::binary(
                    BinOp::Add,
                    jsast::member(map_expr.clone(), "size"),
                    jsast::id("$native1"),
                ),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::Gt, jsast::id("$tot"), jsast::num(HASH_MAX_ITEMS_32)),
                vec![jsast::expr_stmt(emit_rt_call(
                    helpers,
                    ShimHelper::CapOverflow,
                    vec![],
                ))],
            ));
            stmts.push(jsast::const_(
                "$need",
                jsast::binary(
                    BinOp::Add,
                    jsast::method_call(
                        jsast::id("Math"),
                        "ceil",
                        vec![jsast::binary(
                            BinOp::Div,
                            jsast::binary(BinOp::Mul, jsast::id("$tot"), jsast::num(4)),
                            jsast::num(3),
                        )],
                    ),
                    jsast::num(1),
                ),
            ));
            let mut grow_body = vec![
                jsast::let_(
                    "$tcap",
                    jsast::member(jsast::member(map_expr.clone(), "c"), "length"),
                ),
                jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("$tcap"), jsast::id("$need")),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("$tcap"),
                        jsast::binary(BinOp::Mul, jsast::id("$tcap"), jsast::num(2)),
                    )],
                ),
            ];
            grow_body.extend(emit_i64_rehash_to(
                map_expr.clone(),
                val,
                jsast::id("$tcap"),
            ));
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::Gt,
                    jsast::id("$need"),
                    jsast::member(jsast::member(map_expr, "c"), "length"),
                ),
                grow_body,
            ));
            stmts.push(jsast::ret_void());
            Ok(stmts)
        }
        MapOp::Clear => {
            crate::lower::semantic_ops::legality_unit_return(cx)?;
            let (recv, recv_is_ident) = receiver_access(cx)?;
            if validated.trivially_nonthrowing_drop {
                let mut stmts = Vec::new();
                let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
                stmts.extend(emit_i64_clear_stmts(map_expr, val));
                stmts.push(jsast::ret_void());
                Ok(stmts)
            } else {
                let Some((_, v_desc)) = validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                let glue = cx
                    .element_glue
                    .ok_or(SemanticDecline::ElementDropRequired)?;
                Ok(emit_i64_drop_loop(
                    recv,
                    recv_is_ident,
                    jsast::num(0),
                    val,
                    v_desc,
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
            Ok(emit_i64_drop_loop(
                recv,
                recv_is_ident,
                jsast::num(0),
                val,
                v_desc,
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
            let (setup, raw_k) =
                emit_key(&lookup_key_lowering_for_validated(cx, validated)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            emit_i64_split_key_for(raw_k, validated, &mut stmts);
            emit_i64_find(map_expr, &mut stmts);
            stmts.push(jsast::ret(jsast::binary(
                BinOp::Ge,
                jsast::id("$nms"),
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
            let (setup, raw_k) =
                emit_key(&lookup_key_lowering_for_validated(cx, validated)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            emit_i64_split_key_for(raw_k, validated, &mut stmts);
            emit_i64_find(map_expr.clone(), &mut stmts);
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
                    first: validated.k_sig_ty(cx.table),
                    second: v_desc.id,
                },
            )?;
            let (setup, raw_k) =
                emit_key(&lookup_key_lowering_for_validated(cx, validated)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            emit_i64_split_key_for(raw_k, validated, &mut stmts);
            emit_i64_find(map_expr.clone(), &mut stmts);
            stmts.push(jsast::if_(
                jsast::binary(BinOp::Lt, jsast::id("$nms"), jsast::num(0)),
                vec![jsast::ret(none_expr(cx, none_idx)?)],
            ));
            let k_ref = emit_i64_key_ref(map_expr.clone(), jsast::id("$nms"), signed, validated);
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
            let (setup, raw_k) =
                emit_key(&owned_key_lowering_for_validated(cx, validated)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            emit_i64_split_key_for(raw_k, validated, &mut stmts);
            emit_i64_put(map_expr, val, &mut stmts);
            stmts.push(jsast::ret(jsast::binary(
                BinOp::Lt,
                jsast::id("$nms"),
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
            let (setup, raw_k) =
                emit_key(&owned_key_lowering_for_validated(cx, validated)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            emit_i64_split_key_for(raw_k, validated, &mut stmts);
            emit_i64_put(map_expr.clone(), val, &mut stmts);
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
            let (setup, raw_k) =
                emit_key(&lookup_key_lowering_for_validated(cx, validated)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            emit_i64_split_key_for(raw_k, validated, &mut stmts);
            emit_i64_find(map_expr.clone(), &mut stmts);
            stmts.push(jsast::if_(
                jsast::binary(BinOp::Lt, jsast::id("$nms"), jsast::num(0)),
                vec![jsast::ret(jsast::boolean(false))],
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::member(map_expr.clone(), "c"), jsast::id("$nms")),
                jsast::num(1),
            ));
            stmts.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Sub,
                jsast::AssignTarget::member(map_expr.clone(), "size"),
                jsast::num(1),
            )));
            stmts.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::AssignTarget::member(map_expr, "tomb"),
                jsast::num(1),
            )));
            stmts.push(jsast::ret(jsast::boolean(true)));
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
                        first: validated.k_sig_ty(cx.table),
                        second: v_desc.id,
                    }
                } else {
                    ExpectedOptionPayload::Value(v_desc.id)
                },
            )?;
            let (setup, raw_k) =
                emit_key(&lookup_key_lowering_for_validated(cx, validated)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            emit_i64_split_key_for(raw_k, validated, &mut stmts);
            emit_i64_find(map_expr.clone(), &mut stmts);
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
                if val.is_js_array() {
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
                let owned_k = emit_i64_reconstruct_key(
                    map_expr.clone(),
                    jsast::id("$nms"),
                    signed,
                    validated,
                );
                jsast::array(vec![owned_k, val_expr])
            } else {
                val_expr
            };
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::member(map_expr.clone(), "c"), jsast::id("$nms")),
                jsast::num(1),
            ));
            stmts.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Sub,
                jsast::AssignTarget::member(map_expr.clone(), "size"),
                jsast::num(1),
            )));
            stmts.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::AssignTarget::member(map_expr, "tomb"),
                jsast::num(1),
            )));
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            Ok(stmts)
        }
        MapOp::Entry => {
            if is_set {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
            let (occ_idx, occ_field, _occ_ty, vac_idx, vac_field, _vac_ty) =
                entry_enum_layout(cx, cx.sig.result)?;
            let (setup, raw_k) =
                emit_key(&owned_key_lowering_for_validated(cx, validated)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            emit_i64_split_key_for(raw_k, validated, &mut stmts);
            emit_i64_find(map_expr.clone(), &mut stmts);
            let vac_obj =
                jsast::object_of(vec![("m", map_expr.clone()), ("k", jsast::id("$native1"))]);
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
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single dispatch covering all split-(lo, hi) u64/i64 Tier-1 Entry and Iterator methods"
)]
pub(super) fn emit_tier1_i64_aux_op(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    aux_op: HashAuxOp,
    val: Tier1ValKind,
    signed: bool,
    committed_rcfree: &BTreeSet<TypeId>,
    proofs: &MapProofs,
    helpers: &mut BTreeSet<ShimHelper>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let validated =
        validate_collection_desc_with_proofs(cx, kind, map_ty, committed_rcfree, proofs)?;
    let e = receiver();

    match aux_op {
        HashAuxOp::OccupiedKey => Ok(vec![jsast::ret(emit_i64_key_ref(
            jsast::member(e.clone(), "m"),
            jsast::member(e, "i"),
            signed,
            &validated,
        ))]),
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
                if val.is_js_array() {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(jsast::member(m.clone(), "v"), i.clone()),
                        jsast::undefined(),
                    ));
                }
                jsast::id("$nmo")
            };
            let ret_expr = if aux_op == HashAuxOp::OccupiedRemoveEntry {
                let owned_k = emit_i64_reconstruct_key(m.clone(), i.clone(), signed, &validated);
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
            let k = jsast::member(e, "k");
            let k_ref = if validated.k_outer_desc.js.is_indirect {
                k
            } else {
                ptr::slot(jsast::array(vec![k]), jsast::num(0))
            };
            Ok(vec![jsast::ret(k_ref)])
        }
        HashAuxOp::VacantIntoKey => Ok(vec![jsast::ret(jsast::member(e, "k"))]),
        HashAuxOp::VacantInsert | HashAuxOp::VacantInsertEntry => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let m = jsast::id("$nm");
            let mut stmts = vec![jsast::const_("$nm", jsast::member(e.clone(), "m"))];
            let raw_k = if let Some(prop) = validated.newtype_wrapper_prop() {
                jsast::member(jsast::member(e, "k"), prop)
            } else {
                jsast::member(e, "k")
            };
            emit_i64_split_key_for(raw_k, &validated, &mut stmts);
            emit_i64_put(m.clone(), val, &mut stmts);
            stmts.push(jsast::const_(
                "$ni",
                jsast::cond(
                    jsast::binary(BinOp::Lt, jsast::id("$nms"), jsast::num(0)),
                    jsast::unary(jsast::UnOp::BitNot, jsast::id("$nms")),
                    jsast::id("$nms"),
                ),
            ));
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
            ("m", jsast::null()),
            ("i", jsast::num(0)),
            ("n", jsast::num(0)),
        ]))]),
        HashAuxOp::IterDrop(family) => {
            if matches!(
                family,
                HashIterFamily::MapIntoIter
                    | HashIterFamily::MapIntoValues
                    | HashIterFamily::MapIntoKeys
            ) && !validated.trivially_nonthrowing_drop
            {
                let Some((_, v_desc)) = validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                let glue = cx
                    .element_glue
                    .ok_or(SemanticDecline::ElementDropRequired)?;
                let mut stmts = vec![jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(e.clone(), "n"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret_void()],
                )];
                stmts.extend(emit_i64_drop_loop(
                    jsast::member(e.clone(), "m"),
                    false,
                    jsast::member(e, "i"),
                    val,
                    v_desc,
                    glue,
                    false,
                    helpers,
                    refs,
                ));
                Ok(stmts)
            } else {
                Ok(vec![jsast::ret_void()])
            }
        }
        HashAuxOp::IterNext(family) => {
            let k_sig_ty = validated.k_sig_ty(cx.table);
            let expected = match family {
                HashIterFamily::MapIter => {
                    let Some((_, v_desc)) = validated.val else {
                        return Err(SemanticDecline::UnknownElementLayout);
                    };
                    ExpectedOptionPayload::RefPair {
                        first: k_sig_ty,
                        second: v_desc.id,
                    }
                }
                HashIterFamily::MapIterMut => {
                    let Some((_, v_desc)) = validated.val else {
                        return Err(SemanticDecline::UnknownElementLayout);
                    };
                    ExpectedOptionPayload::RefMutPair {
                        first: k_sig_ty,
                        second: v_desc.id,
                    }
                }
                HashIterFamily::MapKeys | HashIterFamily::SetIter => ExpectedOptionPayload::Ref {
                    pointee: k_sig_ty,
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
                        first: k_sig_ty,
                        second: v_desc.id,
                    }
                }
                HashIterFamily::MapIntoKeys | HashIterFamily::SetIntoIter => {
                    ExpectedOptionPayload::Value(k_sig_ty)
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
            let c = jsast::id("$nc");
            let i = jsast::id("$ni");
            let mut stmts = vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(e.clone(), "n"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::const_("$nm", jsast::member(e.clone(), "m")),
                jsast::const_("$nc", jsast::member(m.clone(), "c")),
                jsast::let_("$ni", jsast::member(e.clone(), "i")),
                jsast::while_(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::Lt, i.clone(), jsast::member(c.clone(), "length")),
                        jsast::binary(
                            BinOp::Lt,
                            jsast::index(c.clone(), i.clone()),
                            jsast::num(128),
                        ),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::AssignTarget::ident("$ni"),
                        jsast::num(1),
                    ))],
                ),
                jsast::if_(
                    jsast::binary(BinOp::Ge, i.clone(), jsast::member(c, "length")),
                    vec![
                        jsast::assign_stmt(jsast::AssignTarget::member(e.clone(), "i"), i.clone()),
                        jsast::ret(none_expr(cx, none_idx)?),
                    ],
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
                    let k_ref = emit_i64_key_ref(m.clone(), i.clone(), signed, &validated);
                    let v_ref = tier1_val_ref(m, i, v_desc);
                    jsast::array(vec![k_ref, v_ref])
                }
                HashIterFamily::MapKeys | HashIterFamily::SetIter => {
                    emit_i64_key_ref(m, i, signed, &validated)
                }
                HashIterFamily::MapValues | HashIterFamily::MapValuesMut => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    tier1_val_ref(m, i, v_desc)
                }
                HashIterFamily::MapIntoIter => {
                    let (_, v_desc) = validated.val.expect("checked above");
                    let owned_k =
                        emit_i64_reconstruct_key(m.clone(), i.clone(), signed, &validated);
                    let owned_v = tier1_val_owned(m, i, v_desc);
                    jsast::array(vec![owned_k, owned_v])
                }
                HashIterFamily::MapIntoKeys => {
                    let owned_k =
                        emit_i64_reconstruct_key(m.clone(), i.clone(), signed, &validated);
                    if !validated.trivially_nonthrowing_drop {
                        let Some((_, v_desc)) = validated.val else {
                            return Err(SemanticDecline::UnknownElementLayout);
                        };
                        let glue = cx
                            .element_glue
                            .ok_or(SemanticDecline::ElementDropRequired)?;
                        refs.insert(glue.clone());
                        stmts.push(jsast::const_("$nk", owned_k));
                        let drop_arg = if v_desc.layout.is_zst() {
                            zst_ref_expr(v_desc)
                        } else {
                            stmts.push(jsast::const_(
                                "$nv",
                                jsast::index(jsast::member(m.clone(), "v"), i.clone()),
                            ));
                            if val.is_js_array() {
                                stmts.push(jsast::assign_stmt(
                                    jsast::AssignTarget::index(jsast::member(m, "v"), i),
                                    jsast::undefined(),
                                ));
                            }
                            if v_desc.js.is_indirect {
                                jsast::id("$nv")
                            } else {
                                ptr::slot(jsast::array(vec![jsast::id("$nv")]), jsast::num(0))
                            }
                        };
                        stmts.push(jsast::expr_stmt(jsast::call(
                            jsast::id(glue.as_str()),
                            vec![drop_arg],
                        )));
                        jsast::id("$nk")
                    } else {
                        owned_k
                    }
                }
                HashIterFamily::SetIntoIter => emit_i64_reconstruct_key(m, i, signed, &validated),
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
