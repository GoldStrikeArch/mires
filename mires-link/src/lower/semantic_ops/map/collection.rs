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
    collection_ty_from_sig, validate_collection_desc_with_proofs, value_is_provably_non_undefined,
    CloneValKind, KeyKind, StrPairElem, ValidatedCollection,
};
use super::key_layout::{
    bind_receiver, check_usize_return, check_usize_ty, classify_clone_val,
    classify_from_iter_source, emit_clone_val_expr, emit_decode_owned_key_for_validated, emit_key,
    emit_str_pair_keys, entry_enum_layout, lookup_key_lowering_for_validated, none_expr,
    option_layout, owned_key_lowering_for_validated, size_hint_layout, some_expr, some_expr_for,
    str_pair_key_lowering, zst_ref_expr, ExpectedOptionPayload, FromIterElem, FromIterSource,
};
use super::tier1::{emit_tier1_aux_op, emit_tier1_i64_aux_op, emit_tier1_i64_op, emit_tier1_op};
use super::{
    emit_rt_call, receiver, receiver_access, CollectionRewrite, HashAuxOp, HashIterFamily,
    JsMapIterMode, JsMapValueMode, MapLowerConfig, MapOp, MapProofs, MapStorage,
    NativeCollectionKind, ValueClonePlan, ADAPTIVE_STR_PROMOTE_THRESHOLD, HASH_MAX_ITEMS_32,
};

/// Emits pre-dictionary-mode `Object.create(null)` initialization (`const name = Object.create(null);
/// name._ = 1; Reflect.deleteProperty(name, "_");`) so V8 allocates a hash-table backing store
/// directly without hidden-class transition churn.
pub(crate) fn emit_pre_dict_stmts(var_name: &str) -> Vec<Stmt> {
    let id = jsast::id(var_name);
    vec![
        jsast::const_(
            var_name,
            jsast::method_call(jsast::id("Object"), "create", vec![jsast::null()]),
        ),
        jsast::assign_stmt(jsast::AssignTarget::member(id.clone(), "_"), jsast::num(1)),
        jsast::expr_stmt(jsast::method_call(
            jsast::id("Reflect"),
            "deleteProperty",
            vec![id, jsast::string("_")],
        )),
    ]
}

/// Emits statements promoting an [`MapStorage::AdaptiveStrMap`] wrapper `map_expr` from JS
/// `Map`/`Set` (`m`) to a pre-dictionary-mode `Object.create(null)` (`d`).
pub(crate) fn emit_adaptive_promote_stmts(map_expr: Expr, is_set: bool) -> Vec<Stmt> {
    let mut stmts = emit_pre_dict_stmts("$npd");
    let copy_fn = if is_set {
        jsast::arrow_block(
            vec!["$pk".to_owned()],
            vec![jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("$npd"), jsast::id("$pk")),
                jsast::num(1),
            )],
        )
    } else {
        jsast::arrow_block(
            vec!["$pv".to_owned(), "$pk".to_owned()],
            vec![jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("$npd"), jsast::id("$pk")),
                jsast::id("$pv"),
            )],
        )
    };
    stmts.push(jsast::expr_stmt(jsast::method_call(
        jsast::member(map_expr.clone(), "m"),
        "forEach",
        vec![copy_fn],
    )));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::member(map_expr.clone(), "d"),
        jsast::id("$npd"),
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::member(map_expr, "m"),
        jsast::null(),
    ));
    stmts
}

fn emit_adaptive_new(is_set: bool) -> Expr {
    let ctor = if is_set { "Set" } else { "Map" };
    jsast::object_of(vec![
        ("m", jsast::new(jsast::id(ctor), vec![])),
        ("d", jsast::null()),
        ("size", jsast::num(0)),
    ])
}

fn emit_adaptive_clear_stmts(map_expr: Expr) -> Vec<Stmt> {
    let mut dict_reset = emit_pre_dict_stmts("$ncd");
    dict_reset.push(jsast::assign_stmt(
        jsast::AssignTarget::member(map_expr.clone(), "d"),
        jsast::id("$ncd"),
    ));
    vec![
        jsast::if_else(
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(map_expr.clone(), "d"),
                jsast::null(),
            ),
            dict_reset,
            vec![jsast::expr_stmt(jsast::method_call(
                jsast::member(map_expr.clone(), "m"),
                "clear",
                vec![],
            ))],
        ),
        jsast::assign_stmt(jsast::AssignTarget::member(map_expr, "size"), jsast::num(0)),
    ]
}

fn emit_adaptive_get(map_expr: Expr, key: Expr) -> Expr {
    jsast::cond(
        jsast::binary(
            BinOp::StrictNe,
            jsast::member(map_expr.clone(), "d"),
            jsast::null(),
        ),
        jsast::index(jsast::member(map_expr.clone(), "d"), key.clone()),
        jsast::method_call(jsast::member(map_expr, "m"), "get", vec![key]),
    )
}

fn emit_adaptive_has(map_expr: Expr, key: Expr) -> Expr {
    jsast::cond(
        jsast::binary(
            BinOp::StrictNe,
            jsast::member(map_expr.clone(), "d"),
            jsast::null(),
        ),
        jsast::binary(
            BinOp::StrictNe,
            jsast::index(jsast::member(map_expr.clone(), "d"), key.clone()),
            jsast::undefined(),
        ),
        jsast::method_call(jsast::member(map_expr, "m"), "has", vec![key]),
    )
}

fn emit_adaptive_set_new_key_stmts(map_expr: Expr, key: Expr, val: Expr) -> Vec<Stmt> {
    let map_branch = vec![
        jsast::expr_stmt(jsast::method_call(
            jsast::member(map_expr.clone(), "m"),
            "set",
            vec![key.clone(), val.clone()],
        )),
        jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Add,
            jsast::AssignTarget::member(map_expr.clone(), "size"),
            jsast::num(1),
        )),
        jsast::if_(
            jsast::binary(
                BinOp::Ge,
                jsast::member(map_expr.clone(), "size"),
                jsast::num(ADAPTIVE_STR_PROMOTE_THRESHOLD),
            ),
            emit_adaptive_promote_stmts(map_expr.clone(), false),
        ),
    ];
    vec![jsast::if_else(
        jsast::binary(
            BinOp::StrictNe,
            jsast::member(map_expr.clone(), "d"),
            jsast::null(),
        ),
        vec![
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::member(map_expr.clone(), "d"), key),
                val,
            ),
            jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::AssignTarget::member(map_expr, "size"),
                jsast::num(1),
            )),
        ],
        map_branch,
    )]
}

fn emit_adaptive_delete_existing_stmts(map_expr: Expr, key: Expr) -> Vec<Stmt> {
    vec![jsast::if_else(
        jsast::binary(
            BinOp::StrictNe,
            jsast::member(map_expr.clone(), "d"),
            jsast::null(),
        ),
        vec![
            jsast::expr_stmt(jsast::method_call(
                jsast::id("Reflect"),
                "deleteProperty",
                vec![jsast::member(map_expr.clone(), "d"), key.clone()],
            )),
            jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Sub,
                jsast::AssignTarget::member(map_expr.clone(), "size"),
                jsast::num(1),
            )),
        ],
        vec![jsast::if_(
            jsast::method_call(jsast::member(map_expr.clone(), "m"), "delete", vec![key]),
            vec![jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Sub,
                jsast::AssignTarget::member(map_expr, "size"),
                jsast::num(1),
            ))],
        )],
    )]
}

struct CollectionEmitter<'a, 'b> {
    cx: &'b LowerCx<'a>,
    kind: NativeCollectionKind,
    values: JsMapValueMode,
    iter: JsMapIterMode,
    adaptive_str: bool,
    cfg: MapLowerConfig,
    validated: &'b ValidatedCollection<'a>,
    proofs: &'b MapProofs,
    helpers: &'b mut BTreeSet<ShimHelper>,
    refs: &'b mut BTreeSet<JsName>,
}

impl<'a, 'b> CollectionEmitter<'a, 'b> {
    fn is_set(&self) -> bool {
        self.kind == NativeCollectionKind::StdHashSet
    }

    fn ctor_name(&self) -> &'static str {
        if self.is_set() {
            "Set"
        } else {
            "Map"
        }
    }

    fn val_is_zst(&self) -> bool {
        self.validated.val.is_some_and(|(_, d)| d.layout.is_zst())
    }

    fn emit_drop_values_loop(
        &mut self,
        recv: Expr,
        recv_is_ident: bool,
        v_desc: &TypeDescriptor,
        glue: &JsName,
        clear_map: bool,
    ) -> Vec<Stmt> {
        self.refs.insert(glue.clone());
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
        let vals_expr = if self.adaptive_str {
            jsast::cond(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(map_expr.clone(), "d"),
                    jsast::null(),
                ),
                jsast::method_call(
                    jsast::id("Object"),
                    "values",
                    vec![jsast::member(map_expr.clone(), "d")],
                ),
                jsast::method_call(
                    jsast::id("Array"),
                    "from",
                    vec![jsast::method_call(
                        jsast::member(map_expr.clone(), "m"),
                        "values",
                        vec![],
                    )],
                ),
            )
        } else {
            jsast::method_call(
                jsast::id("Array"),
                "from",
                vec![jsast::method_call(map_expr.clone(), "values", vec![])],
            )
        };
        stmts.push(jsast::const_("$nma", vals_expr));
        if clear_map {
            if self.adaptive_str {
                stmts.extend(emit_adaptive_clear_stmts(map_expr));
            } else {
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    map_expr,
                    "clear",
                    vec![],
                )));
            }
        }
        stmts.push(jsast::let_("$nmi", jsast::num(0)));
        let preserve_key = self.cfg.preserve_key;
        let unboxed_values = self.values.is_unboxed();
        let make_loop = || {
            let glue_arg = if v_desc.js.is_indirect {
                if preserve_key {
                    jsast::index(jsast::id("$nmv"), jsast::num(0))
                } else {
                    jsast::id("$nmv")
                }
            } else if unboxed_values {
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
                        self.helpers,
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
}

pub(super) fn expected_param_count(kind: NativeCollectionKind, op: MapOp) -> u16 {
    match op {
        MapOp::New => 0,
        MapOp::WithCapacity
        | MapOp::WithHasher
        | MapOp::FromIter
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
    storage: MapStorage,
) -> Result<CollectionRewrite, SemanticDecline> {
    rewrite_collection_with_config(cx, kind, op, storage, MapLowerConfig::default())
}

/// Validates and lowers any supported collection operation using both [`MapStorage`] and
/// [`MapLowerConfig`].
#[cfg(test)]
pub(crate) fn rewrite_collection_with_config(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    storage: MapStorage,
    cfg: MapLowerConfig,
) -> Result<CollectionRewrite, SemanticDecline> {
    rewrite_collection_with_proofs(
        cx,
        kind,
        op,
        storage,
        cfg,
        &BTreeSet::new(),
        &MapProofs::default(),
    )
}

pub(crate) fn rewrite_collection_with_proofs(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    storage: MapStorage,
    cfg: MapLowerConfig,
    committed_rcfree: &BTreeSet<TypeId>,
    proofs: &MapProofs,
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
        MapOp::New
        | MapOp::WithCapacity
        | MapOp::WithHasher
        | MapOp::WithCapacityAndHasher
        | MapOp::FromIter => {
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

    let validated =
        validate_collection_desc_with_proofs(cx, kind, map_ty, committed_rcfree, proofs)?;
    let mut helpers = BTreeSet::new();
    let mut refs = BTreeSet::new();
    let statements = emit_collection_op(CollectionOpCall {
        cx,
        kind,
        op,
        storage,
        cfg,
        validated: &validated,
        proofs,
        helpers: &mut helpers,
        refs: &mut refs,
    })?;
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

/// Arguments to [`emit_collection_op`].
pub(super) struct CollectionOpCall<'a, 'b> {
    pub(super) cx: &'b LowerCx<'a>,
    pub(super) kind: NativeCollectionKind,
    pub(super) op: MapOp,
    pub(super) storage: MapStorage,
    pub(super) cfg: MapLowerConfig,
    pub(super) validated: &'b ValidatedCollection<'a>,
    pub(super) proofs: &'b MapProofs,
    pub(super) helpers: &'b mut BTreeSet<ShimHelper>,
    pub(super) refs: &'b mut BTreeSet<JsName>,
}

pub(super) fn emit_collection_op(
    call: CollectionOpCall<'_, '_>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let CollectionOpCall {
        cx,
        kind,
        op,
        storage,
        cfg,
        validated,
        proofs,
        helpers,
        refs,
    } = call;
    match storage {
        MapStorage::Tier1(layout) => {
            if cfg.preserve_key {
                return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
            }
            emit_tier1_op(cx, kind, op, layout, validated, proofs, helpers, refs)
        }
        MapStorage::Tier1I64 { val, signed } => {
            if cfg.preserve_key {
                return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
            }
            emit_tier1_i64_op(cx, kind, op, val, signed, validated, proofs, helpers, refs)
        }
        MapStorage::NestedStrMap { values, iter } => NestedStrEmitter {
            cx,
            kind,
            values,
            iter,
            cfg,
            validated,
            proofs,
            helpers,
            refs,
        }
        .emit(op),
        MapStorage::JsMap { values, iter } => CollectionEmitter {
            cx,
            kind,
            values,
            iter,
            adaptive_str: false,
            cfg,
            validated,
            proofs,
            helpers,
            refs,
        }
        .emit(op),
        MapStorage::AdaptiveStrMap { values, iter } => CollectionEmitter {
            cx,
            kind,
            values,
            iter,
            adaptive_str: true,
            cfg,
            validated,
            proofs,
            helpers,
            refs,
        }
        .emit(op),
    }
}

impl CollectionEmitter<'_, '_> {
    fn emit(&mut self, op: MapOp) -> Result<Vec<Stmt>, SemanticDecline> {
        self.validate_tier2_config(op)?;

        match op {
            MapOp::New | MapOp::WithHasher => {
                let expr = if self.adaptive_str {
                    emit_adaptive_new(self.is_set())
                } else {
                    jsast::new(jsast::id(self.ctor_name()), vec![])
                };
                Ok(vec![jsast::ret(expr)])
            }
            MapOp::WithCapacity | MapOp::WithCapacityAndHasher => self.emit_with_capacity(),
            MapOp::FromIter => self.emit_from_iter(),
            MapOp::Clone => self.emit_clone(op),
            MapOp::Len | MapOp::IsEmpty | MapOp::ShrinkToFit | MapOp::ShrinkTo | MapOp::Reserve => {
                self.emit_len_or_capacity(op)
            }
            MapOp::Clear | MapOp::Drop => self.emit_clear_or_drop(op),
            MapOp::ContainsKey => self.emit_contains_key(),
            MapOp::Get | MapOp::GetMut => self.emit_get(op == MapOp::GetMut),
            MapOp::GetKeyValue => self.emit_get_key_value(),
            MapOp::Insert if self.is_set() => self.emit_insert_set(),
            MapOp::Insert => self.emit_insert_map(),
            MapOp::Remove if self.is_set() => self.emit_remove_set(),
            MapOp::Remove => self.emit_remove_map(),
            MapOp::RemoveEntry => self.emit_remove_entry(),
            MapOp::Entry => self.emit_entry(),
            MapOp::Iter
            | MapOp::IterMut
            | MapOp::Keys
            | MapOp::Values
            | MapOp::ValuesMut
            | MapOp::IntoIter
            | MapOp::IntoKeys
            | MapOp::IntoValues => self.emit_iter(op),
        }
    }

    fn validate_tier2_config(&self, op: MapOp) -> Result<(), SemanticDecline> {
        if matches!(self.validated.k_kind, KeyKind::IntPair64(_)) {
            return Err(SemanticDecline::WrongArgumentType(1));
        }
        if self.cfg.preserve_key {
            if !matches!(
                self.kind,
                NativeCollectionKind::BTreeMap | NativeCollectionKind::StdHashMap
            ) || !matches!(
                self.validated.k_kind,
                KeyKind::OwnedString
                    | KeyKind::OwnedU16Vec
                    | KeyKind::OwnedU8Vec
                    | KeyKind::RcStr
                    | KeyKind::CowStr
                    | KeyKind::ThinRawPtr { .. }
                    | KeyKind::ObjIdRawPtr(_)
            ) {
                return Err(SemanticDecline::WrongArgumentType(0));
            }
            if self.values.is_unboxed() {
                return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
            }
        }

        let val_is_zst = self.val_is_zst();
        // Defense-in-depth check on `JsMapValueMode::UnboxedDirect` for direct values.
        if let Some((raw_v_ty, v_desc)) = self.validated.val {
            if !val_is_zst {
                if self.values.is_unboxed()
                    && !v_desc.js.is_indirect
                    && !value_is_provably_non_undefined(self.cx.table, raw_v_ty, self.cx.str_repr)
                {
                    return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
                }
                if matches!(op, MapOp::IterMut | MapOp::ValuesMut)
                    && self.values.is_unboxed()
                    && !v_desc.js.is_indirect
                {
                    return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
                }
                if op == MapOp::Entry
                    && self.kind == NativeCollectionKind::BTreeMap
                    && self.values.is_unboxed()
                    && !v_desc.js.is_indirect
                {
                    return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
                }
            }
        }
        Ok(())
    }

    fn emit_with_capacity(&mut self) -> Result<Vec<Stmt>, SemanticDecline> {
        check_usize_ty(
            self.cx.table,
            slot_type(self.cx.sig, SignatureSlot::Argument(0))?,
        )?;
        let mut stmts = vec![jsast::if_(
            jsast::binary(
                BinOp::Gt,
                jsast::id("$native0"),
                jsast::num(HASH_MAX_ITEMS_32),
            ),
            vec![jsast::expr_stmt(emit_rt_call(
                self.helpers,
                ShimHelper::CapOverflow,
                vec![],
            ))],
        )];
        if self.adaptive_str {
            let mut big_branch = emit_pre_dict_stmts("$ncd");
            big_branch.push(jsast::ret(jsast::object_of(vec![
                ("m", jsast::null()),
                ("d", jsast::id("$ncd")),
                ("size", jsast::num(0)),
            ])));
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::Ge,
                    jsast::id("$native0"),
                    jsast::num(ADAPTIVE_STR_PROMOTE_THRESHOLD),
                ),
                big_branch,
            ));
            stmts.push(jsast::ret(emit_adaptive_new(self.is_set())));
        } else {
            stmts.push(jsast::ret(jsast::new(jsast::id(self.ctor_name()), vec![])));
        }
        Ok(stmts)
    }

    fn emit_from_iter(&mut self) -> Result<Vec<Stmt>, SemanticDecline> {
        if !self.is_set() || self.validated.newtype_wrapper_prop().is_some() {
            return Err(SemanticDecline::WrongArgumentType(0));
        }
        let (source, elem) =
            classify_from_iter_source(self.cx, self.validated.k_desc, self.validated.k_kind)?;
        if let FromIterSource::Array { len: 0 } = source {
            let expr = if self.adaptive_str {
                emit_adaptive_new(true)
            } else {
                jsast::new(jsast::id("Set"), vec![])
            };
            return Ok(vec![jsast::ret(expr)]);
        }
        let (buf_expr, len_expr, exact_len) = match source {
            FromIterSource::Array { len } => (jsast::id("$native0"), jsast::num(len as f64), true),
            FromIterSource::NativeVec => (
                jsast::member(jsast::id("$native0"), "buf"),
                jsast::member(jsast::id("$native0"), "len"),
                false,
            ),
        };
        let mut stmts = vec![
            jsast::const_("$nb", buf_expr),
            jsast::const_("$nl", len_expr),
        ];
        let elem_key = |idx: Expr| match elem {
            FromIterElem::Direct => jsast::index(jsast::id("$nb"), idx),
            FromIterElem::NativeString => jsast::member(jsast::index(jsast::id("$nb"), idx), "s"),
        };
        if self.adaptive_str {
            let mut dict_branch = emit_pre_dict_stmts("$nd");
            dict_branch.push(jsast::let_("$nsz", jsast::num(0)));
            dict_branch.push(jsast::let_("$ni", jsast::num(0)));
            dict_branch.push(jsast::while_(
                jsast::binary(BinOp::Lt, jsast::id("$ni"), jsast::id("$nl")),
                vec![
                    jsast::const_("$nk", elem_key(jsast::id("$ni"))),
                    jsast::if_(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::index(jsast::id("$nd"), jsast::id("$nk")),
                            jsast::undefined(),
                        ),
                        vec![
                            jsast::assign_stmt(
                                jsast::AssignTarget::index(jsast::id("$nd"), jsast::id("$nk")),
                                jsast::num(1),
                            ),
                            jsast::expr_stmt(jsast::compound_assign(
                                CompoundOp::Add,
                                jsast::AssignTarget::ident("$nsz"),
                                jsast::num(1),
                            )),
                        ],
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("$ni"),
                        jsast::binary(BinOp::Add, jsast::id("$ni"), jsast::num(1)),
                    ),
                ],
            ));
            dict_branch.push(jsast::ret(jsast::object_of(vec![
                ("m", jsast::null()),
                ("d", jsast::id("$nd")),
                ("size", jsast::id("$nsz")),
            ])));
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::Ge,
                    jsast::id("$nl"),
                    jsast::num(ADAPTIVE_STR_PROMOTE_THRESHOLD),
                ),
                dict_branch,
            ));
            if matches!(elem, FromIterElem::Direct) {
                let src_expr = if exact_len {
                    jsast::id("$nb")
                } else {
                    jsast::cond(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::id("$nl"),
                            jsast::member(jsast::id("$nb"), "length"),
                        ),
                        jsast::id("$nb"),
                        jsast::method_call(
                            jsast::id("$nb"),
                            "slice",
                            vec![jsast::num(0), jsast::id("$nl")],
                        ),
                    )
                };
                stmts.push(jsast::const_(
                    "$ns",
                    jsast::new(jsast::id("Set"), vec![src_expr]),
                ));
            } else {
                stmts.push(jsast::const_("$ns", jsast::new(jsast::id("Set"), vec![])));
                stmts.push(jsast::let_("$ni", jsast::num(0)));
                stmts.push(jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("$ni"), jsast::id("$nl")),
                    vec![
                        jsast::expr_stmt(jsast::method_call(
                            jsast::id("$ns"),
                            "add",
                            vec![elem_key(jsast::id("$ni"))],
                        )),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident("$ni"),
                            jsast::binary(BinOp::Add, jsast::id("$ni"), jsast::num(1)),
                        ),
                    ],
                ));
            }
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("m", jsast::id("$ns")),
                ("d", jsast::null()),
                ("size", jsast::member(jsast::id("$ns"), "size")),
            ])));
            return Ok(stmts);
        }
        if matches!(elem, FromIterElem::Direct) {
            let src_expr = if exact_len {
                jsast::id("$nb")
            } else {
                jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::id("$nl"),
                        jsast::member(jsast::id("$nb"), "length"),
                    ),
                    jsast::id("$nb"),
                    jsast::method_call(
                        jsast::id("$nb"),
                        "slice",
                        vec![jsast::num(0), jsast::id("$nl")],
                    ),
                )
            };
            stmts.push(jsast::ret(jsast::new(jsast::id("Set"), vec![src_expr])));
        } else {
            stmts.push(jsast::const_("$ns", jsast::new(jsast::id("Set"), vec![])));
            stmts.push(jsast::let_("$ni", jsast::num(0)));
            stmts.push(jsast::while_(
                jsast::binary(BinOp::Lt, jsast::id("$ni"), jsast::id("$nl")),
                vec![
                    jsast::expr_stmt(jsast::method_call(
                        jsast::id("$ns"),
                        "add",
                        vec![elem_key(jsast::id("$ni"))],
                    )),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("$ni"),
                        jsast::binary(BinOp::Add, jsast::id("$ni"), jsast::num(1)),
                    ),
                ],
            ));
            stmts.push(jsast::ret(jsast::id("$ns")));
        }
        Ok(stmts)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles Set, JsMap, and AdaptiveStrMap cloning with optional preserve_key and unwind drop guards"
    )]
    fn emit_clone(&mut self, op: MapOp) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let (map_ty, _) = collection_ty_from_sig(cx, op)?;
        if cx.table.peeled(cx.sig.result) != cx.table.peeled(map_ty) {
            return Err(SemanticDecline::WrongReturnType);
        }
        if self.is_set() {
            if matches!(self.validated.k_kind, KeyKind::RcStr) && self.cfg.preserve_key {
                return Err(SemanticDecline::WrongArgumentType(0));
            }
            if self.adaptive_str {
                let mut stmts = Vec::new();
                let m = bind_receiver(recv, recv_is_ident, &mut stmts);
                let mut dict_branch = emit_pre_dict_stmts("$nd");
                dict_branch.push(jsast::const_(
                    "$ks",
                    jsast::method_call(
                        jsast::id("Object"),
                        "keys",
                        vec![jsast::member(m.clone(), "d")],
                    ),
                ));
                dict_branch.push(jsast::let_("$ci", jsast::num(0)));
                dict_branch.push(jsast::while_(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::id("$ci"),
                        jsast::member(jsast::id("$ks"), "length"),
                    ),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(
                                jsast::id("$nd"),
                                jsast::index(jsast::id("$ks"), jsast::id("$ci")),
                            ),
                            jsast::num(1),
                        ),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident("$ci"),
                            jsast::binary(BinOp::Add, jsast::id("$ci"), jsast::num(1)),
                        ),
                    ],
                ));
                dict_branch.push(jsast::ret(jsast::object_of(vec![
                    ("m", jsast::null()),
                    ("d", jsast::id("$nd")),
                    ("size", jsast::member(m.clone(), "size")),
                ])));
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(m.clone(), "d"),
                        jsast::null(),
                    ),
                    dict_branch,
                ));
                stmts.push(jsast::ret(jsast::object_of(vec![
                    (
                        "m",
                        jsast::new(jsast::id("Set"), vec![jsast::member(m.clone(), "m")]),
                    ),
                    ("d", jsast::null()),
                    ("size", jsast::member(m, "size")),
                ])));
                return Ok(stmts);
            }
            return Ok(vec![jsast::ret(jsast::new(jsast::id("Set"), vec![recv]))]);
        }
        let Some((_, v_desc)) = self.validated.val else {
            return Err(SemanticDecline::UnknownElementLayout);
        };
        let clone_cfg = MapLowerConfig {
            str_repr: if self.cfg.str_repr.is_bytes() || cx.native_string_enabled {
                crate::lower::StrWireRepr::Bytes
            } else {
                self.cfg.str_repr
            },
            preserve_key: false,
        };
        let val_kind = classify_clone_val(cx, v_desc, clone_cfg, self.proofs)
            .ok_or(SemanticDecline::WrongArgumentType(0))?;
        let shallow_copy_ok = !self.cfg.preserve_key
            && (val_kind == CloneValKind::Zst
                || (val_kind == CloneValKind::DirectCopy && self.values.is_unboxed())
                || matches!(
                    val_kind,
                    CloneValKind::Plan(ValueClonePlan::RcFree { rc_direct: true })
                ));
        if shallow_copy_ok && !self.adaptive_str {
            return Ok(vec![jsast::ret(jsast::new(jsast::id("Map"), vec![recv]))]);
        }

        let build_clone_entry = |entry_id: Expr,
                                 refs: &mut BTreeSet<JsName>|
         -> Result<(Vec<Stmt>, Expr), SemanticDecline> {
            if self.cfg.preserve_key {
                let raw_ok = jsast::index(entry_id.clone(), jsast::num(1));
                let cloned_k = match self.validated.k_kind {
                    KeyKind::OwnedString if cx.native_string_enabled => {
                        let ok_s = if let Some(prop) = self.validated.newtype_wrapper_prop() {
                            jsast::member(jsast::member(raw_ok, prop), "s")
                        } else {
                            jsast::member(raw_ok, "s")
                        };
                        let cloned_inner_k = jsast::object_of(vec![
                            ("s", ok_s.clone()),
                            ("cap", jsast::member(ok_s, "length")),
                        ]);
                        if let Some(prop) = self.validated.newtype_wrapper_prop() {
                            jsast::object_of(vec![(prop, cloned_inner_k)])
                        } else {
                            cloned_inner_k
                        }
                    }
                    KeyKind::ThinRawPtr { .. } | KeyKind::ObjIdRawPtr(_) => raw_ok,
                    _ => return Err(SemanticDecline::WrongArgumentType(0)),
                };
                let (v_stmts, cloned_v) = emit_clone_val_expr(
                    &val_kind,
                    jsast::index(entry_id, jsast::num(0)),
                    false,
                    refs,
                );
                Ok((v_stmts, jsast::array(vec![cloned_v, cloned_k])))
            } else {
                let boxed_slot = !v_desc.js.is_indirect && !self.values.is_unboxed();
                Ok(emit_clone_val_expr(&val_kind, entry_id, boxed_slot, refs))
            }
        };

        let needs_unwind_drop =
            matches!(val_kind, CloneValKind::Plan(ValueClonePlan::CallFn { .. }))
                && cx.element_glue.is_some();

        let wrap_unwind_guard = |clone_body: Vec<Stmt>,
                                 new_vals_expr: Expr,
                                 helpers: &mut BTreeSet<ShimHelper>,
                                 refs: &mut BTreeSet<JsName>|
         -> Vec<Stmt> {
            if !needs_unwind_drop {
                return clone_body;
            }
            let glue = cx.element_glue.expect("checked is_some");
            refs.insert(glue.clone());
            let preserve_key = self.cfg.preserve_key;
            let unboxed_values = self.values.is_unboxed();
            let make_drop_loop = || {
                let glue_arg = if v_desc.js.is_indirect {
                    if preserve_key {
                        jsast::index(jsast::id("$ndv"), jsast::num(0))
                    } else {
                        jsast::id("$ndv")
                    }
                } else if unboxed_values {
                    ptr::slot(jsast::array(vec![jsast::id("$ndv")]), jsast::num(0))
                } else {
                    ptr::slot(jsast::id("$ndv"), jsast::num(0))
                };
                jsast::while_(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::id("$ndi"),
                        jsast::member(jsast::id("$nda"), "length"),
                    ),
                    vec![
                        jsast::const_("$ndv", jsast::index(jsast::id("$nda"), jsast::id("$ndi"))),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident("$ndi"),
                            jsast::binary(BinOp::Add, jsast::id("$ndi"), jsast::num(1)),
                        ),
                        jsast::expr_stmt(jsast::call(jsast::id(glue.as_str()), vec![glue_arg])),
                    ],
                )
            };
            vec![Stmt::TryCatch {
                body: clone_body,
                binding: "$nce".to_owned(),
                handler: vec![
                    jsast::const_("$nda", new_vals_expr),
                    jsast::let_("$ndi", jsast::num(0)),
                    Stmt::TryCatch {
                        body: vec![make_drop_loop()],
                        binding: "$nce2".to_owned(),
                        handler: vec![jsast::expr_stmt(emit_rt_call(
                            helpers,
                            ShimHelper::JsAbort,
                            vec![jsast::string("panic in a destructor during cleanup")],
                        ))],
                    },
                    jsast::throw(jsast::id("$nce")),
                ],
            }]
        };

        if self.adaptive_str {
            let mut stmts = Vec::new();
            let m = bind_receiver(recv, recv_is_ident, &mut stmts);
            let mut dict_branch = emit_pre_dict_stmts("$nd");
            let (mut d_clone_stmts, d_cloned_entry) =
                build_clone_entry(jsast::id("$nv"), self.refs)?;
            let mut d_loop_body = vec![
                jsast::const_("$nk", jsast::index(jsast::id("$ks"), jsast::id("$ci"))),
                jsast::const_(
                    "$nv",
                    jsast::index(jsast::member(m.clone(), "d"), jsast::id("$nk")),
                ),
            ];
            d_loop_body.append(&mut d_clone_stmts);
            d_loop_body.push(jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("$nd"), jsast::id("$nk")),
                d_cloned_entry,
            ));
            d_loop_body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident("$ci"),
                jsast::binary(BinOp::Add, jsast::id("$ci"), jsast::num(1)),
            ));
            dict_branch.push(jsast::const_(
                "$ks",
                jsast::method_call(
                    jsast::id("Object"),
                    "keys",
                    vec![jsast::member(m.clone(), "d")],
                ),
            ));
            dict_branch.push(jsast::let_("$ci", jsast::num(0)));
            let d_loop = vec![jsast::while_(
                jsast::binary(
                    BinOp::Lt,
                    jsast::id("$ci"),
                    jsast::member(jsast::id("$ks"), "length"),
                ),
                d_loop_body,
            )];
            dict_branch.extend(wrap_unwind_guard(
                d_loop,
                jsast::method_call(jsast::id("Object"), "values", vec![jsast::id("$nd")]),
                self.helpers,
                self.refs,
            ));
            dict_branch.push(jsast::ret(jsast::object_of(vec![
                ("m", jsast::null()),
                ("d", jsast::id("$nd")),
                ("size", jsast::member(m.clone(), "size")),
            ])));
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(m.clone(), "d"),
                    jsast::null(),
                ),
                dict_branch,
            ));

            if shallow_copy_ok {
                stmts.push(jsast::ret(jsast::object_of(vec![
                    (
                        "m",
                        jsast::new(jsast::id("Map"), vec![jsast::member(m.clone(), "m")]),
                    ),
                    ("d", jsast::null()),
                    ("size", jsast::member(m, "size")),
                ])));
            } else {
                let (mut m_clone_stmts, m_cloned_entry) =
                    build_clone_entry(jsast::id("$nv"), self.refs)?;
                m_clone_stmts.push(jsast::expr_stmt(jsast::method_call(
                    jsast::id("$nm2"),
                    "set",
                    vec![jsast::id("$nk"), m_cloned_entry],
                )));
                let copy_fn =
                    jsast::arrow_block(vec!["$nv".to_owned(), "$nk".to_owned()], m_clone_stmts);
                stmts.push(jsast::const_("$nm2", jsast::new(jsast::id("Map"), vec![])));
                let m_loop = vec![jsast::expr_stmt(jsast::method_call(
                    jsast::member(m.clone(), "m"),
                    "forEach",
                    vec![copy_fn],
                ))];
                stmts.extend(wrap_unwind_guard(
                    m_loop,
                    jsast::method_call(
                        jsast::id("Array"),
                        "from",
                        vec![jsast::method_call(jsast::id("$nm2"), "values", vec![])],
                    ),
                    self.helpers,
                    self.refs,
                ));
                stmts.push(jsast::ret(jsast::object_of(vec![
                    ("m", jsast::id("$nm2")),
                    ("d", jsast::null()),
                    ("size", jsast::member(m, "size")),
                ])));
            }
            return Ok(stmts);
        }

        let (mut copy_body, entry_clone) = build_clone_entry(jsast::id("$nv"), self.refs)?;
        copy_body.push(jsast::expr_stmt(jsast::method_call(
            jsast::id("$nm2"),
            "set",
            vec![jsast::id("$nk"), entry_clone],
        )));
        let copy_fn = jsast::arrow_block(vec!["$nv".to_owned(), "$nk".to_owned()], copy_body);
        let mut stmts = vec![jsast::const_("$nm2", jsast::new(jsast::id("Map"), vec![]))];
        let clone_loop = vec![jsast::expr_stmt(jsast::method_call(
            recv,
            "forEach",
            vec![copy_fn],
        ))];
        stmts.extend(wrap_unwind_guard(
            clone_loop,
            jsast::method_call(
                jsast::id("Array"),
                "from",
                vec![jsast::method_call(jsast::id("$nm2"), "values", vec![])],
            ),
            self.helpers,
            self.refs,
        ));
        stmts.push(jsast::ret(jsast::id("$nm2")));
        Ok(stmts)
    }

    fn emit_len_or_capacity(&mut self, op: MapOp) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        match op {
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
                let map_expr = if self.adaptive_str {
                    bind_receiver(recv, recv_is_ident, &mut stmts)
                } else {
                    recv
                };
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(map_expr.clone(), "size"),
                            jsast::id("$native1"),
                        ),
                        jsast::num(HASH_MAX_ITEMS_32),
                    ),
                    vec![jsast::expr_stmt(emit_rt_call(
                        self.helpers,
                        ShimHelper::CapOverflow,
                        vec![],
                    ))],
                ));
                if self.adaptive_str {
                    stmts.push(jsast::if_(
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::member(map_expr.clone(), "d"),
                                jsast::null(),
                            ),
                            jsast::binary(
                                BinOp::Ge,
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::member(map_expr.clone(), "size"),
                                    jsast::id("$native1"),
                                ),
                                jsast::num(ADAPTIVE_STR_PROMOTE_THRESHOLD),
                            ),
                        ),
                        emit_adaptive_promote_stmts(map_expr, self.is_set()),
                    ));
                }
                stmts.push(jsast::ret_void());
                Ok(stmts)
            }
            _ => unreachable!("dispatched by emit()"),
        }
    }

    fn emit_clear_or_drop(&mut self, op: MapOp) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        crate::lower::semantic_ops::legality_unit_return(cx)?;
        let clear_map = op == MapOp::Clear;
        if self.validated.trivially_nonthrowing_drop {
            if clear_map {
                let (recv, recv_is_ident) = receiver_access(cx)?;
                if self.adaptive_str {
                    let mut stmts = Vec::new();
                    let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
                    stmts.extend(emit_adaptive_clear_stmts(map_expr));
                    stmts.push(jsast::ret_void());
                    return Ok(stmts);
                }
                return Ok(vec![
                    jsast::expr_stmt(jsast::method_call(recv, "clear", vec![])),
                    jsast::ret_void(),
                ]);
            }
            return Ok(vec![jsast::ret_void()]);
        }
        let Some((_, v_desc)) = self.validated.val else {
            return Err(SemanticDecline::UnknownElementLayout);
        };
        let glue = cx
            .element_glue
            .ok_or(SemanticDecline::ElementDropRequired)?;
        let (recv, recv_is_ident) = receiver_access(cx)?;
        Ok(self.emit_drop_values_loop(recv, recv_is_ident, v_desc, glue, clear_map))
    }

    fn emit_contains_key(&mut self) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
            return Err(SemanticDecline::WrongReturnType);
        }
        let (setup, key) = emit_key(
            &lookup_key_lowering_for_validated(cx, self.validated)?,
            self.helpers,
        );
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let mut stmts = Vec::new();
        if let Some(s) = setup {
            stmts.push(s);
        }
        if self.adaptive_str {
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            stmts.push(jsast::const_("$nmk", key));
            stmts.push(jsast::ret(emit_adaptive_has(map_expr, jsast::id("$nmk"))));
        } else {
            stmts.push(jsast::ret(jsast::method_call(recv, "has", vec![key])));
        }
        Ok(stmts)
    }

    fn emit_get(&mut self, mutable: bool) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let Some((_, v_desc)) = self.validated.val else {
            return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
        };
        let (none_idx, some_idx, some_field) = option_layout(
            cx,
            ExpectedOptionPayload::Ref {
                pointee: v_desc.id,
                mutable,
            },
        )?;
        let (setup, key) = emit_key(
            &lookup_key_lowering_for_validated(cx, self.validated)?,
            self.helpers,
        );
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let val_is_zst = self.val_is_zst();
        if mutable && self.values.is_unboxed() && !val_is_zst && !v_desc.js.is_indirect {
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_("$nmk", key));
            let probe_expr = if self.adaptive_str {
                emit_adaptive_get(map_expr.clone(), jsast::id("$nmk"))
            } else {
                jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")])
            };
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, probe_expr, jsast::undefined()),
                vec![jsast::ret(none_expr(cx, none_idx)?)],
            ));
            let (proxy_stmts, payload) =
                self.emit_unboxed_mut_slot_ref(map_expr, jsast::id("$nmk"), None);
            stmts.extend(proxy_stmts);
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            return Ok(stmts);
        }
        let payload = tier2_val_ref(jsast::id("$nmv"), v_desc, self.values, self.cfg);
        let mut stmts = Vec::new();
        if let Some(s) = setup {
            stmts.push(s);
        }
        if self.adaptive_str {
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            stmts.push(jsast::const_("$nmk", key));
            stmts.push(jsast::const_(
                "$nmv",
                emit_adaptive_get(map_expr, jsast::id("$nmk")),
            ));
        } else {
            stmts.push(jsast::const_(
                "$nmv",
                jsast::method_call(recv, "get", vec![key]),
            ));
        }
        stmts.push(jsast::ret(jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::id("$nmv"), jsast::undefined()),
            none_expr(cx, none_idx)?,
            some_expr(cx, some_idx, some_field, payload)?,
        )));
        Ok(stmts)
    }

    fn emit_get_key_value(&mut self) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let Some((_, v_desc)) = self.validated.val else {
            return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
        };
        let (none_idx, some_idx, some_field) = option_layout(
            cx,
            ExpectedOptionPayload::RefPair {
                first: self.validated.k_sig_ty(cx.table),
                second: v_desc.id,
            },
        )?;
        let (setup, key) = emit_key(
            &lookup_key_lowering_for_validated(cx, self.validated)?,
            self.helpers,
        );
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let mut stmts = Vec::new();
        if let Some(s) = setup {
            stmts.push(s);
        }
        stmts.push(jsast::const_("$nmk", key));
        let val_expr = if self.adaptive_str {
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            emit_adaptive_get(map_expr, jsast::id("$nmk"))
        } else {
            jsast::method_call(recv, "get", vec![jsast::id("$nmk")])
        };
        stmts.push(jsast::const_("$nmv", val_expr));
        stmts.push(jsast::if_(
            jsast::binary(BinOp::StrictEq, jsast::id("$nmv"), jsast::undefined()),
            vec![jsast::ret(none_expr(cx, none_idx)?)],
        ));
        let k_ref = tier2_key_ref(
            cx,
            jsast::id("$nmk"),
            jsast::id("$nmv"),
            self.validated,
            self.cfg,
        )?;
        let v_ref = tier2_val_ref(jsast::id("$nmv"), v_desc, self.values, self.cfg);
        stmts.push(jsast::ret(some_expr(
            cx,
            some_idx,
            some_field,
            jsast::array(vec![k_ref, v_ref]),
        )?));
        Ok(stmts)
    }

    fn emit_insert_set(&mut self) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
            return Err(SemanticDecline::WrongReturnType);
        }
        let (setup, key) = emit_key(
            &owned_key_lowering_for_validated(cx, self.validated)?,
            self.helpers,
        );
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let mut stmts = Vec::new();
        let set_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
        if let Some(s) = setup {
            stmts.push(s);
        }
        if self.adaptive_str {
            stmts.push(jsast::const_("$nmk", key));
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(set_expr.clone(), "d"),
                    jsast::null(),
                ),
                vec![
                    jsast::if_(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::index(jsast::member(set_expr.clone(), "d"), jsast::id("$nmk")),
                            jsast::undefined(),
                        ),
                        vec![jsast::ret(jsast::boolean(false))],
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(
                            jsast::member(set_expr.clone(), "d"),
                            jsast::id("$nmk"),
                        ),
                        jsast::num(1),
                    ),
                    jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::AssignTarget::member(set_expr.clone(), "size"),
                        jsast::num(1),
                    )),
                    jsast::ret(jsast::boolean(true)),
                ],
            ));
            stmts.push(jsast::if_(
                jsast::method_call(
                    jsast::member(set_expr.clone(), "m"),
                    "has",
                    vec![jsast::id("$nmk")],
                ),
                vec![jsast::ret(jsast::boolean(false))],
            ));
            stmts.push(jsast::expr_stmt(jsast::method_call(
                jsast::member(set_expr.clone(), "m"),
                "add",
                vec![jsast::id("$nmk")],
            )));
            stmts.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::AssignTarget::member(set_expr.clone(), "size"),
                jsast::num(1),
            )));
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::Ge,
                    jsast::member(set_expr.clone(), "size"),
                    jsast::num(ADAPTIVE_STR_PROMOTE_THRESHOLD),
                ),
                emit_adaptive_promote_stmts(set_expr, true),
            ));
            stmts.push(jsast::ret(jsast::boolean(true)));
            return Ok(stmts);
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

    fn emit_insert_map(&mut self) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let Some((_, v_desc)) = self.validated.val else {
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
            &owned_key_lowering_for_validated(cx, self.validated)?,
            self.helpers,
        );
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let mut stmts = Vec::new();
        let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
        if let Some(s) = setup {
            stmts.push(s);
        }
        stmts.push(jsast::const_("$nmk", key));
        let val_is_zst = self.val_is_zst();
        if self.cfg.preserve_key {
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
            let probe = if self.adaptive_str {
                emit_adaptive_get(map_expr.clone(), jsast::id("$nmk"))
            } else {
                jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")])
            };
            stmts.push(jsast::const_("$nmp", probe));
            let pair_expr = jsast::array(vec![insert_val.clone(), jsast::id("$native1")]);
            let mut miss_stmts = if self.adaptive_str {
                emit_adaptive_set_new_key_stmts(map_expr, jsast::id("$nmk"), pair_expr)
            } else {
                vec![jsast::expr_stmt(jsast::method_call(
                    map_expr,
                    "set",
                    vec![jsast::id("$nmk"), pair_expr],
                ))]
            };
            if self.validated.trivially_nonthrowing_drop {
                miss_stmts.push(jsast::if_(unused_result_cond(), vec![jsast::ret_void()]));
            }
            miss_stmts.push(jsast::ret(none_expr(cx, none_idx)?));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                miss_stmts,
            ));
            if self.validated.trivially_nonthrowing_drop {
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
        let store_direct = val_is_zst || v_desc.js.is_indirect || self.values.is_unboxed();
        let insert_val_expr = if val_is_zst {
            jsast::num(0)
        } else {
            jsast::id("$native2")
        };
        if self.validated.trivially_nonthrowing_drop && !self.adaptive_str {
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
        let probe = if self.adaptive_str {
            emit_adaptive_get(map_expr.clone(), jsast::id("$nmk"))
        } else {
            jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")])
        };
        stmts.push(jsast::const_("$nmp", probe));
        if store_direct {
            if self.adaptive_str {
                let mut miss_stmts = emit_adaptive_set_new_key_stmts(
                    map_expr.clone(),
                    jsast::id("$nmk"),
                    insert_val_expr.clone(),
                );
                miss_stmts.push(jsast::ret(none_expr(cx, none_idx)?));
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                    miss_stmts,
                ));
                stmts.push(jsast::if_else(
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(map_expr.clone(), "d"),
                        jsast::null(),
                    ),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::index(
                            jsast::member(map_expr.clone(), "d"),
                            jsast::id("$nmk"),
                        ),
                        insert_val_expr.clone(),
                    )],
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::member(map_expr, "m"),
                        "set",
                        vec![jsast::id("$nmk"), insert_val_expr],
                    ))],
                ));
                let old_payload = if val_is_zst {
                    jsast::undefined()
                } else {
                    jsast::id("$nmp")
                };
                stmts.push(jsast::ret(some_expr(
                    cx,
                    some_idx,
                    some_field,
                    old_payload,
                )?));
            } else {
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
            }
        } else {
            let mut miss_stmts = if self.adaptive_str {
                emit_adaptive_set_new_key_stmts(
                    map_expr,
                    jsast::id("$nmk"),
                    jsast::array(vec![jsast::id("$native2")]),
                )
            } else {
                vec![jsast::expr_stmt(jsast::method_call(
                    map_expr,
                    "set",
                    vec![jsast::id("$nmk"), jsast::array(vec![jsast::id("$native2")])],
                ))]
            };
            miss_stmts.push(jsast::ret(none_expr(cx, none_idx)?));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                miss_stmts,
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

    fn emit_remove_set(&mut self) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
            return Err(SemanticDecline::WrongReturnType);
        }
        let (setup, key) = emit_key(
            &lookup_key_lowering_for_validated(cx, self.validated)?,
            self.helpers,
        );
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let mut stmts = Vec::new();
        if let Some(s) = setup {
            stmts.push(s);
        }
        if self.adaptive_str {
            let set_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            stmts.push(jsast::const_("$nmk", key));
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(set_expr.clone(), "d"),
                    jsast::null(),
                ),
                vec![
                    jsast::if_(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::index(jsast::member(set_expr.clone(), "d"), jsast::id("$nmk")),
                            jsast::undefined(),
                        ),
                        vec![jsast::ret(jsast::boolean(false))],
                    ),
                    jsast::expr_stmt(jsast::method_call(
                        jsast::id("Reflect"),
                        "deleteProperty",
                        vec![jsast::member(set_expr.clone(), "d"), jsast::id("$nmk")],
                    )),
                    jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Sub,
                        jsast::AssignTarget::member(set_expr.clone(), "size"),
                        jsast::num(1),
                    )),
                    jsast::ret(jsast::boolean(true)),
                ],
            ));
            stmts.push(jsast::if_(
                jsast::method_call(
                    jsast::member(set_expr.clone(), "m"),
                    "delete",
                    vec![jsast::id("$nmk")],
                ),
                vec![
                    jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Sub,
                        jsast::AssignTarget::member(set_expr, "size"),
                        jsast::num(1),
                    )),
                    jsast::ret(jsast::boolean(true)),
                ],
            ));
            stmts.push(jsast::ret(jsast::boolean(false)));
            return Ok(stmts);
        }
        stmts.push(jsast::ret(jsast::method_call(recv, "delete", vec![key])));
        Ok(stmts)
    }

    fn emit_remove_map(&mut self) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let Some((_, v_desc)) = self.validated.val else {
            return Err(SemanticDecline::UnknownElementLayout);
        };
        let (none_idx, some_idx, some_field) =
            option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
        let (setup, key) = emit_key(
            &lookup_key_lowering_for_validated(cx, self.validated)?,
            self.helpers,
        );
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let store_direct =
            !self.cfg.preserve_key && (v_desc.js.is_indirect || self.values.is_unboxed());
        let payload = if self.val_is_zst() {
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
        if self.validated.trivially_nonthrowing_drop && !self.adaptive_str {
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
        let probe = if self.adaptive_str {
            emit_adaptive_get(map_expr.clone(), jsast::id("$nmk"))
        } else {
            jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")])
        };
        stmts.push(jsast::const_("$nmp", probe));
        stmts.push(jsast::if_(
            jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
            vec![jsast::ret(none_expr(cx, none_idx)?)],
        ));
        if self.adaptive_str {
            stmts.extend(emit_adaptive_delete_existing_stmts(
                map_expr,
                jsast::id("$nmk"),
            ));
        } else {
            stmts.push(jsast::expr_stmt(jsast::method_call(
                map_expr,
                "delete",
                vec![jsast::id("$nmk")],
            )));
        }
        stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
        Ok(stmts)
    }

    fn emit_remove_entry(&mut self) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let Some((_, v_desc)) = self.validated.val else {
            return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
        };
        let (none_idx, some_idx, some_field) = option_layout(
            cx,
            ExpectedOptionPayload::ValuePair {
                first: self.validated.k_sig_ty(cx.table),
                second: v_desc.id,
            },
        )?;
        let (setup, key) = emit_key(
            &lookup_key_lowering_for_validated(cx, self.validated)?,
            self.helpers,
        );
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let mut stmts = Vec::new();
        let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
        if let Some(s) = setup {
            stmts.push(s);
        }
        stmts.push(jsast::const_("$nmk", key));
        let probe = if self.adaptive_str {
            emit_adaptive_get(map_expr.clone(), jsast::id("$nmk"))
        } else {
            jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")])
        };
        stmts.push(jsast::const_("$nmp", probe));
        stmts.push(jsast::if_(
            jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
            vec![jsast::ret(none_expr(cx, none_idx)?)],
        ));
        if self.adaptive_str {
            stmts.extend(emit_adaptive_delete_existing_stmts(
                map_expr,
                jsast::id("$nmk"),
            ));
        } else {
            stmts.push(jsast::expr_stmt(jsast::method_call(
                map_expr,
                "delete",
                vec![jsast::id("$nmk")],
            )));
        }
        let owned_k = tier2_key_owned(
            cx,
            jsast::id("$nmk"),
            jsast::id("$nmp"),
            self.validated,
            self.cfg,
        )?;
        let owned_v = tier2_val_owned(jsast::id("$nmp"), v_desc, self.values, self.cfg);
        stmts.push(jsast::ret(some_expr(
            cx,
            some_idx,
            some_field,
            jsast::array(vec![owned_k, owned_v]),
        )?));
        Ok(stmts)
    }

    fn emit_entry(&mut self) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        if self.is_set() {
            return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
        }
        let (occ_idx, occ_field, _occ_ty, vac_idx, vac_field, _vac_ty) =
            entry_enum_layout(cx, cx.sig.result)?;
        let (setup, key) = emit_key(
            &owned_key_lowering_for_validated(cx, self.validated)?,
            self.helpers,
        );
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let mut stmts = Vec::new();
        let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
        if let Some(s) = setup {
            stmts.push(s);
        }
        stmts.push(jsast::const_("$nmk", key));
        let probe = if self.adaptive_str {
            emit_adaptive_get(map_expr.clone(), jsast::id("$nmk"))
        } else {
            jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")])
        };
        stmts.push(jsast::const_("$nmv", probe));
        let mut vac_fields = vec![("m", map_expr.clone()), ("k", jsast::id("$nmk"))];
        if self.cfg.preserve_key {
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

    fn emit_iter(&self, op: MapOp) -> Result<Vec<Stmt>, SemanticDecline> {
        let (recv, recv_is_ident) = receiver_access(self.cx)?;
        let mut stmts = Vec::new();
        let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
        let method = if self.is_set() {
            "values"
        } else {
            match op {
                MapOp::Keys | MapOp::IntoKeys if !self.cfg.preserve_key => "keys",
                MapOp::Values | MapOp::ValuesMut | MapOp::IntoValues => "values",
                _ if self.cfg.preserve_key => "values",
                _ => "entries",
            }
        };
        let is_snapshot = self.iter.is_snapshot_for_op(self.kind, op);
        if self.adaptive_str {
            let obj_fn = if self.is_set() {
                "keys"
            } else {
                match method {
                    "keys" => "keys",
                    "values" => "values",
                    _ => "entries",
                }
            };
            let dict_arr = jsast::method_call(
                jsast::id("Object"),
                obj_fn,
                vec![jsast::member(map_expr.clone(), "d")],
            );
            if is_snapshot {
                let arr = jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(map_expr.clone(), "size"),
                        jsast::num(0),
                    ),
                    jsast::array(vec![]),
                    jsast::cond(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::member(map_expr.clone(), "d"),
                            jsast::null(),
                        ),
                        dict_arr,
                        jsast::method_call(
                            jsast::id("Array"),
                            "from",
                            vec![jsast::method_call(
                                jsast::member(map_expr, "m"),
                                method,
                                vec![],
                            )],
                        ),
                    ),
                );
                stmts.push(jsast::ret(jsast::object_of(vec![
                    ("a", arr),
                    ("i", jsast::num(0)),
                ])));
            } else {
                let it = jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(map_expr.clone(), "size"),
                        jsast::num(0),
                    ),
                    jsast::null(),
                    jsast::cond(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::member(map_expr.clone(), "d"),
                            jsast::null(),
                        ),
                        jsast::method_call(dict_arr, "values", vec![]),
                        jsast::method_call(jsast::member(map_expr.clone(), "m"), method, vec![]),
                    ),
                );
                stmts.push(jsast::ret(jsast::object_of(vec![
                    ("it", it),
                    ("n", jsast::member(map_expr, "size")),
                ])));
            }
            return Ok(stmts);
        }
        if is_snapshot {
            let arr = jsast::cond(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(map_expr.clone(), "size"),
                    jsast::num(0),
                ),
                jsast::array(vec![]),
                jsast::method_call(
                    jsast::id("Array"),
                    "from",
                    vec![jsast::method_call(map_expr, method, vec![])],
                ),
            );
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("a", arr),
                ("i", jsast::num(0)),
            ])));
        } else {
            let it = jsast::cond(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(map_expr.clone(), "size"),
                    jsast::num(0),
                ),
                jsast::null(),
                jsast::method_call(map_expr.clone(), method, vec![]),
            );
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("it", it),
                ("n", jsast::member(map_expr, "size")),
            ])));
        }
        Ok(stmts)
    }

    fn emit_unboxed_mut_slot_ref(
        &self,
        map_expr: Expr,
        key_expr: Expr,
        sync_entry_v: Option<Expr>,
    ) -> (Vec<Stmt>, Expr) {
        let null_proto = || jsast::method_call(jsast::id("Object"), "create", vec![jsast::null()]);
        let mut stmts = vec![jsast::const_("$nmd", null_proto())];
        let getter_body = if self.adaptive_str {
            emit_adaptive_get(map_expr.clone(), key_expr.clone())
        } else {
            jsast::method_call(map_expr.clone(), "get", vec![key_expr.clone()])
        };
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::member(jsast::id("$nmd"), "get"),
            jsast::arrow(vec![], getter_body),
        ));
        let setter_fn = if !self.adaptive_str && sync_entry_v.is_none() {
            jsast::arrow(
                vec!["$v".to_owned()],
                jsast::method_call(map_expr, "set", vec![key_expr, jsast::id("$v")]),
            )
        } else {
            let mut set_stmts = Vec::new();
            if let Some(entry_expr) = sync_entry_v {
                set_stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(entry_expr, "v"),
                    jsast::id("$v"),
                ));
            }
            if self.adaptive_str {
                set_stmts.push(jsast::if_else(
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(map_expr.clone(), "d"),
                        jsast::null(),
                    ),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::index(
                            jsast::member(map_expr.clone(), "d"),
                            key_expr.clone(),
                        ),
                        jsast::id("$v"),
                    )],
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::member(map_expr, "m"),
                        "set",
                        vec![key_expr, jsast::id("$v")],
                    ))],
                ));
            } else {
                set_stmts.push(jsast::expr_stmt(jsast::method_call(
                    map_expr,
                    "set",
                    vec![key_expr, jsast::id("$v")],
                )));
            }
            jsast::arrow_block(vec!["$v".to_owned()], set_stmts)
        };
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::member(jsast::id("$nmd"), "set"),
            setter_fn,
        ));
        let slot_obj = jsast::method_call(
            jsast::id("Object"),
            "defineProperty",
            vec![null_proto(), jsast::string("_"), jsast::id("$nmd")],
        );
        (stmts, ptr::slot(slot_obj, jsast::string("_")))
    }
}

fn tier2_val_ref(
    entry_expr: Expr,
    v_desc: &TypeDescriptor,
    values: JsMapValueMode,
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
    } else if values.is_unboxed() {
        ptr::slot(jsast::array(vec![entry_expr]), jsast::num(0))
    } else {
        ptr::slot(entry_expr, jsast::num(0))
    }
}

fn tier2_val_owned(
    entry_expr: Expr,
    v_desc: &TypeDescriptor,
    values: JsMapValueMode,
    cfg: MapLowerConfig,
) -> Expr {
    if v_desc.layout.is_zst() {
        jsast::undefined()
    } else if cfg.preserve_key {
        jsast::index(entry_expr, jsast::num(0))
    } else if v_desc.js.is_indirect || values.is_unboxed() {
        entry_expr
    } else {
        jsast::index(entry_expr, jsast::num(0))
    }
}

fn tier2_key_owned(
    cx: &LowerCx<'_>,
    js_key: Expr,
    entry_expr: Expr,
    validated: &ValidatedCollection<'_>,
    cfg: MapLowerConfig,
) -> Result<Expr, SemanticDecline> {
    if cfg.preserve_key {
        Ok(jsast::index(entry_expr, jsast::num(1)))
    } else {
        emit_decode_owned_key_for_validated(cx, js_key, validated, false)
            .ok_or(SemanticDecline::WrongReturnType)
    }
}

fn tier2_key_ref(
    cx: &LowerCx<'_>,
    js_key: Expr,
    entry_expr: Expr,
    validated: &ValidatedCollection<'_>,
    cfg: MapLowerConfig,
) -> Result<Expr, SemanticDecline> {
    let owned = tier2_key_owned(cx, js_key, entry_expr, validated, cfg)?;
    if validated.k_outer_desc.js.is_indirect {
        Ok(owned)
    } else {
        Ok(ptr::slot(jsast::array(vec![owned]), jsast::num(0)))
    }
}

/// Validates and lowers auxiliary `HashMap` / `HashSet` / `HostHashMap` `Entry` and iterator
/// operations (`OccupiedEntry::*`, `VacantEntry::*`, `Iter::next`, `size_hint`, `len`, `clone`,
/// `default`, `DropGlue`).
#[cfg(test)]
pub(crate) fn rewrite_hash_aux(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    aux_op: HashAuxOp,
    storage: MapStorage,
    cfg: MapLowerConfig,
) -> Result<CollectionRewrite, SemanticDecline> {
    rewrite_hash_aux_with_proofs(
        cx,
        kind,
        map_ty,
        aux_op,
        storage,
        cfg,
        &BTreeSet::new(),
        &MapProofs::default(),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "aux lowering accepts collection descriptor, storage, config, rcfree set, and proofs"
)]
pub(crate) fn rewrite_hash_aux_with_proofs(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    aux_op: HashAuxOp,
    storage: MapStorage,
    cfg: MapLowerConfig,
    committed_rcfree: &BTreeSet<TypeId>,
    proofs: &MapProofs,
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
    let statements = match storage {
        MapStorage::Tier1(layout) => emit_tier1_aux_op(
            cx,
            kind,
            map_ty,
            aux_op,
            layout,
            committed_rcfree,
            proofs,
            &mut helpers,
            &mut refs,
        )?,
        MapStorage::Tier1I64 { val, signed } => emit_tier1_i64_aux_op(
            cx,
            kind,
            map_ty,
            aux_op,
            val,
            signed,
            committed_rcfree,
            proofs,
            &mut helpers,
            &mut refs,
        )?,
        MapStorage::NestedStrMap { values, iter } => {
            let validated =
                validate_collection_desc_with_proofs(cx, kind, map_ty, committed_rcfree, proofs)?;
            NestedStrEmitter {
                cx,
                kind,
                values,
                iter,
                cfg,
                validated: &validated,
                proofs,
                helpers: &mut helpers,
                refs: &mut refs,
            }
            .emit_aux(aux_op)?
        }
        MapStorage::JsMap { values, iter } => {
            let validated =
                validate_collection_desc_with_proofs(cx, kind, map_ty, committed_rcfree, proofs)?;
            CollectionEmitter {
                cx,
                kind,
                values,
                iter,
                adaptive_str: false,
                cfg,
                validated: &validated,
                proofs,
                helpers: &mut helpers,
                refs: &mut refs,
            }
            .emit_tier2_aux(aux_op)?
        }
        MapStorage::AdaptiveStrMap { values, iter } => {
            let validated =
                validate_collection_desc_with_proofs(cx, kind, map_ty, committed_rcfree, proofs)?;
            CollectionEmitter {
                cx,
                kind,
                values,
                iter,
                adaptive_str: true,
                cfg,
                validated: &validated,
                proofs,
                helpers: &mut helpers,
                refs: &mut refs,
            }
            .emit_tier2_aux(aux_op)?
        }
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

impl CollectionEmitter<'_, '_> {
    fn emit_tier2_aux(&mut self, aux_op: HashAuxOp) -> Result<Vec<Stmt>, SemanticDecline> {
        match aux_op {
            HashAuxOp::OccupiedKey
            | HashAuxOp::OccupiedGet
            | HashAuxOp::OccupiedGetMut
            | HashAuxOp::OccupiedIntoMut
            | HashAuxOp::OccupiedInsert
            | HashAuxOp::OccupiedRemove
            | HashAuxOp::OccupiedRemoveEntry => self.emit_tier2_occupied_entry(aux_op),
            HashAuxOp::VacantKey
            | HashAuxOp::VacantIntoKey
            | HashAuxOp::VacantInsert
            | HashAuxOp::VacantInsertEntry
            | HashAuxOp::VacantDrop => self.emit_tier2_vacant_entry(aux_op),
            HashAuxOp::IterSizeHint(_)
            | HashAuxOp::IterLen(_)
            | HashAuxOp::IterClone(_)
            | HashAuxOp::IterDefault(_) => self.emit_tier2_iter_meta(aux_op),
            HashAuxOp::IterDrop(family) => self.emit_tier2_iter_drop(family),
            HashAuxOp::IterNext(family) => self.emit_tier2_iter_next(family),
        }
    }

    fn emit_tier2_occupied_entry(&self, aux_op: HashAuxOp) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let e = receiver();
        match aux_op {
            HashAuxOp::OccupiedKey => {
                let k_ref = tier2_key_ref(
                    cx,
                    jsast::member(e.clone(), "k"),
                    jsast::member(e, "v"),
                    self.validated,
                    self.cfg,
                )?;
                Ok(vec![jsast::ret(k_ref)])
            }
            HashAuxOp::OccupiedGet | HashAuxOp::OccupiedGetMut | HashAuxOp::OccupiedIntoMut => {
                let Some((_, v_desc)) = self.validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                if matches!(
                    aux_op,
                    HashAuxOp::OccupiedGetMut | HashAuxOp::OccupiedIntoMut
                ) && !self.cfg.preserve_key
                    && self.values.is_unboxed()
                    && !v_desc.layout.is_zst()
                    && !v_desc.js.is_indirect
                {
                    let mut stmts = vec![
                        jsast::const_("$nmm", jsast::member(e.clone(), "m")),
                        jsast::const_("$nmk", jsast::member(e.clone(), "k")),
                    ];
                    let sync_entry = (aux_op == HashAuxOp::OccupiedGetMut).then_some(e);
                    let (proxy_stmts, slot_expr) = self.emit_unboxed_mut_slot_ref(
                        jsast::id("$nmm"),
                        jsast::id("$nmk"),
                        sync_entry,
                    );
                    stmts.extend(proxy_stmts);
                    stmts.push(jsast::ret(slot_expr));
                    return Ok(stmts);
                }
                Ok(vec![jsast::ret(tier2_val_ref(
                    jsast::member(e, "v"),
                    v_desc,
                    self.values,
                    self.cfg,
                ))])
            }
            HashAuxOp::OccupiedInsert => {
                let Some((_, v_desc)) = self.validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                if v_desc.layout.is_zst() {
                    return Ok(vec![jsast::ret(jsast::undefined())]);
                }
                if self.cfg.preserve_key || (!v_desc.js.is_indirect && !self.values.is_unboxed()) {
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
                    let set_stmt = if self.adaptive_str {
                        let m_expr = jsast::member(e.clone(), "m");
                        jsast::if_else(
                            jsast::binary(
                                BinOp::StrictNe,
                                jsast::member(m_expr.clone(), "d"),
                                jsast::null(),
                            ),
                            vec![jsast::assign_stmt(
                                jsast::AssignTarget::index(
                                    jsast::member(m_expr.clone(), "d"),
                                    jsast::member(e.clone(), "k"),
                                ),
                                jsast::id("$native1"),
                            )],
                            vec![jsast::expr_stmt(jsast::method_call(
                                jsast::member(m_expr, "m"),
                                "set",
                                vec![jsast::member(e.clone(), "k"), jsast::id("$native1")],
                            ))],
                        )
                    } else {
                        jsast::expr_stmt(jsast::method_call(
                            jsast::member(e.clone(), "m"),
                            "set",
                            vec![jsast::member(e.clone(), "k"), jsast::id("$native1")],
                        ))
                    };
                    Ok(vec![
                        jsast::const_("$nmo", jsast::member(e.clone(), "v")),
                        jsast::assign_stmt(
                            jsast::AssignTarget::member(e, "v"),
                            jsast::id("$native1"),
                        ),
                        set_stmt,
                        jsast::ret(jsast::id("$nmo")),
                    ])
                }
            }
            HashAuxOp::OccupiedRemove | HashAuxOp::OccupiedRemoveEntry => {
                let Some((_, v_desc)) = self.validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                let owned_v =
                    tier2_val_owned(jsast::member(e.clone(), "v"), v_desc, self.values, self.cfg);
                let ret_expr = if aux_op == HashAuxOp::OccupiedRemoveEntry {
                    let owned_k = tier2_key_owned(
                        cx,
                        jsast::member(e.clone(), "k"),
                        jsast::member(e.clone(), "v"),
                        self.validated,
                        self.cfg,
                    )?;
                    jsast::array(vec![owned_k, owned_v])
                } else {
                    owned_v
                };
                let mut stmts = if self.adaptive_str {
                    emit_adaptive_delete_existing_stmts(
                        jsast::member(e.clone(), "m"),
                        jsast::member(e, "k"),
                    )
                } else {
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::member(e.clone(), "m"),
                        "delete",
                        vec![jsast::member(e, "k")],
                    ))]
                };
                stmts.push(jsast::ret(ret_expr));
                Ok(stmts)
            }
            _ => unreachable!("dispatched by emit_tier2_aux"),
        }
    }

    fn emit_tier2_vacant_entry(&self, aux_op: HashAuxOp) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let e = receiver();
        match aux_op {
            HashAuxOp::VacantKey => {
                let owned = if self.cfg.preserve_key {
                    jsast::member(e, "rk")
                } else {
                    emit_decode_owned_key_for_validated(
                        cx,
                        jsast::member(e, "k"),
                        self.validated,
                        false,
                    )
                    .ok_or(SemanticDecline::WrongReturnType)?
                };
                let k_ref = if self.validated.k_outer_desc.js.is_indirect {
                    owned
                } else {
                    ptr::slot(jsast::array(vec![owned]), jsast::num(0))
                };
                Ok(vec![jsast::ret(k_ref)])
            }
            HashAuxOp::VacantIntoKey => {
                let owned = if self.cfg.preserve_key {
                    jsast::member(e, "rk")
                } else {
                    emit_decode_owned_key_for_validated(
                        cx,
                        jsast::member(e, "k"),
                        self.validated,
                        false,
                    )
                    .ok_or(SemanticDecline::WrongReturnType)?
                };
                Ok(vec![jsast::ret(owned)])
            }
            HashAuxOp::VacantInsert | HashAuxOp::VacantInsertEntry => {
                let Some((_, v_desc)) = self.validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                let stored = if self.cfg.preserve_key {
                    let v_expr = if v_desc.layout.is_zst() {
                        jsast::num(0)
                    } else {
                        jsast::id("$native1")
                    };
                    jsast::array(vec![v_expr, jsast::member(e.clone(), "rk")])
                } else if v_desc.layout.is_zst() {
                    jsast::num(0)
                } else if v_desc.js.is_indirect || self.values.is_unboxed() {
                    jsast::id("$native1")
                } else {
                    jsast::array(vec![jsast::id("$native1")])
                };
                let mut stmts = vec![
                    jsast::const_("$nmm", jsast::member(e.clone(), "m")),
                    jsast::const_("$nmk", jsast::member(e, "k")),
                    jsast::const_("$nv", stored),
                ];
                if self.adaptive_str {
                    stmts.extend(emit_adaptive_set_new_key_stmts(
                        jsast::id("$nmm"),
                        jsast::id("$nmk"),
                        jsast::id("$nv"),
                    ));
                } else {
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        jsast::id("$nmm"),
                        "set",
                        vec![jsast::id("$nmk"), jsast::id("$nv")],
                    )));
                }
                if aux_op == HashAuxOp::VacantInsertEntry {
                    stmts.push(jsast::ret(jsast::object_of(vec![
                        ("m", jsast::id("$nmm")),
                        ("k", jsast::id("$nmk")),
                        ("v", jsast::id("$nv")),
                    ])));
                } else if !self.cfg.preserve_key
                    && self.values.is_unboxed()
                    && !v_desc.layout.is_zst()
                    && !v_desc.js.is_indirect
                {
                    let (proxy_stmts, slot_expr) =
                        self.emit_unboxed_mut_slot_ref(jsast::id("$nmm"), jsast::id("$nmk"), None);
                    stmts.extend(proxy_stmts);
                    stmts.push(jsast::ret(slot_expr));
                } else {
                    stmts.push(jsast::ret(tier2_val_ref(
                        jsast::id("$nv"),
                        v_desc,
                        self.values,
                        self.cfg,
                    )));
                }
                Ok(stmts)
            }
            HashAuxOp::VacantDrop => {
                // Only trivially non-throwing key drops are admitted when `VacantEntry` may drop.
                if !crate::lower::semantic_ops::drop::element_drop_is_trivially_nonthrowing(
                    cx.table,
                    cx.interns,
                    self.validated.k_desc.id,
                ) {
                    return Err(SemanticDecline::ElementHasOwnDrop);
                }
                Ok(vec![jsast::ret_void()])
            }
            _ => unreachable!("dispatched by emit_tier2_aux"),
        }
    }

    fn emit_tier2_iter_meta(&self, aux_op: HashAuxOp) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let e = receiver();
        let rem_expr = |e: Expr, family: HashIterFamily| {
            if self.iter.is_snapshot_for(family) {
                jsast::binary(
                    BinOp::Sub,
                    jsast::member(jsast::member(e.clone(), "a"), "length"),
                    jsast::member(e, "i"),
                )
            } else {
                jsast::member(e, "n")
            }
        };
        match aux_op {
            HashAuxOp::IterSizeHint(family) => {
                let (hi_ty, some_idx, some_field) = size_hint_layout(cx)?;
                let hi_some = some_expr_for(cx, hi_ty, some_idx, some_field, jsast::id("$nl"))?;
                Ok(vec![
                    jsast::const_("$nl", rem_expr(e, family)),
                    jsast::ret(jsast::array(vec![jsast::id("$nl"), hi_some])),
                ])
            }
            HashAuxOp::IterLen(family) => {
                check_usize_return(cx)?;
                Ok(vec![jsast::ret(rem_expr(e, family))])
            }
            HashAuxOp::IterClone(family) => {
                if !self.iter.is_snapshot_for(family) {
                    return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
                }
                Ok(vec![jsast::ret(jsast::object_of(vec![
                    ("a", jsast::member(e.clone(), "a")),
                    ("i", jsast::member(e, "i")),
                ]))])
            }
            HashAuxOp::IterDefault(family) => {
                if self.iter.is_snapshot_for(family) {
                    Ok(vec![jsast::ret(jsast::object_of(vec![
                        ("a", jsast::array(vec![])),
                        ("i", jsast::num(0)),
                    ]))])
                } else {
                    Ok(vec![jsast::ret(jsast::object_of(vec![
                        ("it", jsast::null()),
                        ("n", jsast::num(0)),
                    ]))])
                }
            }
            _ => unreachable!("dispatched by emit_tier2_aux"),
        }
    }

    fn emit_tier2_iter_drop(
        &mut self,
        family: HashIterFamily,
    ) -> Result<Vec<Stmt>, SemanticDecline> {
        if !matches!(
            family,
            HashIterFamily::MapIntoIter | HashIterFamily::MapIntoValues
        ) || self.validated.trivially_nonthrowing_drop
        {
            return Ok(vec![jsast::ret_void()]);
        }
        let Some((_, v_desc)) = self.validated.val else {
            return Err(SemanticDecline::UnknownElementLayout);
        };
        let glue = self
            .cx
            .element_glue
            .ok_or(SemanticDecline::ElementDropRequired)?;
        self.refs.insert(glue.clone());
        let e = receiver();
        let preserve_key = self.cfg.preserve_key;
        let unboxed_values = self.values.is_unboxed();
        let is_val_only = family == HashIterFamily::MapIntoValues || preserve_key;
        let mut stmts = Vec::new();
        if self.iter.is_snapshot_for(family) {
            stmts.push(jsast::const_("$nma", jsast::member(e.clone(), "a")));
            stmts.push(jsast::let_("$nmi", jsast::member(e, "i")));
        } else {
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(e.clone(), "n"),
                    jsast::num(0),
                ),
                vec![jsast::ret_void()],
            ));
            stmts.push(jsast::const_(
                "$nma",
                jsast::method_call(jsast::id("Array"), "from", vec![jsast::member(e, "it")]),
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
                if preserve_key {
                    jsast::index(raw, jsast::num(0))
                } else {
                    raw
                }
            } else if unboxed_values {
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
                    jsast::const_("$nmr", jsast::index(jsast::id("$nma"), jsast::id("$nmi"))),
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
                        self.helpers,
                        ShimHelper::JsAbort,
                        vec![jsast::string("panic in a destructor during cleanup")],
                    ))],
                },
                jsast::throw(jsast::id("$nme")),
            ],
        });
        stmts.push(jsast::ret_void());
        Ok(stmts)
    }

    fn emit_tier2_iter_next(&self, family: HashIterFamily) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let expected = self.expected_iter_next_payload(family)?;
        let (none_idx, some_idx, some_field) = option_layout(cx, expected)?;
        let e = receiver();
        let mut stmts = Vec::new();
        let is_snapshot = self.iter.is_snapshot_for(family);
        let direct_snapshot_key_slot = is_snapshot
            && !self.cfg.preserve_key
            && self.validated.k_kind == KeyKind::Primitive
            && !self.validated.k_outer_desc.js.is_indirect
            && matches!(
                family,
                HashIterFamily::HostKeys | HashIterFamily::MapKeys | HashIterFamily::SetIter
            );
        let raw_item = if is_snapshot {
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
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(e.clone(), "n"),
                    jsast::num(0),
                ),
                vec![jsast::ret(none_expr(cx, none_idx)?)],
            ));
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
        let payload =
            self.emit_tier2_iter_next_payload(family, raw_item, direct_snapshot_key_slot)?;
        stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
        Ok(stmts)
    }

    fn expected_iter_next_payload(
        &self,
        family: HashIterFamily,
    ) -> Result<ExpectedOptionPayload, SemanticDecline> {
        // `HostHashMap::{iter,iter_mut,keys}` yield `&K::Class` (where `K::Class` is `str`
        // for `String`/`&str`, and `K` itself for primitive keys).
        let host_k_class_ty = || -> Result<TypeId, SemanticDecline> {
            if matches!(
                self.validated.k_kind,
                KeyKind::OwnedString | KeyKind::StrRef
            ) {
                self.cx
                    .table
                    .iter()
                    .find(|d| d.kind == TypeKind::Str)
                    .map(|d| d.id)
                    .ok_or(SemanticDecline::WrongReturnType)
            } else {
                Ok(self.validated.k_desc.id)
            }
        };
        let val_id = || -> Result<TypeId, SemanticDecline> {
            self.validated
                .val
                .map(|(_, d)| d.id)
                .ok_or(SemanticDecline::UnknownElementLayout)
        };
        Ok(match family {
            HashIterFamily::HostIter => ExpectedOptionPayload::RefPair {
                first: host_k_class_ty()?,
                second: val_id()?,
            },
            HashIterFamily::HostIterMut => ExpectedOptionPayload::RefMutPair {
                first: host_k_class_ty()?,
                second: val_id()?,
            },
            HashIterFamily::HostKeys => ExpectedOptionPayload::Ref {
                pointee: host_k_class_ty()?,
                mutable: false,
            },
            HashIterFamily::MapIter => ExpectedOptionPayload::RefPair {
                first: self.validated.k_sig_ty(self.cx.table),
                second: val_id()?,
            },
            HashIterFamily::MapIterMut => ExpectedOptionPayload::RefMutPair {
                first: self.validated.k_sig_ty(self.cx.table),
                second: val_id()?,
            },
            HashIterFamily::MapKeys | HashIterFamily::SetIter => ExpectedOptionPayload::Ref {
                pointee: self.validated.k_sig_ty(self.cx.table),
                mutable: false,
            },
            HashIterFamily::MapValues => ExpectedOptionPayload::Ref {
                pointee: val_id()?,
                mutable: false,
            },
            HashIterFamily::MapValuesMut => ExpectedOptionPayload::Ref {
                pointee: val_id()?,
                mutable: true,
            },
            HashIterFamily::MapIntoIter => ExpectedOptionPayload::ValuePair {
                first: self.validated.k_sig_ty(self.cx.table),
                second: val_id()?,
            },
            HashIterFamily::MapIntoKeys | HashIterFamily::SetIntoIter => {
                ExpectedOptionPayload::Value(self.validated.k_sig_ty(self.cx.table))
            }
            HashIterFamily::MapIntoValues => ExpectedOptionPayload::Value(val_id()?),
        })
    }

    fn emit_tier2_iter_next_payload(
        &self,
        family: HashIterFamily,
        raw_item: Expr,
        direct_snapshot_key_slot: bool,
    ) -> Result<Expr, SemanticDecline> {
        let cx = self.cx;
        let values = self.values;
        let iter = self.iter;
        let cfg = self.cfg;
        let validated = self.validated;
        Ok(match family {
            HashIterFamily::HostIter | HashIterFamily::HostIterMut => {
                let (_, v_desc) = validated.val.expect("checked above");
                let is_host_str_key =
                    matches!(validated.k_kind, KeyKind::OwnedString | KeyKind::StrRef);
                if is_host_str_key && cx.str_repr.is_fat() {
                    return Err(SemanticDecline::WrongReturnType);
                }
                // When `iter == JsMapIterMode::Live`, `$ne` is a fresh unshared `[key, val]` pair
                // from `Map.prototype.entries().next()`. If `K::Class` is `str` (direct JS string)
                // and `V` is indirect, `$ne` is already `[&str, &V]` / `[&str, &mut V]`.
                if is_host_str_key && v_desc.js.is_indirect && !iter.is_snapshot_for(family) {
                    raw_item
                } else {
                    let k_raw = jsast::index(raw_item.clone(), jsast::num(0));
                    let v_raw = jsast::index(raw_item.clone(), jsast::num(1));
                    let k_ref = if is_host_str_key {
                        k_raw
                    } else if !cfg.preserve_key
                        && validated.k_kind == KeyKind::Primitive
                        && !validated.k_outer_desc.js.is_indirect
                    {
                        // Reuse `$ne` (`[k, v]`) at index 0 as the immutable `&K` slot backing
                        // array instead of allocating an extra `[k]` wrapper per entry.
                        ptr::slot(raw_item.clone(), jsast::num(0))
                    } else {
                        tier2_key_ref(cx, k_raw, v_raw.clone(), validated, cfg)?
                    };
                    let v_ref = if !cfg.preserve_key
                        && values.is_unboxed()
                        && !v_desc.js.is_indirect
                        && !v_desc.layout.is_zst()
                    {
                        ptr::slot(raw_item, jsast::num(1))
                    } else {
                        tier2_val_ref(v_raw, v_desc, values, cfg)
                    };
                    jsast::array(vec![k_ref, v_ref])
                }
            }
            HashIterFamily::HostKeys => {
                if matches!(validated.k_kind, KeyKind::OwnedString | KeyKind::StrRef) {
                    if cx.str_repr.is_fat() {
                        return Err(SemanticDecline::WrongReturnType);
                    }
                    raw_item
                } else if direct_snapshot_key_slot {
                    ptr::slot(jsast::id("$na"), jsast::id("$ni"))
                } else {
                    tier2_key_ref(cx, raw_item, jsast::undefined(), validated, cfg)?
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
                    && !validated.k_outer_desc.js.is_indirect
                {
                    ptr::slot(raw_item.clone(), jsast::num(0))
                } else {
                    tier2_key_ref(cx, k_js, v_entry.clone(), validated, cfg)?
                };
                let v_ref = if !cfg.preserve_key
                    && values.is_unboxed()
                    && !v_desc.js.is_indirect
                    && !v_desc.layout.is_zst()
                {
                    ptr::slot(raw_item, jsast::num(1))
                } else {
                    tier2_val_ref(v_entry, v_desc, values, cfg)
                };
                jsast::array(vec![k_ref, v_ref])
            }
            HashIterFamily::MapKeys | HashIterFamily::SetIter => {
                if direct_snapshot_key_slot {
                    ptr::slot(jsast::id("$na"), jsast::id("$ni"))
                } else if cfg.preserve_key {
                    tier2_key_ref(cx, jsast::undefined(), raw_item, validated, cfg)?
                } else {
                    tier2_key_ref(cx, raw_item, jsast::undefined(), validated, cfg)?
                }
            }
            HashIterFamily::MapValues | HashIterFamily::MapValuesMut => {
                let (_, v_desc) = validated.val.expect("checked above");
                tier2_val_ref(raw_item, v_desc, values, cfg)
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
                let owned_k = tier2_key_owned(cx, k_js, v_entry.clone(), validated, cfg)?;
                let owned_v = tier2_val_owned(v_entry, v_desc, values, cfg);
                jsast::array(vec![owned_k, owned_v])
            }
            HashIterFamily::MapIntoKeys | HashIterFamily::SetIntoIter => {
                if cfg.preserve_key {
                    tier2_key_owned(cx, jsast::undefined(), raw_item, validated, cfg)?
                } else {
                    tier2_key_owned(cx, raw_item, jsast::undefined(), validated, cfg)?
                }
            }
            HashIterFamily::MapIntoValues => {
                let (_, v_desc) = validated.val.expect("checked above");
                tier2_val_owned(raw_item, v_desc, values, cfg)
            }
        })
    }
}

// ---------------------------------------------------------------------------
// 2-level nested JS `Map<string, Map<string, V>>` (or `Map<string, Set<string>>`)
// for `(String, String)` / `(&str, &str)` / `(String, &str)` / `(&str, String)` keys.
// Backing object: `{ m: new Map(), size: 0 }` (carries `.size` for `value/clone.rs`).
// ---------------------------------------------------------------------------

struct NestedStrEmitter<'a, 'b> {
    cx: &'b LowerCx<'a>,
    kind: NativeCollectionKind,
    values: JsMapValueMode,
    iter: JsMapIterMode,
    cfg: MapLowerConfig,
    validated: &'b ValidatedCollection<'a>,
    proofs: &'b MapProofs,
    helpers: &'b mut BTreeSet<ShimHelper>,
    refs: &'b mut BTreeSet<JsName>,
}

impl<'a, 'b> NestedStrEmitter<'a, 'b> {
    fn is_set(&self) -> bool {
        self.kind == NativeCollectionKind::StdHashSet
    }

    fn val_is_zst(&self) -> bool {
        self.validated.val.is_none_or(|(_, d)| d.layout.is_zst())
    }

    fn new_carrier() -> Expr {
        jsast::object_of(vec![
            ("m", jsast::new(jsast::id("Map"), vec![])),
            ("size", jsast::num(0)),
        ])
    }

    fn decode_str_pair_elem(
        &self,
        elem: StrPairElem,
        js_str: Expr,
    ) -> Result<Expr, SemanticDecline> {
        match elem {
            StrPairElem::StrRef if !self.cx.str_repr.is_fat() => Ok(js_str),
            StrPairElem::OwnedString if self.cx.native_string_enabled => {
                Ok(jsast::object_of(vec![
                    ("s", js_str.clone()),
                    ("cap", jsast::member(js_str, "length")),
                ]))
            }
            _ => Err(SemanticDecline::WrongReturnType),
        }
    }

    fn decode_str_pair_tuple(
        &self,
        k0_expr: Expr,
        k1_expr: Expr,
        entry_expr: Option<Expr>,
    ) -> Result<Expr, SemanticDecline> {
        if self.cfg.preserve_key {
            let entry = entry_expr.ok_or(SemanticDecline::WrongReturnType)?;
            return Ok(jsast::index(entry, jsast::num(1)));
        }
        let KeyKind::StrPair { a, b } = self.validated.k_kind else {
            return Err(SemanticDecline::WrongReturnType);
        };
        Ok(jsast::array(vec![
            self.decode_str_pair_elem(a, k0_expr)?,
            self.decode_str_pair_elem(b, k1_expr)?,
        ]))
    }

    fn validate_config(&self, op: MapOp) -> Result<(), SemanticDecline> {
        let KeyKind::StrPair { .. } = self.validated.k_kind else {
            return Err(SemanticDecline::WrongArgumentType(1));
        };
        if self.cfg.preserve_key && (self.is_set() || self.values.is_unboxed()) {
            return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
        }
        if let Some((raw_v_ty, v_desc)) = self.validated.val {
            if !v_desc.layout.is_zst() {
                if self.values.is_unboxed()
                    && !v_desc.js.is_indirect
                    && !value_is_provably_non_undefined(self.cx.table, raw_v_ty, self.cx.str_repr)
                {
                    return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
                }
                if matches!(
                    op,
                    MapOp::GetMut | MapOp::Entry | MapOp::IterMut | MapOp::ValuesMut
                ) && self.values.is_unboxed()
                    && !v_desc.js.is_indirect
                {
                    return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single exhaustive MapOp dispatch for 2-level nested Map<string, Map<string, V>>"
    )]
    fn emit(&mut self, op: MapOp) -> Result<Vec<Stmt>, SemanticDecline> {
        self.validate_config(op)?;
        let cx = self.cx;
        match op {
            MapOp::New | MapOp::WithHasher => Ok(vec![jsast::ret(Self::new_carrier())]),
            MapOp::FromIter => Err(SemanticDecline::WrongArgumentType(0)),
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
                            self.helpers,
                            ShimHelper::CapOverflow,
                            vec![],
                        ))],
                    ),
                    jsast::ret(Self::new_carrier()),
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
                            self.helpers,
                            ShimHelper::CapOverflow,
                            vec![],
                        ))],
                    ),
                    jsast::ret_void(),
                ])
            }
            MapOp::Clear | MapOp::Drop => self.emit_clear_or_drop(op == MapOp::Clear),
            MapOp::Clone => self.emit_clone(op),
            MapOp::ContainsKey => {
                if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                    return Err(SemanticDecline::WrongReturnType);
                }
                let lowering = str_pair_key_lowering(cx, self.validated, false)?;
                let (mut stmts, k0, k1) = emit_str_pair_keys(&lowering, self.helpers);
                let (recv, recv_is_ident) = receiver_access(cx)?;
                let m = bind_receiver(recv, recv_is_ident, &mut stmts);
                stmts.push(jsast::const_(
                    "$im",
                    jsast::method_call(jsast::member(m, "m"), "get", vec![k0]),
                ));
                stmts.push(jsast::ret(jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, jsast::id("$im"), jsast::undefined()),
                    jsast::method_call(jsast::id("$im"), "has", vec![k1]),
                )));
                Ok(stmts)
            }
            MapOp::Get | MapOp::GetMut => {
                let Some((_, v_desc)) = self.validated.val else {
                    return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
                };
                let (none_idx, some_idx, some_field) = option_layout(
                    cx,
                    ExpectedOptionPayload::Ref {
                        pointee: v_desc.id,
                        mutable: op == MapOp::GetMut,
                    },
                )?;
                let lowering = str_pair_key_lowering(cx, self.validated, false)?;
                let (mut stmts, k0, k1) = emit_str_pair_keys(&lowering, self.helpers);
                let (recv, recv_is_ident) = receiver_access(cx)?;
                let m = bind_receiver(recv, recv_is_ident, &mut stmts);
                stmts.push(jsast::const_(
                    "$im",
                    jsast::method_call(jsast::member(m, "m"), "get", vec![k0]),
                ));
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("$im"), jsast::undefined()),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ));
                stmts.push(jsast::const_(
                    "$nmv",
                    jsast::method_call(jsast::id("$im"), "get", vec![k1]),
                ));
                let payload = tier2_val_ref(jsast::id("$nmv"), v_desc, self.values, self.cfg);
                stmts.push(jsast::ret(jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("$nmv"), jsast::undefined()),
                    none_expr(cx, none_idx)?,
                    some_expr(cx, some_idx, some_field, payload)?,
                )));
                Ok(stmts)
            }
            MapOp::GetKeyValue => {
                let Some((_, v_desc)) = self.validated.val else {
                    return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
                };
                let (none_idx, some_idx, some_field) = option_layout(
                    cx,
                    ExpectedOptionPayload::RefPair {
                        first: self.validated.k_sig_ty(cx.table),
                        second: v_desc.id,
                    },
                )?;
                let lowering = str_pair_key_lowering(cx, self.validated, false)?;
                let (mut stmts, k0, k1) = emit_str_pair_keys(&lowering, self.helpers);
                let (recv, recv_is_ident) = receiver_access(cx)?;
                let m = bind_receiver(recv, recv_is_ident, &mut stmts);
                stmts.push(jsast::const_("$k0", k0));
                stmts.push(jsast::const_("$k1", k1));
                stmts.push(jsast::const_(
                    "$im",
                    jsast::method_call(jsast::member(m, "m"), "get", vec![jsast::id("$k0")]),
                ));
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("$im"), jsast::undefined()),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ));
                stmts.push(jsast::const_(
                    "$nmv",
                    jsast::method_call(jsast::id("$im"), "get", vec![jsast::id("$k1")]),
                ));
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("$nmv"), jsast::undefined()),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ));
                let k_ref = self.decode_str_pair_tuple(
                    jsast::id("$k0"),
                    jsast::id("$k1"),
                    Some(jsast::id("$nmv")),
                )?;
                let v_ref = tier2_val_ref(jsast::id("$nmv"), v_desc, self.values, self.cfg);
                stmts.push(jsast::ret(some_expr(
                    cx,
                    some_idx,
                    some_field,
                    jsast::array(vec![k_ref, v_ref]),
                )?));
                Ok(stmts)
            }
            MapOp::Insert if self.is_set() => {
                if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                    return Err(SemanticDecline::WrongReturnType);
                }
                let lowering = str_pair_key_lowering(cx, self.validated, true)?;
                let (mut stmts, k0, k1) = emit_str_pair_keys(&lowering, self.helpers);
                let (recv, recv_is_ident) = receiver_access(cx)?;
                let m = bind_receiver(recv, recv_is_ident, &mut stmts);
                stmts.push(jsast::const_("$k0", k0));
                stmts.push(jsast::const_("$k1", k1));
                stmts.push(jsast::let_(
                    "$im",
                    jsast::method_call(
                        jsast::member(m.clone(), "m"),
                        "get",
                        vec![jsast::id("$k0")],
                    ),
                ));
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("$im"), jsast::undefined()),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident("$im"),
                            jsast::new(jsast::id("Set"), vec![]),
                        ),
                        jsast::expr_stmt(jsast::method_call(
                            jsast::member(m.clone(), "m"),
                            "set",
                            vec![jsast::id("$k0"), jsast::id("$im")],
                        )),
                    ],
                ));
                stmts.push(jsast::if_(
                    jsast::method_call(jsast::id("$im"), "has", vec![jsast::id("$k1")]),
                    vec![jsast::ret(jsast::boolean(false))],
                ));
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    jsast::id("$im"),
                    "add",
                    vec![jsast::id("$k1")],
                )));
                stmts.push(jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::member(m, "size"),
                    jsast::num(1),
                )));
                stmts.push(jsast::ret(jsast::boolean(true)));
                Ok(stmts)
            }
            MapOp::Insert => self.emit_insert_map(),
            MapOp::Remove if self.is_set() => {
                if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                    return Err(SemanticDecline::WrongReturnType);
                }
                let lowering = str_pair_key_lowering(cx, self.validated, false)?;
                let (mut stmts, k0, k1) = emit_str_pair_keys(&lowering, self.helpers);
                let (recv, recv_is_ident) = receiver_access(cx)?;
                let m = bind_receiver(recv, recv_is_ident, &mut stmts);
                stmts.push(jsast::const_("$k0", k0));
                stmts.push(jsast::const_(
                    "$im",
                    jsast::method_call(
                        jsast::member(m.clone(), "m"),
                        "get",
                        vec![jsast::id("$k0")],
                    ),
                ));
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::Or,
                        jsast::binary(BinOp::StrictEq, jsast::id("$im"), jsast::undefined()),
                        jsast::unary(
                            jsast::UnOp::Not,
                            jsast::method_call(jsast::id("$im"), "delete", vec![k1]),
                        ),
                    ),
                    vec![jsast::ret(jsast::boolean(false))],
                ));
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(jsast::id("$im"), "size"),
                        jsast::num(0),
                    ),
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::member(m.clone(), "m"),
                        "delete",
                        vec![jsast::id("$k0")],
                    ))],
                ));
                stmts.push(jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Sub,
                    jsast::AssignTarget::member(m, "size"),
                    jsast::num(1),
                )));
                stmts.push(jsast::ret(jsast::boolean(true)));
                Ok(stmts)
            }
            MapOp::Remove | MapOp::RemoveEntry => self.emit_remove_map(op == MapOp::RemoveEntry),
            MapOp::Entry => self.emit_entry(),
            MapOp::Iter
            | MapOp::IterMut
            | MapOp::Keys
            | MapOp::Values
            | MapOp::ValuesMut
            | MapOp::IntoIter
            | MapOp::IntoKeys
            | MapOp::IntoValues => self.emit_iter(op),
        }
    }

    fn emit_insert_map(&mut self) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let Some((_, v_desc)) = self.validated.val else {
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
        let lowering = str_pair_key_lowering(cx, self.validated, true)?;
        let (mut stmts, k0, k1) = emit_str_pair_keys(&lowering, self.helpers);
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let m = bind_receiver(recv, recv_is_ident, &mut stmts);
        stmts.push(jsast::const_("$k0", k0));
        stmts.push(jsast::const_("$k1", k1));
        stmts.push(jsast::let_(
            "$im",
            jsast::method_call(jsast::member(m.clone(), "m"), "get", vec![jsast::id("$k0")]),
        ));
        stmts.push(jsast::if_(
            jsast::binary(BinOp::StrictEq, jsast::id("$im"), jsast::undefined()),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("$im"),
                    jsast::new(jsast::id("Map"), vec![]),
                ),
                jsast::expr_stmt(jsast::method_call(
                    jsast::member(m.clone(), "m"),
                    "set",
                    vec![jsast::id("$k0"), jsast::id("$im")],
                )),
            ],
        ));
        let val_is_zst = self.val_is_zst();
        let insert_val = if val_is_zst {
            jsast::num(0)
        } else {
            jsast::id("$native2")
        };
        stmts.push(jsast::const_(
            "$nmp",
            jsast::method_call(jsast::id("$im"), "get", vec![jsast::id("$k1")]),
        ));
        let store_direct = !self.cfg.preserve_key
            && (val_is_zst || v_desc.js.is_indirect || self.values.is_unboxed());
        let miss_stored = if self.cfg.preserve_key {
            jsast::array(vec![insert_val.clone(), jsast::id("$native1")])
        } else if store_direct {
            insert_val.clone()
        } else {
            jsast::array(vec![jsast::id("$native2")])
        };
        stmts.push(jsast::if_(
            jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
            vec![
                jsast::expr_stmt(jsast::method_call(
                    jsast::id("$im"),
                    "set",
                    vec![jsast::id("$k1"), miss_stored],
                )),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::member(m, "size"),
                    jsast::num(1),
                )),
                jsast::ret(none_expr(cx, none_idx)?),
            ],
        ));
        if store_direct {
            stmts.push(jsast::expr_stmt(jsast::method_call(
                jsast::id("$im"),
                "set",
                vec![jsast::id("$k1"), insert_val],
            )));
            let old_payload = if val_is_zst {
                jsast::undefined()
            } else {
                jsast::id("$nmp")
            };
            stmts.push(jsast::ret(some_expr(
                cx,
                some_idx,
                some_field,
                old_payload,
            )?));
        } else {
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
        }
        Ok(stmts)
    }

    fn emit_remove_map(&mut self, is_entry: bool) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let Some((_, v_desc)) = self.validated.val else {
            return Err(SemanticDecline::UnknownElementLayout);
        };
        let (none_idx, some_idx, some_field) = option_layout(
            cx,
            if is_entry {
                ExpectedOptionPayload::ValuePair {
                    first: self.validated.k_sig_ty(cx.table),
                    second: v_desc.id,
                }
            } else {
                ExpectedOptionPayload::Value(v_desc.id)
            },
        )?;
        let lowering = str_pair_key_lowering(cx, self.validated, false)?;
        let (mut stmts, k0, k1) = emit_str_pair_keys(&lowering, self.helpers);
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let m = bind_receiver(recv, recv_is_ident, &mut stmts);
        stmts.push(jsast::const_("$k0", k0));
        stmts.push(jsast::const_("$k1", k1));
        stmts.push(jsast::const_(
            "$im",
            jsast::method_call(jsast::member(m.clone(), "m"), "get", vec![jsast::id("$k0")]),
        ));
        stmts.push(jsast::if_(
            jsast::binary(BinOp::StrictEq, jsast::id("$im"), jsast::undefined()),
            vec![jsast::ret(none_expr(cx, none_idx)?)],
        ));
        stmts.push(jsast::const_(
            "$nmp",
            jsast::method_call(jsast::id("$im"), "get", vec![jsast::id("$k1")]),
        ));
        stmts.push(jsast::if_(
            jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
            vec![jsast::ret(none_expr(cx, none_idx)?)],
        ));
        stmts.push(jsast::expr_stmt(jsast::method_call(
            jsast::id("$im"),
            "delete",
            vec![jsast::id("$k1")],
        )));
        stmts.push(jsast::if_(
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(jsast::id("$im"), "size"),
                jsast::num(0),
            ),
            vec![jsast::expr_stmt(jsast::method_call(
                jsast::member(m.clone(), "m"),
                "delete",
                vec![jsast::id("$k0")],
            ))],
        ));
        stmts.push(jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Sub,
            jsast::AssignTarget::member(m, "size"),
            jsast::num(1),
        )));
        let owned_v = tier2_val_owned(jsast::id("$nmp"), v_desc, self.values, self.cfg);
        let payload = if is_entry {
            let owned_k = self.decode_str_pair_tuple(
                jsast::id("$k0"),
                jsast::id("$k1"),
                Some(jsast::id("$nmp")),
            )?;
            jsast::array(vec![owned_k, owned_v])
        } else {
            owned_v
        };
        stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
        Ok(stmts)
    }

    fn emit_clear_or_drop(&mut self, clear_map: bool) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        crate::lower::semantic_ops::legality_unit_return(cx)?;
        if self.validated.trivially_nonthrowing_drop {
            if !clear_map {
                return Ok(vec![jsast::ret_void()]);
            }
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let m = bind_receiver(recv, recv_is_ident, &mut stmts);
            stmts.push(jsast::expr_stmt(jsast::method_call(
                jsast::member(m.clone(), "m"),
                "clear",
                vec![],
            )));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(m, "size"),
                jsast::num(0),
            ));
            stmts.push(jsast::ret_void());
            return Ok(stmts);
        }
        let Some((_, v_desc)) = self.validated.val else {
            return Err(SemanticDecline::UnknownElementLayout);
        };
        let glue = cx
            .element_glue
            .ok_or(SemanticDecline::ElementDropRequired)?;
        self.refs.insert(glue.clone());
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let mut stmts = Vec::new();
        let m = bind_receiver(recv, recv_is_ident, &mut stmts);
        stmts.push(jsast::if_(
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(m.clone(), "size"),
                jsast::num(0),
            ),
            vec![jsast::ret_void()],
        ));
        stmts.push(jsast::const_("$nma", jsast::array(vec![])));
        stmts.push(for_each_js_iter(
            jsast::method_call(jsast::member(m.clone(), "m"), "values", vec![]),
            "$oit",
            "$ost",
            "$im",
            vec![for_each_js_iter(
                jsast::method_call(jsast::id("$im"), "values", vec![]),
                "$iit",
                "$ist",
                "$nmv",
                vec![jsast::expr_stmt(jsast::method_call(
                    jsast::id("$nma"),
                    "push",
                    vec![jsast::id("$nmv")],
                ))],
            )],
        ));
        if clear_map {
            stmts.push(jsast::expr_stmt(jsast::method_call(
                jsast::member(m.clone(), "m"),
                "clear",
                vec![],
            )));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(m, "size"),
                jsast::num(0),
            ));
        }
        stmts.push(jsast::let_("$nmi", jsast::num(0)));
        let preserve_key = self.cfg.preserve_key;
        let unboxed_values = self.values.is_unboxed();
        let make_loop = || {
            let val_slot = if v_desc.js.is_indirect {
                if preserve_key {
                    jsast::index(jsast::id("$nmr"), jsast::num(0))
                } else {
                    jsast::id("$nmr")
                }
            } else if unboxed_values {
                ptr::slot(jsast::array(vec![jsast::id("$nmr")]), jsast::num(0))
            } else {
                ptr::slot(jsast::id("$nmr"), jsast::num(0))
            };
            jsast::while_(
                jsast::binary(
                    BinOp::Lt,
                    jsast::id("$nmi"),
                    jsast::member(jsast::id("$nma"), "length"),
                ),
                vec![
                    jsast::const_("$nmr", jsast::index(jsast::id("$nma"), jsast::id("$nmi"))),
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
                        self.helpers,
                        ShimHelper::JsAbort,
                        vec![jsast::string("panic in a destructor during cleanup")],
                    ))],
                },
                jsast::throw(jsast::id("$nme")),
            ],
        });
        stmts.push(jsast::ret_void());
        Ok(stmts)
    }

    fn emit_clone(&mut self, op: MapOp) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let (map_ty, _) = collection_ty_from_sig(cx, op)?;
        if cx.table.peeled(cx.sig.result) != cx.table.peeled(map_ty) {
            return Err(SemanticDecline::WrongReturnType);
        }
        let mut stmts = Vec::new();
        let m = bind_receiver(recv, recv_is_ident, &mut stmts);
        stmts.push(jsast::const_("$om", jsast::new(jsast::id("Map"), vec![])));
        if self.is_set() {
            stmts.push(for_each_js_iter(
                jsast::method_call(jsast::member(m.clone(), "m"), "entries", vec![]),
                "$oit",
                "$ost",
                "$oe",
                vec![jsast::expr_stmt(jsast::method_call(
                    jsast::id("$om"),
                    "set",
                    vec![
                        jsast::index(jsast::id("$oe"), jsast::num(0)),
                        jsast::new(
                            jsast::id("Set"),
                            vec![jsast::index(jsast::id("$oe"), jsast::num(1))],
                        ),
                    ],
                ))],
            ));
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("m", jsast::id("$om")),
                ("size", jsast::member(m, "size")),
            ])));
            return Ok(stmts);
        }
        let Some((_, v_desc)) = self.validated.val else {
            return Err(SemanticDecline::UnknownElementLayout);
        };
        let clone_cfg = MapLowerConfig {
            str_repr: if self.cfg.str_repr.is_bytes() || cx.native_string_enabled {
                crate::lower::StrWireRepr::Bytes
            } else {
                self.cfg.str_repr
            },
            preserve_key: false,
        };
        let val_kind = classify_clone_val(cx, v_desc, clone_cfg, self.proofs)
            .ok_or(SemanticDecline::WrongArgumentType(0))?;
        let KeyKind::StrPair { a, b } = self.validated.k_kind else {
            return Err(SemanticDecline::WrongArgumentType(0));
        };
        if matches!(val_kind, CloneValKind::Plan(ValueClonePlan::CallFn { .. }))
            && cx.element_glue.is_some()
        {
            return Err(SemanticDecline::WrongArgumentType(0));
        }
        let (clone_stmts, cloned_entry) = if self.cfg.preserve_key {
            let orig_tuple = jsast::index(jsast::id("$nv"), jsast::num(1));
            let clone_elem = |elem: StrPairElem, idx: u32| -> Result<Expr, SemanticDecline> {
                let raw = jsast::index(orig_tuple.clone(), jsast::num(f64::from(idx)));
                match elem {
                    StrPairElem::StrRef if !cx.str_repr.is_fat() => Ok(raw),
                    StrPairElem::OwnedString if cx.native_string_enabled => {
                        let s = jsast::member(raw, "s");
                        Ok(jsast::object_of(vec![
                            ("s", s.clone()),
                            ("cap", jsast::member(s, "length")),
                        ]))
                    }
                    _ => Err(SemanticDecline::WrongArgumentType(0)),
                }
            };
            let cloned_k = jsast::array(vec![clone_elem(a, 0)?, clone_elem(b, 1)?]);
            let (vs, cloned_v) = emit_clone_val_expr(
                &val_kind,
                jsast::index(jsast::id("$nv"), jsast::num(0)),
                false,
                self.refs,
            );
            (vs, jsast::array(vec![cloned_v, cloned_k]))
        } else {
            let boxed_slot = !v_desc.js.is_indirect && !self.values.is_unboxed();
            emit_clone_val_expr(&val_kind, jsast::id("$nv"), boxed_slot, self.refs)
        };
        let mut inner_body = vec![jsast::const_(
            "$nv",
            jsast::index(jsast::id("$ie"), jsast::num(1)),
        )];
        inner_body.extend(clone_stmts);
        inner_body.push(jsast::expr_stmt(jsast::method_call(
            jsast::id("$nim"),
            "set",
            vec![jsast::index(jsast::id("$ie"), jsast::num(0)), cloned_entry],
        )));
        stmts.push(for_each_js_iter(
            jsast::method_call(jsast::member(m.clone(), "m"), "entries", vec![]),
            "$oit",
            "$ost",
            "$oe",
            vec![
                jsast::const_("$nim", jsast::new(jsast::id("Map"), vec![])),
                for_each_js_iter(
                    jsast::method_call(
                        jsast::index(jsast::id("$oe"), jsast::num(1)),
                        "entries",
                        vec![],
                    ),
                    "$iit",
                    "$ist",
                    "$ie",
                    inner_body,
                ),
                jsast::expr_stmt(jsast::method_call(
                    jsast::id("$om"),
                    "set",
                    vec![
                        jsast::index(jsast::id("$oe"), jsast::num(0)),
                        jsast::id("$nim"),
                    ],
                )),
            ],
        ));
        stmts.push(jsast::ret(jsast::object_of(vec![
            ("m", jsast::id("$om")),
            ("size", jsast::member(m, "size")),
        ])));
        Ok(stmts)
    }

    fn emit_entry(&mut self) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        if self.is_set() {
            return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
        }
        let (occ_idx, occ_field, _occ_ty, vac_idx, vac_field, _vac_ty) =
            entry_enum_layout(cx, cx.sig.result)?;
        let lowering = str_pair_key_lowering(cx, self.validated, true)?;
        let (mut stmts, k0, k1) = emit_str_pair_keys(&lowering, self.helpers);
        let (recv, recv_is_ident) = receiver_access(cx)?;
        let m = bind_receiver(recv, recv_is_ident, &mut stmts);
        stmts.push(jsast::const_("$k0", k0));
        stmts.push(jsast::const_("$k1", k1));
        stmts.push(jsast::const_(
            "$im",
            jsast::method_call(jsast::member(m.clone(), "m"), "get", vec![jsast::id("$k0")]),
        ));
        stmts.push(jsast::const_(
            "$nmv",
            jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("$im"), jsast::undefined()),
                jsast::undefined(),
                jsast::method_call(jsast::id("$im"), "get", vec![jsast::id("$k1")]),
            ),
        ));
        let vac_obj = jsast::object_of(vec![
            ("m", m.clone()),
            ("k0", jsast::id("$k0")),
            ("k1", jsast::id("$k1")),
            ("rk", jsast::id("$native1")),
        ]);
        let occ_obj = jsast::object_of(vec![
            ("m", m),
            ("im", jsast::id("$im")),
            ("k0", jsast::id("$k0")),
            ("k1", jsast::id("$k1")),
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

    fn emit_iter(&self, op: MapOp) -> Result<Vec<Stmt>, SemanticDecline> {
        let (recv, recv_is_ident) = receiver_access(self.cx)?;
        let mut stmts = Vec::new();
        let m = bind_receiver(recv, recv_is_ident, &mut stmts);
        if self.iter.is_snapshot_for_op(self.kind, op) {
            stmts.push(jsast::const_("$a", jsast::array(vec![])));
            let inner_loop = if self.is_set() {
                for_each_js_iter(
                    jsast::method_call(
                        jsast::index(jsast::id("$oe"), jsast::num(1)),
                        "values",
                        vec![],
                    ),
                    "$iit",
                    "$ist",
                    "$k1",
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::id("$a"),
                        "push",
                        vec![jsast::array(vec![
                            jsast::index(jsast::id("$oe"), jsast::num(0)),
                            jsast::id("$k1"),
                        ])],
                    ))],
                )
            } else {
                let item = match op {
                    MapOp::Values | MapOp::ValuesMut | MapOp::IntoValues => {
                        jsast::index(jsast::id("$ie"), jsast::num(1))
                    }
                    _ if self.cfg.preserve_key => jsast::index(jsast::id("$ie"), jsast::num(1)),
                    _ => jsast::array(vec![
                        jsast::index(jsast::id("$oe"), jsast::num(0)),
                        jsast::index(jsast::id("$ie"), jsast::num(0)),
                        jsast::index(jsast::id("$ie"), jsast::num(1)),
                    ]),
                };
                for_each_js_iter(
                    jsast::method_call(
                        jsast::index(jsast::id("$oe"), jsast::num(1)),
                        "entries",
                        vec![],
                    ),
                    "$iit",
                    "$ist",
                    "$ie",
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::id("$a"),
                        "push",
                        vec![item],
                    ))],
                )
            };
            stmts.push(for_each_js_iter(
                jsast::method_call(jsast::member(m, "m"), "entries", vec![]),
                "$oit",
                "$ost",
                "$oe",
                vec![inner_loop],
            ));
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("a", jsast::id("$a")),
                ("i", jsast::num(0)),
            ])));
        } else {
            // Zero-Array.from live 2-level cursor: `{ o: m.m.entries(), k0: undefined, i: null, n: m.size }`.
            stmts.push(jsast::ret(jsast::object_of(vec![
                (
                    "o",
                    jsast::method_call(jsast::member(m.clone(), "m"), "entries", vec![]),
                ),
                ("k0", jsast::undefined()),
                ("i", jsast::null()),
                ("n", jsast::member(m, "size")),
            ])));
        }
        Ok(stmts)
    }

    fn emit_aux(&mut self, aux_op: HashAuxOp) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let e = receiver();
        match aux_op {
            HashAuxOp::OccupiedKey => {
                let k_ref = self.decode_str_pair_tuple(
                    jsast::member(e.clone(), "k0"),
                    jsast::member(e.clone(), "k1"),
                    Some(jsast::member(e, "v")),
                )?;
                Ok(vec![jsast::ret(k_ref)])
            }
            HashAuxOp::OccupiedGet | HashAuxOp::OccupiedGetMut | HashAuxOp::OccupiedIntoMut => {
                let Some((_, v_desc)) = self.validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                if matches!(
                    aux_op,
                    HashAuxOp::OccupiedGetMut | HashAuxOp::OccupiedIntoMut
                ) && self.values.is_unboxed()
                    && !v_desc.layout.is_zst()
                    && !v_desc.js.is_indirect
                {
                    return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
                }
                Ok(vec![jsast::ret(tier2_val_ref(
                    jsast::member(e, "v"),
                    v_desc,
                    self.values,
                    self.cfg,
                ))])
            }
            HashAuxOp::OccupiedInsert => {
                let Some((_, v_desc)) = self.validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                if v_desc.layout.is_zst() {
                    return Ok(vec![jsast::ret(jsast::undefined())]);
                }
                if self.cfg.preserve_key || (!v_desc.js.is_indirect && !self.values.is_unboxed()) {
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
                            jsast::member(e.clone(), "im"),
                            "set",
                            vec![jsast::member(e, "k1"), jsast::id("$native1")],
                        )),
                        jsast::ret(jsast::id("$nmo")),
                    ])
                }
            }
            HashAuxOp::OccupiedRemove | HashAuxOp::OccupiedRemoveEntry => {
                let Some((_, v_desc)) = self.validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                let owned_v =
                    tier2_val_owned(jsast::member(e.clone(), "v"), v_desc, self.values, self.cfg);
                let ret_expr = if aux_op == HashAuxOp::OccupiedRemoveEntry {
                    let owned_k = self.decode_str_pair_tuple(
                        jsast::member(e.clone(), "k0"),
                        jsast::member(e.clone(), "k1"),
                        Some(jsast::member(e.clone(), "v")),
                    )?;
                    jsast::array(vec![owned_k, owned_v])
                } else {
                    owned_v
                };
                let im = jsast::id("$im");
                let m = jsast::id("$m");
                Ok(vec![
                    jsast::const_("$m", jsast::member(e.clone(), "m")),
                    jsast::const_("$im", jsast::member(e.clone(), "im")),
                    jsast::expr_stmt(jsast::method_call(
                        im.clone(),
                        "delete",
                        vec![jsast::member(e.clone(), "k1")],
                    )),
                    jsast::if_(
                        jsast::binary(BinOp::StrictEq, jsast::member(im, "size"), jsast::num(0)),
                        vec![jsast::expr_stmt(jsast::method_call(
                            jsast::member(m.clone(), "m"),
                            "delete",
                            vec![jsast::member(e, "k0")],
                        ))],
                    ),
                    jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Sub,
                        jsast::AssignTarget::member(m, "size"),
                        jsast::num(1),
                    )),
                    jsast::ret(ret_expr),
                ])
            }
            HashAuxOp::VacantKey | HashAuxOp::VacantIntoKey => {
                Ok(vec![jsast::ret(jsast::member(e, "rk"))])
            }
            HashAuxOp::VacantInsert | HashAuxOp::VacantInsertEntry => {
                let Some((_, v_desc)) = self.validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                let stored = if self.cfg.preserve_key {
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
                let m = jsast::id("$m");
                let mut stmts = vec![
                    jsast::const_("$m", jsast::member(e.clone(), "m")),
                    jsast::const_("$k0", jsast::member(e.clone(), "k0")),
                    jsast::const_("$k1", jsast::member(e, "k1")),
                    jsast::let_(
                        "$im",
                        jsast::method_call(
                            jsast::member(m.clone(), "m"),
                            "get",
                            vec![jsast::id("$k0")],
                        ),
                    ),
                    jsast::if_(
                        jsast::binary(BinOp::StrictEq, jsast::id("$im"), jsast::undefined()),
                        vec![
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("$im"),
                                jsast::new(jsast::id("Map"), vec![]),
                            ),
                            jsast::expr_stmt(jsast::method_call(
                                jsast::member(m.clone(), "m"),
                                "set",
                                vec![jsast::id("$k0"), jsast::id("$im")],
                            )),
                        ],
                    ),
                    jsast::const_("$nv", stored),
                    jsast::expr_stmt(jsast::method_call(
                        jsast::id("$im"),
                        "set",
                        vec![jsast::id("$k1"), jsast::id("$nv")],
                    )),
                    jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::AssignTarget::member(m.clone(), "size"),
                        jsast::num(1),
                    )),
                ];
                if aux_op == HashAuxOp::VacantInsertEntry {
                    stmts.push(jsast::ret(jsast::object_of(vec![
                        ("m", m),
                        ("im", jsast::id("$im")),
                        ("k0", jsast::id("$k0")),
                        ("k1", jsast::id("$k1")),
                        ("v", jsast::id("$nv")),
                    ])));
                } else {
                    stmts.push(jsast::ret(tier2_val_ref(
                        jsast::id("$nv"),
                        v_desc,
                        self.values,
                        self.cfg,
                    )));
                }
                Ok(stmts)
            }
            HashAuxOp::VacantDrop => Ok(vec![jsast::ret_void()]),
            HashAuxOp::IterSizeHint(family) => {
                let (hi_ty, some_idx, some_field) = size_hint_layout(cx)?;
                let rem = if self.iter.is_snapshot_for(family) {
                    jsast::binary(
                        BinOp::Sub,
                        jsast::member(jsast::member(e.clone(), "a"), "length"),
                        jsast::member(e, "i"),
                    )
                } else {
                    jsast::member(e, "n")
                };
                let hi_some = some_expr_for(cx, hi_ty, some_idx, some_field, jsast::id("$nl"))?;
                Ok(vec![
                    jsast::const_("$nl", rem),
                    jsast::ret(jsast::array(vec![jsast::id("$nl"), hi_some])),
                ])
            }
            HashAuxOp::IterLen(family) => {
                check_usize_return(cx)?;
                let rem = if self.iter.is_snapshot_for(family) {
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
            HashAuxOp::IterClone(family) => {
                if !self.iter.is_snapshot_for(family) {
                    return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
                }
                Ok(vec![jsast::ret(jsast::object_of(vec![
                    ("a", jsast::member(e.clone(), "a")),
                    ("i", jsast::member(e, "i")),
                ]))])
            }
            HashAuxOp::IterDefault(family) => {
                if self.iter.is_snapshot_for(family) {
                    Ok(vec![jsast::ret(jsast::object_of(vec![
                        ("a", jsast::array(vec![])),
                        ("i", jsast::num(0)),
                    ]))])
                } else {
                    Ok(vec![jsast::ret(jsast::object_of(vec![
                        (
                            "o",
                            jsast::method_call(
                                jsast::new(jsast::id("Map"), vec![]),
                                "entries",
                                vec![],
                            ),
                        ),
                        ("k0", jsast::undefined()),
                        ("i", jsast::null()),
                        ("n", jsast::num(0)),
                    ]))])
                }
            }
            HashAuxOp::IterDrop(family) => self.emit_iter_drop(family),
            HashAuxOp::IterNext(family) => self.emit_iter_next(family),
        }
    }

    fn emit_iter_drop(&mut self, family: HashIterFamily) -> Result<Vec<Stmt>, SemanticDecline> {
        if !matches!(
            family,
            HashIterFamily::MapIntoIter | HashIterFamily::MapIntoValues
        ) || self.validated.trivially_nonthrowing_drop
        {
            return Ok(vec![jsast::ret_void()]);
        }
        let Some((_, v_desc)) = self.validated.val else {
            return Err(SemanticDecline::UnknownElementLayout);
        };
        let glue = self
            .cx
            .element_glue
            .ok_or(SemanticDecline::ElementDropRequired)?;
        self.refs.insert(glue.clone());
        let e = receiver();
        let preserve_key = self.cfg.preserve_key;
        let unboxed_values = self.values.is_unboxed();
        let val_only_snap = family == HashIterFamily::MapIntoValues || preserve_key;
        let is_snapshot = self.iter.is_snapshot_for(family);
        let mut stmts = Vec::new();
        if is_snapshot {
            stmts.push(jsast::const_("$nma", jsast::member(e.clone(), "a")));
            stmts.push(jsast::let_("$nmi", jsast::member(e, "i")));
        } else {
            stmts.push(jsast::const_("$nma", jsast::array(vec![])));
            let inner_push = if family == HashIterFamily::MapIntoValues || preserve_key {
                jsast::id("$iv")
            } else {
                jsast::index(jsast::id("$iv"), jsast::num(1))
            };
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(e.clone(), "i"),
                    jsast::null(),
                ),
                vec![for_each_js_iter(
                    jsast::member(e.clone(), "i"),
                    "$cit",
                    "$cst",
                    "$iv",
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::id("$nma"),
                        "push",
                        vec![inner_push],
                    ))],
                )],
            ));
            stmts.push(for_each_js_iter(
                jsast::member(e, "o"),
                "$oit",
                "$ost",
                "$oe",
                vec![for_each_js_iter(
                    jsast::method_call(
                        jsast::index(jsast::id("$oe"), jsast::num(1)),
                        "values",
                        vec![],
                    ),
                    "$iit",
                    "$ist",
                    "$iv",
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::id("$nma"),
                        "push",
                        vec![jsast::id("$iv")],
                    ))],
                )],
            ));
            stmts.push(jsast::let_("$nmi", jsast::num(0)));
        }
        let make_loop = || {
            let raw = if !is_snapshot || val_only_snap {
                jsast::id("$nmr")
            } else {
                jsast::index(jsast::id("$nmr"), jsast::num(2))
            };
            let val_slot = if v_desc.js.is_indirect {
                if preserve_key {
                    jsast::index(raw, jsast::num(0))
                } else {
                    raw
                }
            } else if unboxed_values {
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
                    jsast::const_("$nmr", jsast::index(jsast::id("$nma"), jsast::id("$nmi"))),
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
                        self.helpers,
                        ShimHelper::JsAbort,
                        vec![jsast::string("panic in a destructor during cleanup")],
                    ))],
                },
                jsast::throw(jsast::id("$nme")),
            ],
        });
        stmts.push(jsast::ret_void());
        Ok(stmts)
    }

    fn emit_iter_next(&self, family: HashIterFamily) -> Result<Vec<Stmt>, SemanticDecline> {
        let cx = self.cx;
        let k_sig_ty = self.validated.k_sig_ty(cx.table);
        let val_id = || -> Result<TypeId, SemanticDecline> {
            self.validated
                .val
                .map(|(_, d)| d.id)
                .ok_or(SemanticDecline::UnknownElementLayout)
        };
        let expected = match family {
            HashIterFamily::MapIter => ExpectedOptionPayload::RefPair {
                first: k_sig_ty,
                second: val_id()?,
            },
            HashIterFamily::MapIterMut => ExpectedOptionPayload::RefMutPair {
                first: k_sig_ty,
                second: val_id()?,
            },
            HashIterFamily::MapKeys | HashIterFamily::SetIter => ExpectedOptionPayload::Ref {
                pointee: k_sig_ty,
                mutable: false,
            },
            HashIterFamily::MapValues => ExpectedOptionPayload::Ref {
                pointee: val_id()?,
                mutable: false,
            },
            HashIterFamily::MapValuesMut => ExpectedOptionPayload::Ref {
                pointee: val_id()?,
                mutable: true,
            },
            HashIterFamily::MapIntoIter => ExpectedOptionPayload::ValuePair {
                first: k_sig_ty,
                second: val_id()?,
            },
            HashIterFamily::MapIntoKeys | HashIterFamily::SetIntoIter => {
                ExpectedOptionPayload::Value(k_sig_ty)
            }
            HashIterFamily::MapIntoValues => ExpectedOptionPayload::Value(val_id()?),
            HashIterFamily::HostIter | HashIterFamily::HostIterMut | HashIterFamily::HostKeys => {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
        };
        let (none_idx, some_idx, some_field) = option_layout(cx, expected)?;
        let e = receiver();
        let mut stmts = Vec::new();
        let (k0_expr, k1_expr, v_entry_expr) = if self.iter.is_snapshot_for(family) {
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
            stmts.push(jsast::const_(
                "$ne",
                jsast::index(jsast::id("$na"), jsast::id("$ni")),
            ));
            if self.is_set() {
                (
                    jsast::index(jsast::id("$ne"), jsast::num(0)),
                    jsast::index(jsast::id("$ne"), jsast::num(1)),
                    jsast::undefined(),
                )
            } else if self.cfg.preserve_key
                || matches!(
                    family,
                    HashIterFamily::MapValues
                        | HashIterFamily::MapValuesMut
                        | HashIterFamily::MapIntoValues
                )
            {
                (jsast::undefined(), jsast::undefined(), jsast::id("$ne"))
            } else {
                (
                    jsast::index(jsast::id("$ne"), jsast::num(0)),
                    jsast::index(jsast::id("$ne"), jsast::num(1)),
                    jsast::index(jsast::id("$ne"), jsast::num(2)),
                )
            }
        } else {
            let inner_method = if self.is_set()
                || self.cfg.preserve_key
                || matches!(
                    family,
                    HashIterFamily::MapValues
                        | HashIterFamily::MapValuesMut
                        | HashIterFamily::MapIntoValues
                ) {
                "values"
            } else {
                "entries"
            };
            stmts.push(jsast::let_("$ne", jsast::undefined()));
            stmts.push(jsast::while_(
                jsast::boolean(true),
                vec![
                    jsast::if_(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::member(e.clone(), "i"),
                            jsast::null(),
                        ),
                        vec![
                            jsast::const_(
                                "$nr",
                                jsast::method_call(jsast::member(e.clone(), "i"), "next", vec![]),
                            ),
                            jsast::if_(
                                jsast::unary(
                                    jsast::UnOp::Not,
                                    jsast::member(jsast::id("$nr"), "done"),
                                ),
                                vec![
                                    jsast::expr_stmt(jsast::compound_assign(
                                        CompoundOp::Sub,
                                        jsast::AssignTarget::member(e.clone(), "n"),
                                        jsast::num(1),
                                    )),
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::ident("$ne"),
                                        jsast::member(jsast::id("$nr"), "value"),
                                    ),
                                    Stmt::Break(None),
                                ],
                            ),
                            jsast::assign_stmt(
                                jsast::AssignTarget::member(e.clone(), "i"),
                                jsast::null(),
                            ),
                        ],
                    ),
                    jsast::const_(
                        "$or",
                        jsast::method_call(jsast::member(e.clone(), "o"), "next", vec![]),
                    ),
                    jsast::if_(
                        jsast::member(jsast::id("$or"), "done"),
                        vec![jsast::ret(none_expr(cx, none_idx)?)],
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::member(e.clone(), "k0"),
                        jsast::index(jsast::member(jsast::id("$or"), "value"), jsast::num(0)),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::member(e.clone(), "i"),
                        jsast::method_call(
                            jsast::index(jsast::member(jsast::id("$or"), "value"), jsast::num(1)),
                            inner_method,
                            vec![],
                        ),
                    ),
                ],
            ));
            if self.is_set() {
                (jsast::member(e, "k0"), jsast::id("$ne"), jsast::undefined())
            } else if inner_method == "values" {
                (jsast::undefined(), jsast::undefined(), jsast::id("$ne"))
            } else {
                (
                    jsast::member(e, "k0"),
                    jsast::index(jsast::id("$ne"), jsast::num(0)),
                    jsast::index(jsast::id("$ne"), jsast::num(1)),
                )
            }
        };
        let payload = match family {
            HashIterFamily::MapIter | HashIterFamily::MapIterMut => {
                let (_, v_desc) = self.validated.val.expect("checked above");
                let k_ref =
                    self.decode_str_pair_tuple(k0_expr, k1_expr, Some(v_entry_expr.clone()))?;
                let v_ref = tier2_val_ref(v_entry_expr, v_desc, self.values, self.cfg);
                jsast::array(vec![k_ref, v_ref])
            }
            HashIterFamily::MapKeys | HashIterFamily::SetIter => {
                self.decode_str_pair_tuple(k0_expr, k1_expr, Some(v_entry_expr))?
            }
            HashIterFamily::MapValues | HashIterFamily::MapValuesMut => {
                let (_, v_desc) = self.validated.val.expect("checked above");
                tier2_val_ref(v_entry_expr, v_desc, self.values, self.cfg)
            }
            HashIterFamily::MapIntoIter => {
                let (_, v_desc) = self.validated.val.expect("checked above");
                let owned_k =
                    self.decode_str_pair_tuple(k0_expr, k1_expr, Some(v_entry_expr.clone()))?;
                let owned_v = tier2_val_owned(v_entry_expr, v_desc, self.values, self.cfg);
                jsast::array(vec![owned_k, owned_v])
            }
            HashIterFamily::MapIntoKeys | HashIterFamily::SetIntoIter => {
                self.decode_str_pair_tuple(k0_expr, k1_expr, Some(v_entry_expr))?
            }
            HashIterFamily::MapIntoValues => {
                let (_, v_desc) = self.validated.val.expect("checked above");
                tier2_val_owned(v_entry_expr, v_desc, self.values, self.cfg)
            }
            HashIterFamily::HostIter | HashIterFamily::HostIterMut | HashIterFamily::HostKeys => {
                unreachable!("rejected above")
            }
        };
        stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
        Ok(stmts)
    }
}

/// Emits `{ const <iter_var> = <iter_expr>; for (;;) { const <step_var> = <iter_var>.next(); if (<step_var>.done) break; const <elem_var> = <step_var>.value; ... } }`,
/// stepping a native JS `Map`/`Set` iterator directly without consulting `Symbol.iterator`.
fn for_each_js_iter(
    iter_expr: Expr,
    iter_var: &str,
    step_var: &str,
    elem_var: &str,
    body: Vec<Stmt>,
) -> Stmt {
    let mut loop_body = Vec::with_capacity(body.len() + 3);
    loop_body.push(jsast::const_(
        step_var,
        jsast::method_call(jsast::id(iter_var), "next", vec![]),
    ));
    loop_body.push(jsast::if_(
        jsast::member(jsast::id(step_var), "done"),
        vec![Stmt::Break(None)],
    ));
    loop_body.push(jsast::const_(
        elem_var,
        jsast::member(jsast::id(step_var), "value"),
    ));
    loop_body.extend(body);
    Stmt::Block(vec![
        jsast::const_(iter_var, iter_expr),
        Stmt::LoopForever(loop_body),
    ])
}

#[cfg(test)]
mod w9b_tests {
    use super::*;
    use crate::jir::interns::Interns;
    use crate::jir::semantic::{AbiSignature, DefinitionId, Signature};
    use crate::jir::types::{
        AdtKind, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
        StructBoundaryKind, StructCandidate, StructMeta,
    };
    use mires_object::index_vec::IndexVec;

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
    #[expect(
        clippy::too_many_lines,
        reason = "builds HostHashMap/StdHashMap fixtures covering UnboxedDirect, Zst, BoxedSlot, NativeString, and preserve_key clone modes"
    )]
    fn map_clone_uses_direct_new_map_for_unboxed_direct_and_zst_and_preserves_for_each_otherwise() {
        let mut interns = Interns::new();
        let s_hm = interns.intern_str("HostHashMap");
        let s_str = interns.intern_str("String");
        let s_std_hm = interns.intern_str("HashMap");
        let s_rs = interns.intern_str("RandomState");

        let unit_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let str_ty = TypeId(3);
        let rs_ty = TypeId(4);
        let hm_u32_ty = TypeId(5);
        let hm_zst_ty = TypeId(6);
        let hm_str_val_ty = TypeId(7);
        let std_hm_str_key_ty = TypeId(8);
        let ref_hm_u32 = TypeId(9);
        let ref_hm_zst = TypeId(10);
        let ref_hm_str_val = TypeId(11);
        let ref_std_hm = TypeId(12);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_str,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            12,
            true,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rs,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            0,
            false,
        ));
        for (id, v_ty) in [(5u128, u32_ty), (6, unit_ty), (7, str_ty)] {
            interns.types.insert(mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 20,
                    },
                    args: vec![u32_ty, v_ty],
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::Host,
                    kind: AdtKind::Struct {
                        name: s_hm,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::HostHashMap,
                            ..StructMeta::default()
                        },
                    },
                },
                4,
                true,
            ));
        }
        interns.types.insert(mk_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 21,
                },
                args: vec![str_ty, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_std_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
        for (id, pointee) in [
            (9u128, hm_u32_ty),
            (10, hm_zst_ty),
            (11, hm_str_val_ty),
            (12, std_hm_str_key_ty),
        ] {
            let mut r = mk_desc(
                id,
                TypeKind::Reference {
                    pointee,
                    mutable: false,
                },
                4,
                false,
            );
            r.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
            interns.types.insert(r);
        }

        let lower_clone = |kind: NativeCollectionKind,
                           ref_ty: TypeId,
                           ret_ty: TypeId,
                           values: JsMapValueMode,
                           preserve_key: bool,
                           pure_custom_hasher: bool|
         -> String {
            let sig = Signature {
                arguments: vec![ref_ty],
                result: ret_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            };
            let cx = LowerCx {
                semantic: BodySemantic::Ordinary,
                sig: &sig,
                table: &interns.types,
                interns: &interns,
                element_glue: None,
                native_string_enabled: true,
                native_vec_enabled: false,
                str_repr: crate::lower::StrWireRepr::Bytes,
                utf16_str_enabled: false,
            };
            let rw = rewrite_collection_with_proofs(
                &cx,
                kind,
                MapOp::Clone,
                MapStorage::JsMap {
                    values,
                    iter: JsMapIterMode::Live,
                },
                MapLowerConfig {
                    preserve_key,
                    ..MapLowerConfig::default()
                },
                &BTreeSet::new(),
                &MapProofs {
                    pure_custom_hasher,
                    newtype_key: None,
                    ..MapProofs::default()
                },
            )
            .expect("MapOp::Clone should lower");
            jsast::stmt_to_string(&jsast::function(
                "clone_map",
                vec!["$native0".to_owned()],
                rw.statements,
            ))
        };

        // 1. Positive: UnboxedDirect + DirectCopy (`HostHashMap<u32, u32>`) -> `return new Map(...)`
        let js_unboxed = lower_clone(
            NativeCollectionKind::HostHashMap,
            ref_hm_u32,
            hm_u32_ty,
            JsMapValueMode::UnboxedDirect,
            false,
            false,
        );
        assert!(
            js_unboxed.contains("new Map(") && !js_unboxed.contains("forEach"),
            "UnboxedDirect DirectCopy clone must use direct `new Map(recv)`:\n{js_unboxed}"
        );

        // Execute the emitted JS in Node to verify cloned Map independence.
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             {js_unboxed}\n\
             const m1 = new Map([[1, 10], [2, 20]]);\n\
             const m2 = clone_map(m1);\n\
             m2.set(1, 99); m2.set(3, 30);\n\
             assert.equal(m1.get(1), 10); assert.equal(m1.size, 2);\n\
             assert.equal(m2.get(1), 99); assert.equal(m2.size, 3);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "clone_map Node check failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );

        // 2. Positive: ZST value (`HostHashMap<u32, ()>`) even with BoxedSlot -> `return new Map(...)`
        let js_zst = lower_clone(
            NativeCollectionKind::HostHashMap,
            ref_hm_zst,
            hm_zst_ty,
            JsMapValueMode::BoxedSlot,
            false,
            false,
        );
        assert!(
            js_zst.contains("new Map(") && !js_zst.contains("forEach"),
            "ZST value clone must use direct `new Map(recv)`:\n{js_zst}"
        );

        // 3. Negative: BoxedSlot with DirectCopy (`[v]` slots) must deep-copy slots via `forEach`.
        let js_boxed = lower_clone(
            NativeCollectionKind::HostHashMap,
            ref_hm_u32,
            hm_u32_ty,
            JsMapValueMode::BoxedSlot,
            false,
            false,
        );
        assert!(
            js_boxed.contains("forEach"),
            "BoxedSlot clone must preserve `forEach` to allocate fresh [v] slots:\n{js_boxed}"
        );

        // 4. Negative: NativeString values must clone each `{ s, cap }` object via `forEach`.
        let js_str_val = lower_clone(
            NativeCollectionKind::HostHashMap,
            ref_hm_str_val,
            hm_str_val_ty,
            JsMapValueMode::UnboxedDirect,
            false,
            false,
        );
        assert!(
            js_str_val.contains("forEach"),
            "NativeString value clone must preserve `forEach`:\n{js_str_val}"
        );

        // 5. Negative: `preserve_key: true` must deep-clone `[v, orig_k]` via `forEach`.
        let js_preserve = lower_clone(
            NativeCollectionKind::StdHashMap,
            ref_std_hm,
            std_hm_str_key_ty,
            JsMapValueMode::BoxedSlot,
            true,
            true,
        );
        assert!(
            js_preserve.contains("forEach"),
            "preserve_key clone must preserve `forEach`:\n{js_preserve}"
        );
    }
}
