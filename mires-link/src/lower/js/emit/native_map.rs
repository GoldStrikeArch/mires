//! Phase C JavaScript lowering for first-class typed SSA [`OpKind::NativeMap`] operations.
//!
//! Resolves physical key encoding (`NativeString` vs `BaselineString`, `HostUtf16` vs `Bytes` vs
//! `FatSlice`, `NativeVec` vs baseline `Vec`, and scalarized `PackedPair` bit-packing) against
//! the final `HeapPlan` and `StrWireRepr` of the enclosing function, and lowers void-result
//! `Insert`/`SetInsert`/`Remove` (`op.result.is_none()`) directly to fast mutation paths with
//! zero `arguments.length` guards and zero dead `Option`/`bool` materialization.

use crate::jir::decline::OpClass;
use crate::lower::semantic_ops::map::{
    is_adaptive_str_map_meta, is_u16_ty, is_u8_ty, native_vec_string_field_with_ty,
    BaselineStringLayout,
};
use crate::plan::vec_repr::VecTier;
use crate::ptr;
use mires_jir_ssa::repr::{
    NativeMapAction, NativeMapKey, NativeMapKind, NativeMapMeta, NativeMapOp, NativeMapStorage, Op,
    OpKind, Root, Tier1ArrayField, Tier1KeyKind, Tier1ValKind, ValueId,
};
use mires_jsast::jsast::{self, AssignTarget, BinOp, CompoundOp, Expr, Stmt};
use mires_object::jir::semantic::ConstTree;
use mires_object::jir::types::{FieldIdx, IntWidth, TypeId, VariantIdx};
use mires_runtime::rt_helper::ShimHelper;

use super::super::call::Lowered;
use super::super::value;
use super::super::{decline, shim_call, JsCx, Res};

const HASH_MAX_ITEMS_32: f64 = 0x2fff_ffffu32 as f64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DeadMapResult {
    Live,
    /// Only direct provably-noop `Drop` uses (or `op.result.is_none()`): can return `Lowered::Done`.
    DirectDead,
    /// Used through `Move` / non-cloning `Copy` chains whose sole terminal uses are provably-noop
    /// `Drop`s: takes the void mutation fast path while binding `undefined` so downstream moves
    /// never reference an undeclared JS identifier.
    DeadViaMoves,
}

impl DeadMapResult {
    #[inline]
    const fn is_dead(self) -> bool {
        !matches!(self, Self::Live)
    }
}

fn emit_adaptive_probe(recv: Expr, key: Expr, is_set: bool) -> Expr {
    let dict_expr = jsast::index(jsast::member(recv, "d"), key);
    if is_set {
        jsast::binary(BinOp::StrictNe, dict_expr, jsast::undefined())
    } else {
        dict_expr
    }
}

fn emit_adaptive_set_new_key_stmts(recv: Expr, key: Expr, val: Expr) -> Vec<Stmt> {
    vec![
        jsast::assign_stmt(
            AssignTarget::index(jsast::member(recv.clone(), "d"), key),
            val,
        ),
        jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Add,
            AssignTarget::member(recv, "size"),
            jsast::num(1),
        )),
    ]
}

fn emit_adaptive_delete_existing_stmts(recv: Expr, key: Expr) -> Vec<Stmt> {
    vec![
        jsast::expr_stmt(jsast::method_call(
            jsast::id("Reflect"),
            "deleteProperty",
            vec![jsast::member(recv.clone(), "d"), key],
        )),
        jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Sub,
            AssignTarget::member(recv, "size"),
            jsast::num(1),
        )),
    ]
}

pub(in crate::lower::js) fn tier1_find_helper(key: Tier1KeyKind) -> ShimHelper {
    match key {
        Tier1KeyKind::U32 => ShimHelper::T1FindU32,
        Tier1KeyKind::I32 => ShimHelper::T1FindI32,
        Tier1KeyKind::F64 => ShimHelper::T1FindF64,
    }
}

pub(in crate::lower::js) fn tier1_put_helper(key: Tier1KeyKind) -> ShimHelper {
    match key {
        Tier1KeyKind::U32 => ShimHelper::T1PutU32,
        Tier1KeyKind::I32 => ShimHelper::T1PutI32,
        Tier1KeyKind::F64 => ShimHelper::T1PutF64,
    }
}

fn tier1_del_helper(key: Tier1KeyKind) -> ShimHelper {
    match key {
        Tier1KeyKind::U32 => ShimHelper::T1DelU32,
        Tier1KeyKind::I32 => ShimHelper::T1DelI32,
        Tier1KeyKind::F64 => ShimHelper::T1DelF64,
    }
}

fn unsigned_part(expr: Expr, bits: u8, is_bool: bool) -> Expr {
    if is_bool {
        jsast::cond(expr, jsast::num(1), jsast::num(0))
    } else if bits == 32 {
        jsast::binary(BinOp::UShr, expr, jsast::num(0))
    } else {
        let mask = (1u32 << bits) - 1;
        jsast::binary(BinOp::BitAnd, expr, jsast::num(f64::from(mask)))
    }
}

impl<'a> JsCx<'a> {
    /// Lowers an [`OpKind::NativeMap`] op into prelude statements + optional value expression.
    #[expect(
        clippy::too_many_lines,
        reason = "single dispatch covering all NativeMapAction variants across Tier-1, JsMap, and AdaptiveStrMap"
    )]
    pub(in crate::lower::js) fn lower_native_map_op(&mut self, op: &Op) -> Res<Lowered> {
        let OpKind::NativeMap(nm) = &op.kind else {
            return Err(decline(OpClass::Statement, "expected OpKind::NativeMap"));
        };
        let meta = nm.meta;
        let mut prelude: Vec<Stmt> = Vec::new();
        match &nm.action {
            NativeMapAction::New => Ok(Lowered::Value(prelude, self.emit_native_map_new(meta))),
            NativeMapAction::WithCapacity { cap } => {
                let cap_expr = self.expr_of(*cap)?;
                let checks_cap = meta.checks_hash_capacity && !self.const_u32_le(*cap, 0x2fff_ffff);
                let tier1_layout = meta.tier1_layout();
                if checks_cap {
                    let cap_ref = self.bind_if_complex(cap_expr, &mut prelude);
                    prelude.push(jsast::if_(
                        jsast::binary(BinOp::Gt, cap_ref.clone(), jsast::num(HASH_MAX_ITEMS_32)),
                        vec![jsast::expr_stmt(shim_call(ShimHelper::CapOverflow, vec![]))],
                    ));
                    if let Some(layout) = tier1_layout {
                        let expr = shim_call(
                            ShimHelper::T1New,
                            vec![
                                jsast::num(f64::from(layout.key.code())),
                                jsast::num(f64::from(layout.val.code())),
                                cap_ref,
                            ],
                        );
                        Ok(Lowered::Value(prelude, expr))
                    } else {
                        Ok(Lowered::Value(prelude, self.emit_native_map_new(meta)))
                    }
                } else if let Some(layout) = tier1_layout {
                    let expr = shim_call(
                        ShimHelper::T1New,
                        vec![
                            jsast::num(f64::from(layout.key.code())),
                            jsast::num(f64::from(layout.val.code())),
                            cap_expr,
                        ],
                    );
                    Ok(Lowered::Value(prelude, expr))
                } else {
                    if !jsast::is_droppable(&cap_expr) {
                        prelude.push(jsast::expr_stmt(cap_expr));
                    }
                    Ok(Lowered::Value(prelude, self.emit_native_map_new(meta)))
                }
            }
            NativeMapAction::Len { map } => {
                let recv = self.native_map_recv(*map)?;
                Ok(Lowered::Value(prelude, jsast::member(recv, "size")))
            }
            NativeMapAction::IsEmpty { map } => {
                let recv = self.native_map_recv(*map)?;
                Ok(Lowered::Value(
                    prelude,
                    jsast::binary(BinOp::StrictEq, jsast::member(recv, "size"), jsast::num(0)),
                ))
            }
            NativeMapAction::Has { map, key } => {
                let recv_expr = self.native_map_recv(*map)?;
                let recv = self.bind_if_complex(recv_expr, &mut prelude);
                let key_expr = self.emit_native_map_key(meta, *key, &mut prelude)?;
                let expr = if let Some((key_kind, _)) = meta.tier1_key() {
                    let slot = self.emit_tier1_find(key_kind, recv, key_expr, &mut prelude);
                    jsast::binary(BinOp::Ge, slot, jsast::num(0))
                } else if is_adaptive_str_map_meta(self.table, self.interns, meta) {
                    let key_ref = self.bind_if_complex(key_expr, &mut prelude);
                    emit_adaptive_probe(recv, key_ref, true)
                } else {
                    jsast::method_call(recv, "has", vec![key_expr])
                };
                Ok(Lowered::Value(prelude, expr))
            }
            NativeMapAction::Probe { map, key } => {
                let recv_expr = self.native_map_recv(*map)?;
                let recv = self.bind_if_complex(recv_expr, &mut prelude);
                let key_expr = self.emit_native_map_key(meta, *key, &mut prelude)?;
                let expr = match meta.storage {
                    NativeMapStorage::JsMap { .. } => {
                        if is_adaptive_str_map_meta(self.table, self.interns, meta) {
                            let key_ref = self.bind_if_complex(key_expr, &mut prelude);
                            emit_adaptive_probe(recv, key_ref, false)
                        } else {
                            jsast::method_call(recv, "get", vec![key_expr])
                        }
                    }
                    NativeMapStorage::JsSet => {
                        if is_adaptive_str_map_meta(self.table, self.interns, meta) {
                            let key_ref = self.bind_if_complex(key_expr, &mut prelude);
                            emit_adaptive_probe(recv, key_ref, true)
                        } else {
                            jsast::method_call(recv, "has", vec![key_expr])
                        }
                    }
                    NativeMapStorage::Tier1Map { layout, .. } => {
                        self.emit_tier1_find(layout.key, recv, key_expr, &mut prelude)
                    }
                    NativeMapStorage::Tier1Set { key: key_kind, .. } => {
                        self.emit_tier1_find(key_kind, recv, key_expr, &mut prelude)
                    }
                };
                Ok(Lowered::Value(prelude, expr))
            }
            NativeMapAction::SlotIsHit { slot } => {
                let s = self.expr_of(*slot)?;
                let expr = match meta.kind() {
                    NativeMapKind::JsMap => jsast::binary(BinOp::StrictNe, s, jsast::undefined()),
                    NativeMapKind::JsSet => s,
                    NativeMapKind::Tier1Map | NativeMapKind::Tier1Set => {
                        jsast::binary(BinOp::Ge, s, jsast::num(0))
                    }
                };
                Ok(Lowered::Value(prelude, expr))
            }
            NativeMapAction::SlotReadVal { map, slot } => {
                let (val_is_indirect, val_is_zst, _) = self.native_map_val_info(meta)?;
                let recv = self.native_map_recv(*map)?;
                if val_is_zst {
                    if !jsast::is_droppable(&recv) {
                        prelude.push(jsast::expr_stmt(recv));
                    }
                    let s = self.expr_of(*slot)?;
                    if !jsast::is_droppable(&s) {
                        prelude.push(jsast::expr_stmt(s));
                    }
                    return Ok(Lowered::Value(prelude, jsast::undefined()));
                }
                let expr = if meta.is_tier1() {
                    let recv = self.bind_if_complex(recv, &mut prelude);
                    let s = self.expr_of(*slot)?;
                    let s = self.bind_if_complex(s, &mut prelude);
                    jsast::index(jsast::member(recv, "v"), s)
                } else {
                    if !jsast::is_droppable(&recv) {
                        prelude.push(jsast::expr_stmt(recv));
                    }
                    let s = self.expr_of(*slot)?;
                    if (val_is_indirect && !meta.preserve_key()) || meta.unboxed_values() {
                        s
                    } else {
                        jsast::index(s, jsast::num(0))
                    }
                };
                Ok(Lowered::Value(prelude, expr))
            }
            NativeMapAction::SlotReadRef { map, slot, mutable } => {
                let (val_is_indirect, val_is_zst, val_align) = self.native_map_val_info(meta)?;
                if val_is_zst {
                    let recv = self.native_map_recv(*map)?;
                    if !jsast::is_droppable(&recv) {
                        prelude.push(jsast::expr_stmt(recv));
                    }
                    let s = self.expr_of(*slot)?;
                    if !jsast::is_droppable(&s) {
                        prelude.push(jsast::expr_stmt(s));
                    }
                    return Ok(Lowered::Value(
                        prelude,
                        ptr::slot(jsast::null(), jsast::num(val_align as f64)),
                    ));
                }
                if !meta.is_tier1() && !val_is_indirect && meta.unboxed_values() && *mutable {
                    return self.lower_unboxed_mut_slot_ref(meta, *map, *slot, prelude);
                }
                let recv = self.native_map_recv(*map)?;
                let expr = if meta.is_tier1() {
                    let recv = self.bind_if_complex(recv, &mut prelude);
                    let s = self.expr_of(*slot)?;
                    let s = self.bind_if_complex(s, &mut prelude);
                    if val_is_indirect {
                        jsast::index(jsast::member(recv, "v"), s)
                    } else {
                        ptr::slot(jsast::member(recv, "v"), s)
                    }
                } else {
                    if !jsast::is_droppable(&recv) {
                        prelude.push(jsast::expr_stmt(recv));
                    }
                    let s = self.expr_of(*slot)?;
                    if val_is_indirect {
                        if meta.preserve_key() {
                            jsast::index(s, jsast::num(0))
                        } else {
                            s
                        }
                    } else if meta.unboxed_values() {
                        ptr::slot(jsast::array(vec![s]), jsast::num(0))
                    } else {
                        ptr::slot(s, jsast::num(0))
                    }
                };
                Ok(Lowered::Value(prelude, expr))
            }
            NativeMapAction::SlotWriteVal { map, slot, val } => {
                let (val_is_indirect, val_is_zst, _) = self.native_map_val_info(meta)?;
                if val_is_zst {
                    let recv = self.native_map_recv(*map)?;
                    if !jsast::is_droppable(&recv) {
                        prelude.push(jsast::expr_stmt(recv));
                    }
                    let s = self.expr_of(*slot)?;
                    if !jsast::is_droppable(&s) {
                        prelude.push(jsast::expr_stmt(s));
                    }
                    let val_expr = self.expr_of(*val)?;
                    if !jsast::is_droppable(&val_expr) {
                        prelude.push(jsast::expr_stmt(val_expr));
                    }
                    return Ok(Lowered::Done(prelude));
                }
                if meta.is_tier1() {
                    let recv = self.native_map_recv(*map)?;
                    let recv = self.bind_if_complex(recv, &mut prelude);
                    let s = self.expr_of(*slot)?;
                    let s = self.bind_if_complex(s, &mut prelude);
                    let val_expr = self.expr_of(*val)?;
                    let val_expr = self.bind_if_complex(val_expr, &mut prelude);
                    prelude.push(jsast::assign_stmt(
                        AssignTarget::Index(Box::new(jsast::member(recv, "v")), Box::new(s)),
                        val_expr,
                    ));
                } else if !val_is_indirect && !meta.unboxed_values() {
                    let recv = self.native_map_recv(*map)?;
                    if !jsast::is_droppable(&recv) {
                        prelude.push(jsast::expr_stmt(recv));
                    }
                    let s = self.expr_of(*slot)?;
                    let s = self.bind_if_complex(s, &mut prelude);
                    let val_expr = self.expr_of(*val)?;
                    let val_expr = self.bind_if_complex(val_expr, &mut prelude);
                    prelude.push(jsast::assign_stmt(
                        AssignTarget::Index(Box::new(s), Box::new(jsast::num(0))),
                        val_expr,
                    ));
                } else {
                    return Err(decline(
                        OpClass::Statement,
                        "SlotWriteVal requires in-place mutable slot storage",
                    ));
                }
                Ok(Lowered::Done(prelude))
            }
            NativeMapAction::Tier1Field { map, field } => {
                let recv = self.native_map_recv(*map)?;
                let prop = match field {
                    Tier1ArrayField::Ctrl => "c",
                    Tier1ArrayField::Keys => "k",
                    Tier1ArrayField::Vals => "v",
                    Tier1ArrayField::Mask => "m",
                };
                Ok(Lowered::Value(prelude, jsast::member(recv, prop)))
            }
            NativeMapAction::Insert { map, key, val } => {
                self.lower_native_map_insert(op, nm, *map, *key, *val, prelude)
            }
            NativeMapAction::SetInsert { map, key } => {
                self.lower_native_set_insert(op, meta, *map, *key, prelude)
            }
            NativeMapAction::Remove { map, key } => {
                self.lower_native_map_remove(op, meta, *map, *key, prelude)
            }
            NativeMapAction::Clear { map } => {
                let recv = self.native_map_recv(*map)?;
                if let Some(layout) = meta.tier1_layout() {
                    prelude.push(jsast::expr_stmt(shim_call(
                        ShimHelper::T1Clear,
                        vec![recv, jsast::boolean(layout.val.is_js_array())],
                    )));
                } else if is_adaptive_str_map_meta(self.table, self.interns, meta) {
                    let recv_ref = self.bind_if_complex(recv, &mut prelude);
                    prelude.push(jsast::assign_stmt(
                        AssignTarget::member(recv_ref.clone(), "d"),
                        jsast::method_call(jsast::id("Object"), "create", vec![jsast::null()]),
                    ));
                    prelude.push(jsast::assign_stmt(
                        AssignTarget::member(recv_ref, "size"),
                        jsast::num(0),
                    ));
                } else {
                    prelude.push(jsast::expr_stmt(jsast::method_call(recv, "clear", vec![])));
                }
                Ok(Lowered::Done(prelude))
            }
            NativeMapAction::Reserve { map, additional } => {
                let recv = self.native_map_recv(*map)?;
                let add = self.expr_of(*additional)?;
                if meta.checks_hash_capacity {
                    let recv_ref = self.bind_if_complex(recv, &mut prelude);
                    let add_ref = self.bind_if_complex(add, &mut prelude);
                    prelude.push(jsast::if_(
                        jsast::binary(
                            BinOp::Gt,
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(recv_ref.clone(), "size"),
                                add_ref.clone(),
                            ),
                            jsast::num(HASH_MAX_ITEMS_32),
                        ),
                        vec![jsast::expr_stmt(shim_call(ShimHelper::CapOverflow, vec![]))],
                    ));
                    if let Some(layout) = meta.tier1_layout() {
                        prelude.push(jsast::expr_stmt(shim_call(
                            ShimHelper::T1Reserve,
                            vec![
                                recv_ref,
                                jsast::num(f64::from(layout.key.code())),
                                jsast::num(f64::from(layout.val.code())),
                                add_ref,
                            ],
                        )));
                    }
                } else if let Some(layout) = meta.tier1_layout() {
                    prelude.push(jsast::expr_stmt(shim_call(
                        ShimHelper::T1Reserve,
                        vec![
                            recv,
                            jsast::num(f64::from(layout.key.code())),
                            jsast::num(f64::from(layout.val.code())),
                            add,
                        ],
                    )));
                } else {
                    if !jsast::is_droppable(&recv) {
                        prelude.push(jsast::expr_stmt(recv));
                    }
                    if !jsast::is_droppable(&add) {
                        prelude.push(jsast::expr_stmt(add));
                    }
                }
                Ok(Lowered::Done(prelude))
            }
        }
    }

    /// Lowers a Tier-1 probe for `key_kind`. Under `ReleaseSpeed`, inlines `U32`/`I32` linear
    /// probes directly so hot integer-keyed map lookup loops avoid megamorphic `__rt.t1_find_*`
    /// call overhead and let V8 hoist `m.m`/`m.size`/`m.s`/`m.c`/`m.k` out of loops; under
    /// `ReleaseSize`/dev (and for `F64` packed keys), delegates to `__rt.t1_find_*`.
    fn emit_tier1_find(
        &mut self,
        key_kind: Tier1KeyKind,
        recv: Expr,
        key_expr: Expr,
        prelude: &mut Vec<Stmt>,
    ) -> Expr {
        if self.opts.profile() != Some(mires_object::opts::Profile::ReleaseSpeed)
            || !matches!(key_kind, Tier1KeyKind::U32 | Tier1KeyKind::I32)
        {
            return shim_call(tier1_find_helper(key_kind), vec![recv, key_expr]);
        }
        let m_ref = self.bind_if_complex(recv, prelude);
        let k_ref = self.bind_if_complex(key_expr, prelude);
        let (slot_stmt, slot_name) = self.temp_let(jsast::num(-1));
        prelude.push(slot_stmt);
        let (mk_stmt, mk_id) = self.temp(jsast::member(m_ref.clone(), "m"));
        prelude.push(mk_stmt);
        let (h_stmt, h_name) = self.temp_let(jsast::binary(
            BinOp::BitOr,
            jsast::binary(
                BinOp::BitXor,
                k_ref.clone(),
                jsast::member(m_ref.clone(), "s"),
            ),
            jsast::num(0),
        ));
        let h_id = jsast::id(h_name.clone());
        let (tg_stmt, tg_id) = self.temp(jsast::binary(
            BinOp::BitOr,
            jsast::num(128),
            jsast::binary(BinOp::UShr, h_id.clone(), jsast::num(25)),
        ));
        let (c_stmt, c_id) = self.temp(jsast::member(m_ref.clone(), "c"));
        let (ka_stmt, ka_id) = self.temp(jsast::member(m_ref.clone(), "k"));
        let (i_stmt, i_name) =
            self.temp_let(jsast::binary(BinOp::BitAnd, h_id.clone(), mk_id.clone()));
        let i_id = jsast::id(i_name.clone());
        let (b_stmt, b_id) = self.temp(jsast::index(c_id, i_id.clone()));
        let probe_body = vec![
            h_stmt,
            jsast::assign_stmt(
                AssignTarget::ident(h_name.clone()),
                jsast::method_call(
                    jsast::id("Math"),
                    "imul",
                    vec![
                        jsast::binary(
                            BinOp::BitXor,
                            h_id.clone(),
                            jsast::binary(BinOp::UShr, h_id.clone(), jsast::num(16)),
                        ),
                        jsast::num(0x85eb_ca6bu32 as f64),
                    ],
                ),
            ),
            jsast::assign_stmt(
                AssignTarget::ident(h_name.clone()),
                jsast::method_call(
                    jsast::id("Math"),
                    "imul",
                    vec![
                        jsast::binary(
                            BinOp::BitXor,
                            h_id.clone(),
                            jsast::binary(BinOp::UShr, h_id.clone(), jsast::num(13)),
                        ),
                        jsast::num(0xc2b2_ae35u32 as f64),
                    ],
                ),
            ),
            jsast::assign_stmt(
                AssignTarget::ident(h_name),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(
                        BinOp::BitXor,
                        h_id.clone(),
                        jsast::binary(BinOp::UShr, h_id, jsast::num(16)),
                    ),
                    jsast::num(0),
                ),
            ),
            tg_stmt,
            c_stmt,
            ka_stmt,
            i_stmt,
            jsast::while_(
                jsast::boolean(true),
                vec![
                    b_stmt,
                    jsast::if_(
                        jsast::binary(BinOp::StrictEq, b_id.clone(), jsast::num(0)),
                        vec![Stmt::Break(None)],
                    ),
                    jsast::if_(
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(BinOp::StrictEq, b_id, tg_id),
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::index(ka_id, i_id.clone()),
                                k_ref,
                            ),
                        ),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::ident(slot_name.clone()),
                                i_id.clone(),
                            ),
                            Stmt::Break(None),
                        ],
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident(i_name),
                        jsast::binary(
                            BinOp::BitAnd,
                            jsast::binary(BinOp::Add, i_id, jsast::num(1)),
                            mk_id.clone(),
                        ),
                    ),
                ],
            ),
        ];
        prelude.push(jsast::if_(
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ge, mk_id, jsast::num(0)),
                jsast::binary(BinOp::StrictNe, jsast::member(m_ref, "size"), jsast::num(0)),
            ),
            probe_body,
        ));
        jsast::id(slot_name)
    }

    fn emit_native_map_new(&mut self, meta: NativeMapMeta) -> Expr {
        if is_adaptive_str_map_meta(self.table, self.interns, meta) {
            return jsast::object_of(vec![
                ("m", jsast::null()),
                (
                    "d",
                    jsast::method_call(jsast::id("Object"), "create", vec![jsast::null()]),
                ),
                ("size", jsast::num(0)),
            ]);
        }
        match meta.storage {
            NativeMapStorage::JsMap { .. } => jsast::new(jsast::id("Map"), vec![]),
            NativeMapStorage::JsSet => jsast::new(jsast::id("Set"), vec![]),
            NativeMapStorage::Tier1Map { layout, .. } => shim_call(
                ShimHelper::T1New,
                vec![
                    jsast::num(f64::from(layout.key.code())),
                    jsast::num(f64::from(layout.val.code())),
                    jsast::num(0),
                ],
            ),
            NativeMapStorage::Tier1Set { key, .. } => shim_call(
                ShimHelper::T1New,
                vec![
                    jsast::num(f64::from(key.code())),
                    jsast::num(f64::from(Tier1ValKind::None.code())),
                    jsast::num(0),
                ],
            ),
        }
    }

    fn native_map_recv(&mut self, map: ValueId) -> Res<Expr> {
        let expr = self.expr_of(map)?;
        let ty = self.ty_of(map)?;
        if value::is_slot(self.table, ty) {
            Ok(ptr::slot_element(expr))
        } else {
            Ok(expr)
        }
    }

    fn native_map_val_info(&self, meta: NativeMapMeta) -> Res<(bool, bool, u64)> {
        let Some(raw_v_ty) = meta.val_ty() else {
            return Ok((false, true, 1));
        };
        let peeled = self.table.peeled(raw_v_ty);
        let desc = self
            .table
            .get(peeled)
            .ok_or_else(|| decline(OpClass::Statement, "missing NativeMap value type"))?;
        let align = desc.layout.align().unwrap_or(1).max(1);
        Ok((desc.js.is_indirect, desc.layout.is_zst(), align))
    }

    fn bind_if_complex(&mut self, expr: Expr, prelude: &mut Vec<Stmt>) -> Expr {
        self.bind_atom(prelude, expr).into_expr()
    }

    fn const_u32_le(&self, v: ValueId, bound: u32) -> bool {
        let Some(op) = self.def_of(v) else {
            return false;
        };
        matches!(
            op.kind,
            OpKind::Const(ConstTree::Scalar {
                bits,
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
            }) if (bits as u32) <= bound
        )
    }

    fn emit_native_map_key(
        &mut self,
        meta: NativeMapMeta,
        key: NativeMapKey,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Expr> {
        self.emit_native_map_key_inner(meta, key, None, prelude)
    }

    /// Lowers `key` into its physical lookup key expression and, when `preserve_key` is true,
    /// returns the original key operand pre-evaluated and bound in `prelude` strictly before any
    /// subsequent value evaluation or map probe. When `orig_id == key.primary_val()`, evaluates
    /// that operand once and shares its bound atom between the physical key and preserved entry.
    fn emit_native_map_key_and_orig(
        &mut self,
        meta: NativeMapMeta,
        key: NativeMapKey,
        preserve_key: bool,
        prelude: &mut Vec<Stmt>,
    ) -> Res<(Expr, Option<Expr>)> {
        if !preserve_key {
            let key_expr = self.emit_native_map_key(meta, key, prelude)?;
            return Ok((key_expr, None));
        }
        let orig_id = key.preserve_orig().unwrap_or_else(|| key.primary_val());
        if orig_id == key.primary_val() {
            let primary = self.expr_of(orig_id)?;
            let orig_ref = self.bind_if_complex(primary, prelude);
            let key_expr =
                self.emit_native_map_key_inner(meta, key, Some(orig_ref.clone()), prelude)?;
            let key_ref = self.bind_if_complex(key_expr, prelude);
            Ok((key_ref, Some(orig_ref)))
        } else {
            let key_expr = self.emit_native_map_key(meta, key, prelude)?;
            let key_ref = self.bind_if_complex(key_expr, prelude);
            let orig_raw = self.expr_of(orig_id)?;
            let orig_ref = self.bind_if_complex(orig_raw, prelude);
            Ok((key_ref, Some(orig_ref)))
        }
    }

    fn emit_native_map_key_inner(
        &mut self,
        meta: NativeMapMeta,
        key: NativeMapKey,
        primary_override: Option<Expr>,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Expr> {
        match key {
            NativeMapKey::Direct { val, is_bool } => {
                let primary = match primary_override {
                    Some(e) => e,
                    None => self.expr_of(val)?,
                };
                let tier1_key_is_bool = meta.tier1_key().is_some_and(|(_, b)| b);
                if meta.is_tier1() && (is_bool || tier1_key_is_bool) {
                    Ok(jsast::cond(primary, jsast::num(1), jsast::num(0)))
                } else {
                    Ok(primary)
                }
            }
            NativeMapKey::PackedPair {
                first,
                second,
                a_bits,
                b_bits,
                a_bool,
                b_bool,
            } => {
                let primary = match primary_override {
                    Some(e) => e,
                    None => self.expr_of(first)?,
                };
                let secondary = self.expr_of(second)?;
                let a = unsigned_part(primary, a_bits, a_bool);
                let b = unsigned_part(secondary, b_bits, b_bool);
                if u16::from(a_bits) + u16::from(b_bits) <= 32 {
                    let shifted = jsast::binary(BinOp::Shl, a, jsast::num(f64::from(b_bits)));
                    Ok(jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::BitOr, shifted, b),
                        jsast::num(0),
                    ))
                } else {
                    let mult = (1u64 << b_bits) as f64;
                    Ok(jsast::binary(
                        BinOp::Add,
                        jsast::binary(BinOp::Mul, a, jsast::num(mult)),
                        b,
                    ))
                }
            }
            NativeMapKey::StrRef { val } => {
                let primary = match primary_override {
                    Some(e) => e,
                    None => self.expr_of(val)?,
                };
                if self.str_repr.is_fat() {
                    let s = self.bind_if_complex(primary, prelude);
                    Ok(shim_call(
                        ShimHelper::BstrOf,
                        vec![
                            ptr::slot_buf(s.clone()),
                            ptr::slot_off(s.clone()),
                            ptr::slot_len(s),
                        ],
                    ))
                } else {
                    Ok(primary)
                }
            }
            NativeMapKey::OwnedString { val, .. } => {
                let primary = match primary_override {
                    Some(e) => e,
                    None => self.expr_of(val)?,
                };
                if self.heap().native_string_enabled() {
                    Ok(jsast::member(primary, "s"))
                } else {
                    let peeled_k = self.table.peeled(meta.key_ty);
                    let native_vec_field =
                        native_vec_string_field_with_ty(self.table, self.interns, peeled_k)
                            .and_then(|(vec_key, vec_ty)| match self.vec_tier(vec_ty) {
                                VecTier::Native { bare, .. } => Some((vec_key, bare)),
                                VecTier::Baseline | VecTier::Soa { .. } => None,
                            });
                    if let Some((vec_key, bare)) = native_vec_field {
                        let vec_expr =
                            self.bind_if_complex(jsast::member(primary, vec_key), prelude);
                        let (buf, len) = if bare {
                            (vec_expr.clone(), jsast::member(vec_expr, "length"))
                        } else {
                            (
                                jsast::member(vec_expr.clone(), "buf"),
                                jsast::member(vec_expr, "len"),
                            )
                        };
                        Ok(shim_call(ShimHelper::BstrOf, vec![buf, jsast::num(0), len]))
                    } else {
                        let layout = BaselineStringLayout::of(self.table, self.interns, peeled_k)
                            .ok_or_else(|| {
                            decline(OpClass::Statement, "missing baseline String layout")
                        })?;
                        let k_ref = self.bind_if_complex(primary, prelude);
                        let ptr_expr = self
                            .bind_if_complex(layout.member(k_ref.clone(), &layout.ptr), prelude);
                        let len_expr = layout.member(k_ref, &layout.len);
                        Ok(shim_call(
                            ShimHelper::BstrOf,
                            vec![
                                ptr::slot_buf(ptr_expr.clone()),
                                ptr::slot_off(ptr_expr),
                                len_expr,
                            ],
                        ))
                    }
                }
            }
            NativeMapKey::U16SliceRef { val } => {
                let primary = match primary_override {
                    Some(e) => e,
                    None => self.expr_of(val)?,
                };
                if self.utf16_str_enabled() {
                    Ok(primary)
                } else {
                    let (buf, off, len) = self.native_map_slice_parts(val, primary, prelude);
                    Ok(shim_call(ShimHelper::U16Key, vec![buf, off, len]))
                }
            }
            NativeMapKey::OwnedU16Vec { val, .. } => {
                let primary = match primary_override {
                    Some(e) => e,
                    None => self.expr_of(val)?,
                };
                match self.vec_tier(meta.key_ty) {
                    VecTier::Native {
                        utf16_str: true, ..
                    } => Ok(jsast::member(primary, "buf")),
                    VecTier::Native { bare, .. } => {
                        let v_ref = self.bind_if_complex(primary, prelude);
                        let (buf, len) = if bare {
                            (v_ref.clone(), jsast::member(v_ref, "length"))
                        } else {
                            (
                                jsast::member(v_ref.clone(), "buf"),
                                jsast::member(v_ref, "len"),
                            )
                        };
                        Ok(shim_call(ShimHelper::U16Key, vec![buf, jsast::num(0), len]))
                    }
                    VecTier::Baseline | VecTier::Soa { .. } => {
                        let peeled_k = self.table.peeled(meta.key_ty);
                        let layout = BaselineStringLayout::of_vec(
                            self.table,
                            self.interns,
                            peeled_k,
                            is_u16_ty,
                        )
                        .ok_or_else(|| {
                            decline(OpClass::Statement, "missing baseline Vec<u16> layout")
                        })?;
                        let k_ref = self.bind_if_complex(primary, prelude);
                        let ptr_expr = self
                            .bind_if_complex(layout.member(k_ref.clone(), &layout.ptr), prelude);
                        let len_expr = layout.member(k_ref, &layout.len);
                        Ok(shim_call(
                            ShimHelper::U16Key,
                            vec![
                                ptr::slot_buf(ptr_expr.clone()),
                                ptr::slot_off(ptr_expr),
                                len_expr,
                            ],
                        ))
                    }
                }
            }
            NativeMapKey::U8SliceRef { val } => {
                let primary = match primary_override {
                    Some(e) => e,
                    None => self.expr_of(val)?,
                };
                let (buf, off, len) = self.native_map_slice_parts(val, primary, prelude);
                Ok(shim_call(ShimHelper::BstrOf, vec![buf, off, len]))
            }
            NativeMapKey::OwnedU8Vec { val, .. } => {
                let primary = match primary_override {
                    Some(e) => e,
                    None => self.expr_of(val)?,
                };
                match self.vec_tier(meta.key_ty) {
                    VecTier::Native { bare, .. } => {
                        let v_ref = self.bind_if_complex(primary, prelude);
                        let (buf, len) = if bare {
                            (v_ref.clone(), jsast::member(v_ref, "length"))
                        } else {
                            (
                                jsast::member(v_ref.clone(), "buf"),
                                jsast::member(v_ref, "len"),
                            )
                        };
                        Ok(shim_call(ShimHelper::BstrOf, vec![buf, jsast::num(0), len]))
                    }
                    VecTier::Baseline | VecTier::Soa { .. } => {
                        let peeled_k = self.table.peeled(meta.key_ty);
                        let layout = BaselineStringLayout::of_vec(
                            self.table,
                            self.interns,
                            peeled_k,
                            is_u8_ty,
                        )
                        .ok_or_else(|| {
                            decline(OpClass::Statement, "missing baseline Vec<u8> layout")
                        })?;
                        let k_ref = self.bind_if_complex(primary, prelude);
                        let ptr_expr = self
                            .bind_if_complex(layout.member(k_ref.clone(), &layout.ptr), prelude);
                        let len_expr = layout.member(k_ref, &layout.len);
                        Ok(shim_call(
                            ShimHelper::BstrOf,
                            vec![
                                ptr::slot_buf(ptr_expr.clone()),
                                ptr::slot_off(ptr_expr),
                                len_expr,
                            ],
                        ))
                    }
                }
            }
        }
    }

    fn native_map_slice_parts(
        &mut self,
        _val: ValueId,
        expr: Expr,
        prelude: &mut Vec<Stmt>,
    ) -> (Expr, Expr, Expr) {
        if let Expr::Object(entries) = &expr {
            if entries.len() == 3
                && entries[0].0 == ptr::BUF
                && entries[1].0 == ptr::OFF
                && entries[2].0 == ptr::LEN
            {
                return (
                    entries[0].1.clone(),
                    entries[1].1.clone(),
                    entries[2].1.clone(),
                );
            }
        }
        let s = self.bind_if_complex(expr, prelude);
        (
            ptr::slot_buf(s.clone()),
            ptr::slot_off(s.clone()),
            ptr::slot_len(s),
        )
    }

    fn emit_option_none(&self, opt_ty: TypeId) -> Res<Expr> {
        let peeled = self.table.peeled(opt_ty);
        let Some(repr) = self.table.enum_repr(peeled) else {
            return Err(decline(OpClass::Statement, "missing Option enum repr"));
        };
        let variants = self.table.variants(peeled);
        let none_variant = variants
            .iter()
            .position(|v| v.fields.is_empty())
            .ok_or_else(|| decline(OpClass::Statement, "Option missing None variant"))?
            as u32;
        if let Some((nv, _, _)) = repr.niche_variants() {
            if nv == VariantIdx(none_variant) {
                if let Some(e) = value::niche_none_expr(self.table, repr) {
                    return Ok(e);
                }
            }
        }
        value::enum_value(self.table, self.interns, peeled, none_variant, Vec::new())
            .ok_or_else(|| decline(OpClass::Statement, "failed to build Option::None"))
    }

    fn emit_option_some(&self, opt_ty: TypeId, payload: Expr) -> Res<Expr> {
        let peeled = self.table.peeled(opt_ty);
        let variants = self.table.variants(peeled);
        let (some_variant, field_key) = variants
            .iter()
            .enumerate()
            .find_map(|(i, v)| {
                if v.fields.len() == 1 {
                    let key = value::field_key_name(self.interns, v.fields[FieldIdx(0)].key)
                        .unwrap_or_else(|| "_0".to_owned());
                    Some((i as u32, key))
                } else {
                    None
                }
            })
            .ok_or_else(|| decline(OpClass::Statement, "Option missing Some variant"))?;
        value::enum_value(
            self.table,
            self.interns,
            peeled,
            some_variant,
            vec![(field_key, payload)],
        )
        .ok_or_else(|| decline(OpClass::Statement, "failed to build Option::Some"))
    }

    fn lower_unboxed_mut_slot_ref(
        &mut self,
        meta: NativeMapMeta,
        map: ValueId,
        slot: ValueId,
        mut prelude: Vec<Stmt>,
    ) -> Res<Lowered> {
        let mut cur = slot;
        let mut probe_key = None;
        for _ in 0..8 {
            match self.def_of(cur).map(|d| &d.kind) {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => cur = *src,
                Some(OpKind::NativeMap(p)) => {
                    if let NativeMapAction::Probe { key, .. } = &p.action {
                        probe_key = Some(*key);
                    }
                    break;
                }
                _ => break,
            }
        }
        let Some(key) = probe_key else {
            return Err(decline(
                OpClass::Statement,
                "mutable unboxed SlotReadRef missing Probe definition",
            ));
        };
        let recv = self.native_map_recv(map)?;
        // Bind `map` and `key` into fresh `const` temps so the getter/setter closures capture
        // immutable values even if outer mutable `let` locals are later reassigned or coalesced.
        let (map_stmt, map_ref) = self.temp(recv);
        prelude.push(map_stmt);
        let key_expr = self.emit_native_map_key(meta, key, &mut prelude)?;
        let (key_stmt, key_ref) = self.temp(key_expr);
        prelude.push(key_stmt);
        let null_proto = || jsast::method_call(jsast::id("Object"), "create", vec![jsast::null()]);
        let (desc_stmt, desc_id) = self.temp(null_proto());
        prelude.push(desc_stmt);
        let adaptive = is_adaptive_str_map_meta(self.table, self.interns, meta);
        prelude.push(jsast::assign_stmt(
            AssignTarget::member(desc_id.clone(), "get"),
            jsast::arrow(
                vec![],
                if adaptive {
                    emit_adaptive_probe(map_ref.clone(), key_ref.clone(), false)
                } else {
                    jsast::method_call(map_ref.clone(), "get", vec![key_ref.clone()])
                },
            ),
        ));
        prelude.push(jsast::assign_stmt(
            AssignTarget::member(desc_id.clone(), "set"),
            if adaptive {
                jsast::arrow_block(
                    vec!["$v".to_owned()],
                    vec![jsast::assign_stmt(
                        AssignTarget::index(jsast::member(map_ref, "d"), key_ref),
                        jsast::id("$v"),
                    )],
                )
            } else {
                jsast::arrow(
                    vec!["$v".to_owned()],
                    jsast::method_call(map_ref, "set", vec![key_ref, jsast::id("$v")]),
                )
            },
        ));
        let slot_obj = jsast::method_call(
            jsast::id("Object"),
            "defineProperty",
            vec![null_proto(), jsast::string("_"), desc_id],
        );
        Ok(Lowered::Value(
            prelude,
            ptr::slot(slot_obj, jsast::string("_")),
        ))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles Tier-1, JsMap, and AdaptiveStrMap insert paths including dead-result fast paths"
    )]
    fn lower_native_map_insert(
        &mut self,
        op: &Op,
        nm: &NativeMapOp,
        map: ValueId,
        key: NativeMapKey,
        val: ValueId,
        mut prelude: Vec<Stmt>,
    ) -> Res<Lowered> {
        let meta = nm.meta;
        let (val_is_indirect, val_is_zst, _) = self.native_map_val_info(meta)?;
        let recv_expr = self.native_map_recv(map)?;
        let recv = self.bind_if_complex(recv_expr, &mut prelude);
        let (key_expr, orig_expr) =
            self.emit_native_map_key_and_orig(meta, key, meta.preserve_key(), &mut prelude)?;
        // Bind `key` strictly before evaluating `val` so Rust left-to-right argument order
        // (`recv`, then `key`/`orig`, then `val`) holds even when `val` is a complex expression.
        let key_ref = self.bind_if_complex(key_expr, &mut prelude);
        let val_expr = if val_is_zst {
            let raw = self.expr_of(val)?;
            if !jsast::is_droppable(&raw) {
                prelude.push(jsast::expr_stmt(raw));
            }
            // Store a non-`undefined` marker so `map.get(k) !== undefined` distinguishes presence
            // from absence on ZST-valued maps such as `BTreeSet` (`BTreeMap<K, ()>`).
            jsast::num(1)
        } else {
            // Evaluate and bind `val` strictly BEFORE mutating/probing the map (`t1_put`, `get`)
            // so expressions reading or mutating `map` (e.g. `let n = ids.len(); ids.insert(k, n)`)
            // observe pre-insert state.
            let raw = self.expr_of(val)?;
            self.bind_if_complex(raw, &mut prelude)
        };

        if let Some(layout) = meta.tier1_layout() {
            let dead = self.classify_native_map_result_dead(op.result);
            let call = shim_call(
                tier1_put_helper(layout.key),
                vec![
                    recv.clone(),
                    key_ref,
                    jsast::num(f64::from(layout.val.code())),
                ],
            );
            if dead.is_dead() {
                // Void / dead-result fast path: zero old-value read, zero Option boxing.
                if val_is_zst {
                    prelude.push(jsast::expr_stmt(call));
                } else {
                    let (idx_stmt, idx_id) = self.temp(call);
                    prelude.push(idx_stmt);
                    let slot_expr = jsast::cond(
                        jsast::binary(BinOp::Lt, idx_id.clone(), jsast::num(0)),
                        jsast::unary(mires_jsast::jsast::UnOp::BitNot, idx_id.clone()),
                        idx_id,
                    );
                    prelude.push(jsast::assign_stmt(
                        AssignTarget::Index(
                            Box::new(jsast::member(recv, "v")),
                            Box::new(slot_expr),
                        ),
                        val_expr,
                    ));
                }
                return Ok(self.finish_dead_native_map_result(op.result, dead, prelude));
            }
            let (idx_stmt, idx_id) = self.temp(call);
            prelude.push(idx_stmt);
            let res = op.result.expect("checked live result above");
            let opt_ty = self.ty_of(res)?;
            let none_e = self.emit_option_none(opt_ty)?;
            let (res_stmt, res_name) = self.temp_let(none_e);
            prelude.push(res_stmt);
            let miss_body = if val_is_zst {
                Vec::new()
            } else {
                vec![jsast::assign_stmt(
                    AssignTarget::Index(
                        Box::new(jsast::member(recv.clone(), "v")),
                        Box::new(jsast::unary(
                            mires_jsast::jsast::UnOp::BitNot,
                            idx_id.clone(),
                        )),
                    ),
                    val_expr.clone(),
                )]
            };
            let hit_body = if val_is_zst {
                let some_e = self.emit_option_some(opt_ty, jsast::undefined())?;
                vec![jsast::assign_stmt(
                    AssignTarget::ident(res_name.clone()),
                    some_e,
                )]
            } else {
                let (old_stmt, old_id) = self.temp(jsast::index(
                    jsast::member(recv.clone(), "v"),
                    idx_id.clone(),
                ));
                let some_e = self.emit_option_some(opt_ty, old_id)?;
                vec![
                    old_stmt,
                    jsast::assign_stmt(
                        AssignTarget::Index(
                            Box::new(jsast::member(recv, "v")),
                            Box::new(idx_id.clone()),
                        ),
                        val_expr,
                    ),
                    jsast::assign_stmt(AssignTarget::ident(res_name.clone()), some_e),
                ]
            };
            prelude.push(jsast::if_else(
                jsast::binary(BinOp::Lt, idx_id, jsast::num(0)),
                miss_body,
                hit_body,
            ));
            return Ok(Lowered::Value(prelude, jsast::id(res_name)));
        }

        // Tier-2 `JsMap` / `AdaptiveStrMap`.
        let adaptive = is_adaptive_str_map_meta(self.table, self.interns, meta);
        let dead = match op.result {
            None => DeadMapResult::DirectDead,
            Some(res) if !meta.preserve_key() => self.native_map_result_dead_kind(res),
            Some(_) => DeadMapResult::Live,
        };
        if dead.is_dead() {
            // Void / dead-result fast path: direct mutation when `!preserve_key`, zero Option wrap!
            if meta.preserve_key() {
                let orig_ref = orig_expr.expect("preserve_key always binds orig_expr");
                let (e_stmt, e_id) = self.temp(if adaptive {
                    emit_adaptive_probe(recv.clone(), key_ref.clone(), false)
                } else {
                    jsast::method_call(recv.clone(), "get", vec![key_ref.clone()])
                });
                prelude.push(e_stmt);
                let miss_stmts = if adaptive {
                    emit_adaptive_set_new_key_stmts(
                        recv,
                        key_ref,
                        jsast::array(vec![val_expr.clone(), orig_ref]),
                    )
                } else {
                    vec![jsast::expr_stmt(jsast::method_call(
                        recv,
                        "set",
                        vec![key_ref, jsast::array(vec![val_expr.clone(), orig_ref])],
                    ))]
                };
                prelude.push(jsast::if_else(
                    jsast::binary(BinOp::StrictEq, e_id.clone(), jsast::undefined()),
                    miss_stmts,
                    vec![jsast::assign_stmt(
                        AssignTarget::Index(Box::new(e_id), Box::new(jsast::num(0))),
                        val_expr,
                    )],
                ));
            } else {
                let stored = if val_is_indirect || meta.unboxed_values() {
                    val_expr
                } else {
                    jsast::array(vec![val_expr])
                };
                if adaptive {
                    let stored_ref = self.bind_if_complex(stored, &mut prelude);
                    prelude.push(jsast::if_(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::index(jsast::member(recv.clone(), "d"), key_ref.clone()),
                            jsast::undefined(),
                        ),
                        vec![jsast::expr_stmt(jsast::compound_assign(
                            CompoundOp::Add,
                            AssignTarget::member(recv.clone(), "size"),
                            jsast::num(1),
                        ))],
                    ));
                    prelude.push(jsast::assign_stmt(
                        AssignTarget::index(jsast::member(recv, "d"), key_ref),
                        stored_ref,
                    ));
                } else {
                    prelude.push(jsast::expr_stmt(jsast::method_call(
                        recv,
                        "set",
                        vec![key_ref, stored],
                    )));
                }
            }
            return Ok(self.finish_dead_native_map_result(op.result, dead, prelude));
        }
        let res = op.result.expect("checked live result above");

        let opt_ty = self.ty_of(res)?;
        let none_e = self.emit_option_none(opt_ty)?;
        let (e_stmt, e_id) = self.temp(if adaptive {
            emit_adaptive_probe(recv.clone(), key_ref.clone(), false)
        } else {
            jsast::method_call(recv.clone(), "get", vec![key_ref.clone()])
        });
        prelude.push(e_stmt);
        let (res_stmt, res_name) = self.temp_let(none_e);
        prelude.push(res_stmt);

        if meta.preserve_key() {
            let orig_ref = orig_expr.expect("preserve_key always binds orig_expr");
            let (old_stmt, old_id) = self.temp(jsast::index(e_id.clone(), jsast::num(0)));
            let some_e = self.emit_option_some(opt_ty, old_id)?;
            let miss_stmts = if adaptive {
                emit_adaptive_set_new_key_stmts(
                    recv,
                    key_ref,
                    jsast::array(vec![val_expr.clone(), orig_ref]),
                )
            } else {
                vec![jsast::expr_stmt(jsast::method_call(
                    recv,
                    "set",
                    vec![key_ref, jsast::array(vec![val_expr.clone(), orig_ref])],
                ))]
            };
            prelude.push(jsast::if_else(
                jsast::binary(BinOp::StrictEq, e_id.clone(), jsast::undefined()),
                miss_stmts,
                vec![
                    old_stmt,
                    jsast::assign_stmt(
                        AssignTarget::Index(Box::new(e_id), Box::new(jsast::num(0))),
                        val_expr,
                    ),
                    jsast::assign_stmt(AssignTarget::ident(res_name.clone()), some_e),
                ],
            ));
        } else if val_is_indirect || meta.unboxed_values() {
            let some_e = self.emit_option_some(opt_ty, e_id.clone())?;
            if adaptive {
                let val_ref = self.bind_if_complex(val_expr, &mut prelude);
                prelude.push(jsast::if_else(
                    jsast::binary(BinOp::StrictEq, e_id, jsast::undefined()),
                    emit_adaptive_set_new_key_stmts(recv.clone(), key_ref.clone(), val_ref.clone()),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::member(recv, "d"), key_ref),
                            val_ref,
                        ),
                        jsast::assign_stmt(AssignTarget::ident(res_name.clone()), some_e),
                    ],
                ));
            } else {
                prelude.push(jsast::expr_stmt(jsast::method_call(
                    recv,
                    "set",
                    vec![key_ref, val_expr],
                )));
                prelude.push(jsast::if_(
                    jsast::binary(BinOp::StrictNe, e_id, jsast::undefined()),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident(res_name.clone()),
                        some_e,
                    )],
                ));
            }
        } else {
            let (old_stmt, old_id) = self.temp(jsast::index(e_id.clone(), jsast::num(0)));
            let some_e = self.emit_option_some(opt_ty, old_id)?;
            let miss_stmts = if adaptive {
                emit_adaptive_set_new_key_stmts(recv, key_ref, jsast::array(vec![val_expr.clone()]))
            } else {
                vec![jsast::expr_stmt(jsast::method_call(
                    recv,
                    "set",
                    vec![key_ref, jsast::array(vec![val_expr.clone()])],
                ))]
            };
            prelude.push(jsast::if_else(
                jsast::binary(BinOp::StrictEq, e_id.clone(), jsast::undefined()),
                miss_stmts,
                vec![
                    old_stmt,
                    jsast::assign_stmt(
                        AssignTarget::Index(Box::new(e_id), Box::new(jsast::num(0))),
                        val_expr,
                    ),
                    jsast::assign_stmt(AssignTarget::ident(res_name.clone()), some_e),
                ],
            ));
        }
        Ok(Lowered::Value(prelude, jsast::id(res_name)))
    }

    fn lower_native_set_insert(
        &mut self,
        op: &Op,
        meta: NativeMapMeta,
        map: ValueId,
        key: NativeMapKey,
        mut prelude: Vec<Stmt>,
    ) -> Res<Lowered> {
        let recv_expr = self.native_map_recv(map)?;
        let recv = self.bind_if_complex(recv_expr, &mut prelude);
        let key_expr = self.emit_native_map_key(meta, key, &mut prelude)?;
        let dead = self.classify_native_map_result_dead(op.result);
        if let Some((key_kind, _)) = meta.tier1_key() {
            let call = shim_call(
                tier1_put_helper(key_kind),
                vec![
                    recv,
                    key_expr,
                    jsast::num(f64::from(Tier1ValKind::None.code())),
                ],
            );
            if dead.is_dead() {
                prelude.push(jsast::expr_stmt(call));
                Ok(self.finish_dead_native_map_result(op.result, dead, prelude))
            } else {
                Ok(Lowered::Value(
                    prelude,
                    jsast::binary(BinOp::Lt, call, jsast::num(0)),
                ))
            }
        } else if is_adaptive_str_map_meta(self.table, self.interns, meta) {
            let key_ref = self.bind_if_complex(key_expr, &mut prelude);
            if dead.is_dead() {
                prelude.push(jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::index(jsast::member(recv.clone(), "d"), key_ref.clone()),
                        jsast::undefined(),
                    ),
                    emit_adaptive_set_new_key_stmts(recv, key_ref, jsast::num(1)),
                ));
                Ok(self.finish_dead_native_map_result(op.result, dead, prelude))
            } else {
                let (res_stmt, res_name) = self.temp_let(jsast::boolean(false));
                prelude.push(res_stmt);
                let mut miss_body =
                    emit_adaptive_set_new_key_stmts(recv.clone(), key_ref.clone(), jsast::num(1));
                miss_body.push(jsast::assign_stmt(
                    AssignTarget::ident(res_name.clone()),
                    jsast::boolean(true),
                ));
                prelude.push(jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::index(jsast::member(recv, "d"), key_ref),
                        jsast::undefined(),
                    ),
                    miss_body,
                ));
                Ok(Lowered::Value(prelude, jsast::id(res_name)))
            }
        } else if dead.is_dead() {
            prelude.push(jsast::expr_stmt(jsast::method_call(
                recv,
                "add",
                vec![key_expr],
            )));
            Ok(self.finish_dead_native_map_result(op.result, dead, prelude))
        } else {
            let key_ref = self.bind_if_complex(key_expr, &mut prelude);
            let (sz_stmt, sz_id) = self.temp(jsast::member(recv.clone(), "size"));
            prelude.push(sz_stmt);
            prelude.push(jsast::expr_stmt(jsast::method_call(
                recv.clone(),
                "add",
                vec![key_ref],
            )));
            Ok(Lowered::Value(
                prelude,
                jsast::binary(BinOp::StrictNe, jsast::member(recv, "size"), sz_id),
            ))
        }
    }

    fn lower_native_map_remove(
        &mut self,
        op: &Op,
        meta: NativeMapMeta,
        map: ValueId,
        key: NativeMapKey,
        mut prelude: Vec<Stmt>,
    ) -> Res<Lowered> {
        let recv_expr = self.native_map_recv(map)?;
        let recv = self.bind_if_complex(recv_expr, &mut prelude);
        let key_expr = self.emit_native_map_key(meta, key, &mut prelude)?;
        let dead = self.classify_native_map_result_dead(op.result);
        let adaptive = is_adaptive_str_map_meta(self.table, self.interns, meta);
        if meta.is_set() {
            if let Some((key_kind, _)) = meta.tier1_key() {
                let call = shim_call(tier1_del_helper(key_kind), vec![recv, key_expr]);
                if dead.is_dead() {
                    prelude.push(jsast::expr_stmt(call));
                    Ok(self.finish_dead_native_map_result(op.result, dead, prelude))
                } else {
                    Ok(Lowered::Value(
                        prelude,
                        jsast::binary(BinOp::Ge, call, jsast::num(0)),
                    ))
                }
            } else if adaptive {
                let key_ref = self.bind_if_complex(key_expr, &mut prelude);
                if dead.is_dead() {
                    prelude.push(jsast::if_(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::index(jsast::member(recv.clone(), "d"), key_ref.clone()),
                            jsast::undefined(),
                        ),
                        emit_adaptive_delete_existing_stmts(recv, key_ref),
                    ));
                    Ok(self.finish_dead_native_map_result(op.result, dead, prelude))
                } else {
                    let (res_stmt, res_name) = self.temp_let(jsast::boolean(false));
                    prelude.push(res_stmt);
                    let mut hit_body =
                        emit_adaptive_delete_existing_stmts(recv.clone(), key_ref.clone());
                    hit_body.push(jsast::assign_stmt(
                        AssignTarget::ident(res_name.clone()),
                        jsast::boolean(true),
                    ));
                    prelude.push(jsast::if_(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::index(jsast::member(recv, "d"), key_ref),
                            jsast::undefined(),
                        ),
                        hit_body,
                    ));
                    Ok(Lowered::Value(prelude, jsast::id(res_name)))
                }
            } else {
                let call = jsast::method_call(recv, "delete", vec![key_expr]);
                if dead.is_dead() {
                    prelude.push(jsast::expr_stmt(call));
                    Ok(self.finish_dead_native_map_result(op.result, dead, prelude))
                } else {
                    Ok(Lowered::Value(prelude, call))
                }
            }
        } else if let Some(layout) = meta.tier1_layout() {
            let call = shim_call(tier1_del_helper(layout.key), vec![recv.clone(), key_expr]);
            if dead.is_dead() {
                prelude.push(jsast::expr_stmt(call));
                return Ok(self.finish_dead_native_map_result(op.result, dead, prelude));
            }
            let res = op.result.expect("checked live result above");
            let (_, val_is_zst, _) = self.native_map_val_info(meta)?;
            let opt_ty = self.ty_of(res)?;
            let none_e = self.emit_option_none(opt_ty)?;
            let (idx_stmt, idx_id) = self.temp(call);
            prelude.push(idx_stmt);
            let (res_stmt, res_name) = self.temp_let(none_e);
            prelude.push(res_stmt);
            let hit_body = if val_is_zst {
                let some_e = self.emit_option_some(opt_ty, jsast::undefined())?;
                vec![jsast::assign_stmt(
                    AssignTarget::ident(res_name.clone()),
                    some_e,
                )]
            } else {
                let (v_stmt, v_id) = self.temp(jsast::index(
                    jsast::member(recv.clone(), "v"),
                    idx_id.clone(),
                ));
                let some_e = self.emit_option_some(opt_ty, v_id)?;
                let mut body = vec![v_stmt];
                if layout.val.is_js_array() {
                    body.push(jsast::assign_stmt(
                        AssignTarget::Index(
                            Box::new(jsast::member(recv, "v")),
                            Box::new(idx_id.clone()),
                        ),
                        jsast::undefined(),
                    ));
                }
                body.push(jsast::assign_stmt(
                    AssignTarget::ident(res_name.clone()),
                    some_e,
                ));
                body
            };
            prelude.push(jsast::if_(
                jsast::binary(BinOp::Ge, idx_id, jsast::num(0)),
                hit_body,
            ));
            Ok(Lowered::Value(prelude, jsast::id(res_name)))
        } else {
            if dead.is_dead() {
                if adaptive {
                    let key_ref = self.bind_if_complex(key_expr, &mut prelude);
                    prelude.push(jsast::if_(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::index(jsast::member(recv.clone(), "d"), key_ref.clone()),
                            jsast::undefined(),
                        ),
                        emit_adaptive_delete_existing_stmts(recv, key_ref),
                    ));
                } else {
                    prelude.push(jsast::expr_stmt(jsast::method_call(
                        recv,
                        "delete",
                        vec![key_expr],
                    )));
                }
                return Ok(self.finish_dead_native_map_result(op.result, dead, prelude));
            }
            let res = op.result.expect("checked live result above");
            let (val_is_indirect, _, _) = self.native_map_val_info(meta)?;
            let key_ref = self.bind_if_complex(key_expr, &mut prelude);
            let (e_stmt, e_id) = self.temp(if adaptive {
                emit_adaptive_probe(recv.clone(), key_ref.clone(), false)
            } else {
                jsast::method_call(recv.clone(), "get", vec![key_ref.clone()])
            });
            prelude.push(e_stmt);
            let opt_ty = self.ty_of(res)?;
            let none_e = self.emit_option_none(opt_ty)?;
            let (res_stmt, res_name) = self.temp_let(none_e);
            prelude.push(res_stmt);
            let unwrapped = if (val_is_indirect && !meta.preserve_key()) || meta.unboxed_values() {
                e_id.clone()
            } else {
                jsast::index(e_id.clone(), jsast::num(0))
            };
            let some_e = self.emit_option_some(opt_ty, unwrapped)?;
            let mut hit_stmts = if adaptive {
                emit_adaptive_delete_existing_stmts(recv, key_ref)
            } else {
                vec![jsast::expr_stmt(jsast::method_call(
                    recv,
                    "delete",
                    vec![key_ref],
                ))]
            };
            hit_stmts.push(jsast::assign_stmt(
                AssignTarget::ident(res_name.clone()),
                some_e,
            ));
            prelude.push(jsast::if_(
                jsast::binary(BinOp::StrictNe, e_id, jsast::undefined()),
                hit_stmts,
            ));
            Ok(Lowered::Value(prelude, jsast::id(res_name)))
        }
    }

    fn classify_native_map_result_dead(&self, result: Option<ValueId>) -> DeadMapResult {
        match result {
            None => DeadMapResult::DirectDead,
            Some(res) => self.native_map_result_dead_kind(res),
        }
    }

    /// Classifies whether `res` has zero live uses in `self.func` beyond provably-skipped
    /// `OpKind::Drop` ops (directly, or through `OpKind::Move` / non-cloning `OpKind::Copy`
    /// chains), so `NativeMap::Insert` / `SetInsert` / `Remove` can take the void mutation fast
    /// path with zero pre-lookup or `Option` allocation.
    fn native_map_result_dead_kind(&self, res: ValueId) -> DeadMapResult {
        if self.is_inline(res)
            && (self.is_i64_pair_value(res)
                || self.is_i128_limbs_value(res)
                || self.is_null_niche_i64_value(res)
                || self.state.special_value(res).is_some())
        {
            return DeadMapResult::Live;
        }
        let mut via_moves = false;
        let mut visited = std::collections::BTreeSet::from([res]);
        let mut stack = vec![res];
        while let Some(cur) = stack.pop() {
            if visited.len() > 16 {
                return DeadMapResult::Live;
            }
            for block in &self.func.blocks {
                if block.term.uses().contains(&cur) {
                    return DeadMapResult::Live;
                }
                for op in block.all_ops() {
                    if !op.kind.uses().contains(&cur) {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue,
                        } if *r == cur
                            && path.is_empty()
                            && self.drop_is_noop_in_js(&Root::Value(*r), path, *glue) => {}
                        OpKind::Move(src) if *src == cur => {
                            let Some(next) = op.result else {
                                return DeadMapResult::Live;
                            };
                            via_moves = true;
                            if visited.insert(next) {
                                stack.push(next);
                            }
                        }
                        OpKind::Copy(src) if *src == cur => {
                            let Some(next) = op.result else {
                                return DeadMapResult::Live;
                            };
                            if self
                                .func
                                .values
                                .get(cur)
                                .is_none_or(|d| self.table.needs_clone(d.ty))
                            {
                                return DeadMapResult::Live;
                            }
                            via_moves = true;
                            if visited.insert(next) {
                                stack.push(next);
                            }
                        }
                        _ => return DeadMapResult::Live,
                    }
                }
            }
        }
        if via_moves {
            DeadMapResult::DeadViaMoves
        } else {
            DeadMapResult::DirectDead
        }
    }

    /// Completes a dead-result `NativeMap` mutation: returns `Lowered::Value(prelude, undefined)`
    /// when `result` was fused inline or feeds dead `Move`/`Copy` aliases, and
    /// `Lowered::Done(prelude)` otherwise.
    fn finish_dead_native_map_result(
        &self,
        result: Option<ValueId>,
        dead: DeadMapResult,
        prelude: Vec<Stmt>,
    ) -> Lowered {
        debug_assert!(
            !prelude.is_empty(),
            "dead-result NativeMap fast path must emit its side-effecting mutation in prelude"
        );
        match (result, dead) {
            (Some(_), DeadMapResult::DeadViaMoves) => Lowered::Value(prelude, jsast::undefined()),
            (Some(res), DeadMapResult::DirectDead) if self.is_inline(res) => {
                Lowered::Value(prelude, jsast::undefined())
            }
            _ => Lowered::Done(prelude),
        }
    }

    fn temp_let(&mut self, init: Expr) -> (Stmt, String) {
        self.temp_var(init)
    }
}

#[cfg(test)]
mod w9b_tests {
    use super::*;
    use crate::item::JsName;
    use mires_jir_ssa::repr::{FuncBuilder, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::{Interns, StrId};
    use mires_object::jir::origin::{OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, DefinitionId, DirectItemRef, DropGlue, FnBody, ItemId,
        Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, DropKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, JsFacts,
        JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructBoundaryKind,
        StructCandidate, StructMeta, TypeDescriptor, TypeKind, VariantDescriptor, WireEnumRepr,
    };
    use std::collections::BTreeMap;

    const O: OriginId = OriginId(0);

    fn item_id(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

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
        reason = "builds Option<String> and Option<CustomDrop> NativeMap fixtures covering Insert/Remove dead-result fast paths and fail-closed negatives"
    )]
    fn dead_result_native_map_insert_and_remove_skip_get_and_fail_closed() {
        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_str = interns.intern_str("String");
        let s_custom = interns.intern_str("CustomDrop");
        let s_hm = interns.intern_str("HostHashMap");
        let s_dg_opt_str = interns.intern_str("dg_opt_str");
        let s_dg_opt_custom = interns.intern_str("dg_opt_custom");

        let unit_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let str_ty = TypeId(3);
        let custom_ty = TypeId(4);
        let map_str_ty = TypeId(5);
        let map_custom_ty = TypeId(6);
        let opt_str_ty = TypeId(7);
        let opt_custom_ty = TypeId(8);
        let mut_map_str_ref = TypeId(9);
        let mut_map_custom_ref = TypeId(10);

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
        let mut str_desc = mk_desc(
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
        );
        str_desc.layout = str_desc.layout.with_drop(DropKind::Structural);
        interns.types.insert(str_desc);

        let mut custom_desc = mk_desc(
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
                    name: s_custom,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        );
        custom_desc.layout = custom_desc.layout.with_drop(DropKind::Own);
        interns.types.insert(custom_desc);

        for (id, val_ty) in [(5u128, str_ty), (6, custom_ty)] {
            interns.types.insert(mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 20,
                    },
                    args: vec![u32_ty, val_ty],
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
        for (id, payload_ty, drop_kind) in [
            (7u128, str_ty, DropKind::Structural),
            (8, custom_ty, DropKind::Structural),
        ] {
            let mut opt_desc = mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 30,
                    },
                    args: vec![payload_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                fields: IndexVec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_some,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: payload_ty,
                                    offset: 0,
                                }]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                12,
                true,
            );
            opt_desc.layout = opt_desc.layout.with_drop(drop_kind);
            opt_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            interns.types.insert(opt_desc);
        }
        for (id, pointee) in [(9u128, map_str_ty), (10, map_custom_ty)] {
            let mut r = mk_desc(
                id,
                TypeKind::Reference {
                    pointee,
                    mutable: true,
                },
                4,
                false,
            );
            r.js.shape = JsShape::Pointer(PointerForm::Slot);
            interns.types.insert(r);
        }

        let lower_case = |fn_name: &str,
                          is_insert: bool,
                          use_custom: bool,
                          preserve_key: bool,
                          drop_mode: u8,
                          return_discr: bool|
         -> String {
            let (map_ty, map_ref, val_ty, opt_ty, dg_name) = if use_custom {
                (
                    map_custom_ty,
                    mut_map_custom_ref,
                    custom_ty,
                    opt_custom_ty,
                    s_dg_opt_custom,
                )
            } else {
                (
                    map_str_ty,
                    mut_map_str_ref,
                    str_ty,
                    opt_str_ty,
                    s_dg_opt_str,
                )
            };
            let ret_ty = if return_discr { u32_ty } else { unit_ty };
            let args = if is_insert {
                vec![map_ref, u32_ty, val_ty]
            } else {
                vec![map_ref, u32_ty]
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    ..AbiSignature::default()
                },
                arguments: args,
                result: ret_ty,
            };
            let mut b = FuncBuilder::new(item_id(1), sig.clone());
            let m = b.param(map_ref, O);
            let k = b.param(u32_ty, O);
            let meta = NativeMapMeta {
                map_ty,
                key_ty: u32_ty,
                storage: NativeMapStorage::JsMap {
                    val_ty,
                    unboxed_values: true,
                    preserve_key,
                    is_btree_str: false,
                },
                checks_hash_capacity: false,
            };
            let key = NativeMapKey::Direct {
                val: k,
                is_bool: false,
            };
            let action = if is_insert {
                let v = b.param(val_ty, O);
                NativeMapAction::Insert {
                    map: m,
                    key,
                    val: v,
                }
            } else {
                NativeMapAction::Remove { map: m, key }
            };
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeMap(Box::new(NativeMapOp { meta, action })),
                opt_ty,
                O,
            );
            match drop_mode {
                0 => {} // zero uses
                1 => {
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Drop {
                            root: Root::Value(res),
                            path: Vec::new(),
                            glue: DropGlue::None,
                        },
                        O,
                    );
                }
                _ => {
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Drop {
                            root: Root::Value(res),
                            path: Vec::new(),
                            glue: DropGlue::Direct(DirectItemRef {
                                item: item_id(50),
                                link_name: dg_name,
                            }),
                        },
                        O,
                    );
                }
            }
            if return_discr {
                let d = b.op(FuncBuilder::ENTRY, OpKind::Discriminant(res), u32_ty, O);
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(d)));
            } else {
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            }
            let func = b.finish();
            let js_name = JsName::new(fn_name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id(1)));
            let dummy_body = Body::Function(FnBody {
                item: item_id(1),
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let origins = OriginTable::empty(StrId(0));
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default().with_native_string(true);
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let drop_glue = BTreeMap::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        // 1. Positives: Insert & Remove with zero uses, DropGlue::None, and skipped DropGlue::Direct(Option<String>).
        for drop_mode in [0u8, 1, 2] {
            let js_ins = lower_case("do_ins", true, false, false, drop_mode, false);
            assert!(
                js_ins.contains(".set(") && !js_ins.contains(".get(") && !js_ins.contains("dg_opt_str"),
                "dead-result Insert (drop_mode={drop_mode}) must emit direct .set with zero .get:\n{js_ins}"
            );
            let js_rem = lower_case("do_rem", false, false, false, drop_mode, false);
            assert!(
                (js_rem.contains(".delete(") || js_rem.contains("[\"delete\"]("))
                    && !js_rem.contains(".get(")
                    && !js_rem.contains("dg_opt_str"),
                "dead-result Remove (drop_mode={drop_mode}) must emit direct .delete with zero .get:\n{js_rem}"
            );
        }

        // Verify emitted JS executes cleanly under `'use strict'` in Node.js!
        let js_ins = lower_case("do_ins", true, false, false, 2, false);
        let js_rem = lower_case("do_rem", false, false, false, 2, false);
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             {js_ins}\n{js_rem}\n\
             const m = new Map();\n\
             do_ins(m, 7, {{ s: 'hi', cap: 2 }});\n\
             assert.equal(m.get(7).s, 'hi');\n\
             do_rem(m, 7);\n\
             assert.equal(m.has(7), false);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "dead-result NativeMap Node check failed:\n{}\nJS:\n{js_ins}\n{js_rem}",
            String::from_utf8_lossy(&out.stderr)
        );

        // 2. Fail closed: live Discriminant use must keep `.get(`.
        let js_live_ins = lower_case("live_ins", true, false, false, 0, true);
        assert!(
            js_live_ins.contains(".get("),
            "live-result Insert must retain .get:\n{js_live_ins}"
        );
        let js_live_rem = lower_case("live_rem", false, false, false, 0, true);
        assert!(
            js_live_rem.contains(".get("),
            "live-result Remove must retain .get:\n{js_live_rem}"
        );

        // 3. Fail closed: custom Drop on `Option<CustomDrop>` must keep `.get(` and call `dg_opt_custom`!
        let js_custom_ins = lower_case("custom_ins", true, true, false, 2, false);
        assert!(
            js_custom_ins.contains(".get(") && js_custom_ins.contains("dg_opt_custom"),
            "Insert returning Option<CustomDrop> must retain .get and drop glue:\n{js_custom_ins}"
        );
        let js_custom_rem = lower_case("custom_rem", false, true, false, 2, false);
        assert!(
            js_custom_rem.contains(".get(") && js_custom_rem.contains("dg_opt_custom"),
            "Remove returning Option<CustomDrop> must retain .get and drop glue:\n{js_custom_rem}"
        );

        // 4. Fail closed: `preserve_key: true` on Insert must keep `.get(`!
        let js_preserve_ins = lower_case("preserve_ins", true, false, true, 0, false);
        assert!(
            js_preserve_ins.contains(".get("),
            "preserve_key Insert must retain .get:\n{js_preserve_ins}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers DeadViaMoves void Insert/Remove and AdaptiveStrMap SSA lowering + Node execution"
    )]
    fn dead_via_moves_and_adaptive_str_ssa_lowering_execute_in_node() {
        use crate::jir::ItemSummary;
        use mires_jir_ssa::repr::{
            FuncBuilder, NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp,
            NativeMapStorage, OpKind, RTerm, Root,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::{Interns, StrId};
        use mires_object::jir::origin::{OriginId, OriginTable};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, DefinitionId, DropGlue, FnBody, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth,
            JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, StructBoundaryKind,
            StructMeta, TypeDescriptor, TypeId, TypeKind, VariantDescriptor, WireEnumRepr,
        };
        use std::collections::BTreeMap;
        use std::num::NonZeroU64;

        const O: OriginId = OriginId(0);
        let item_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_hm = interns.intern_str("HashMap");
        let s_str = interns.intern_str("String");
        let unit_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let str_ty = TypeId(4);
        let ref_str = TypeId(5);
        let hm_ty = TypeId(6);
        let opt_u32 = TypeId(7);

        let mk_plain = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool| {
            let shape = match kind {
                TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
                _ => JsShape::Plain,
            };
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).unwrap()),
                js: JsFacts {
                    is_indirect,
                    needs_clone: is_indirect,
                    shape,
                    ..JsFacts::plain(id)
                },
            }
        };
        interns
            .types
            .insert(mk_plain(unit_ty, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_plain(
            u32_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns
            .types
            .insert(mk_plain(bool_ty, TypeKind::Bool, 1, false));
        let mut str_d = mk_plain(str_ty, TypeKind::Str, 0, false);
        str_d.layout = LayoutFacts::unsized_layout(0, NonZeroU64::MIN);
        interns.types.insert(str_d);
        interns.types.insert(mk_plain(
            ref_str,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
            false,
        ));
        let _ = s_str;
        interns.types.insert(TypeDescriptor {
            id: hm_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 10,
                    local_hash: 6,
                },
                args: vec![ref_str, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(hm_ty)
            },
        });
        let mut opt_d = TypeDescriptor {
            id: opt_u32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 7,
                },
                args: vec![u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: u32_ty,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(opt_u32)
            },
        };
        opt_d.layout = opt_d
            .layout
            .with_drop(mires_object::jir::types::DropKind::Structural);
        interns.types.insert(opt_d);

        let host_hm_ty = TypeId(8);
        interns.types.insert(TypeDescriptor {
            id: host_hm_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 10,
                    local_hash: 8,
                },
                args: vec![ref_str, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(host_hm_ty)
            },
        });
        let adaptive_meta = NativeMapMeta {
            map_ty: hm_ty,
            key_ty: ref_str,
            storage: NativeMapStorage::JsMap {
                val_ty: u32_ty,
                unboxed_values: true,
                preserve_key: false,
                is_btree_str: false,
            },
            checks_hash_capacity: true,
        };
        assert!(crate::lower::semantic_ops::map::is_adaptive_str_map_meta(
            &interns.types,
            &interns,
            adaptive_meta
        ));
        // Range-elided `checks_hash_capacity: false` on a `StdHashMap` MUST remain AdaptiveStrMap!
        assert!(crate::lower::semantic_ops::map::is_adaptive_str_map_meta(
            &interns.types,
            &interns,
            NativeMapMeta {
                checks_hash_capacity: false,
                ..adaptive_meta
            }
        ));

        let lower_func = |name: &str, sig: Signature, func: mires_jir_ssa::repr::Func| {
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id(1)));
            let dummy_body = Body::Function(FnBody {
                item: item_id(1),
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let origins = OriginTable::empty(StrId(0));
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default().with_native_string(true);
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let drop_glue = BTreeMap::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        // 1. DeadViaMoves on non-adaptive HostHashMap (`host_hm_ty`): Insert -> Move -> Drop::None
        //    must emit direct `.set(` with zero `.get(`!
        let plain_meta = NativeMapMeta {
            map_ty: host_hm_ty,
            checks_hash_capacity: false,
            ..adaptive_meta
        };
        let sig_ins = Signature {
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
            arguments: vec![host_hm_ty, ref_str, u32_ty],
            result: unit_ty,
        };
        let mut b = FuncBuilder::new(item_id(10), sig_ins.clone());
        let p_m = b.param(host_hm_ty, O);
        let p_k = b.param(ref_str, O);
        let p_v = b.param(u32_ty, O);
        let r0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: plain_meta,
                action: NativeMapAction::Insert {
                    map: p_m,
                    key: NativeMapKey::Direct {
                        val: p_k,
                        is_bool: false,
                    },
                    val: p_v,
                },
            })),
            opt_u32,
            O,
        );
        let r1 = b.op(FuncBuilder::ENTRY, OpKind::Move(r0), opt_u32, O);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Value(r1),
                path: Vec::new(),
                glue: DropGlue::None,
            },
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let js_dead_move = lower_func("plain_ins_move_dead", sig_ins.clone(), b.finish());
        assert!(
            js_dead_move.contains(".set(") && !js_dead_move.contains(".get("),
            "DeadViaMoves Insert must emit direct .set with zero .get:\n{js_dead_move}"
        );

        // 2. AdaptiveStrMap SSA New + Insert (dead) + Has + Remove (dead) execute end-to-end in Node!
        let sig_new = Signature {
            abi: AbiSignature::default(),
            arguments: vec![],
            result: hm_ty,
        };
        let mut bn = FuncBuilder::new(item_id(11), sig_new.clone());
        let nm = bn.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: adaptive_meta,
                action: NativeMapAction::New,
            })),
            hm_ty,
            O,
        );
        bn.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(nm)));
        let js_new = lower_func("ssa_new", sig_new, bn.finish());

        let mut bi = FuncBuilder::new(item_id(12), sig_ins.clone());
        let p_m = bi.param(hm_ty, O);
        let p_k = bi.param(ref_str, O);
        let p_v = bi.param(u32_ty, O);
        let ri = bi.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: adaptive_meta,
                action: NativeMapAction::Insert {
                    map: p_m,
                    key: NativeMapKey::Direct {
                        val: p_k,
                        is_bool: false,
                    },
                    val: p_v,
                },
            })),
            opt_u32,
            O,
        );
        bi.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Value(ri),
                path: Vec::new(),
                glue: DropGlue::None,
            },
            O,
        );
        bi.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let js_ins = lower_func("ssa_ins", sig_ins, bi.finish());

        let sig_has = Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![hm_ty, ref_str],
            result: bool_ty,
        };
        let mut bh = FuncBuilder::new(item_id(13), sig_has.clone());
        let p_m = bh.param(hm_ty, O);
        let p_k = bh.param(ref_str, O);
        let rh = bh.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: adaptive_meta,
                action: NativeMapAction::Has {
                    map: p_m,
                    key: NativeMapKey::Direct {
                        val: p_k,
                        is_bool: false,
                    },
                },
            })),
            bool_ty,
            O,
        );
        bh.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(rh)));
        let js_has = lower_func("ssa_has", sig_has, bh.finish());

        let sig_rem = Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![hm_ty, ref_str],
            result: unit_ty,
        };
        let mut br = FuncBuilder::new(item_id(14), sig_rem.clone());
        let p_m = br.param(hm_ty, O);
        let p_k = br.param(ref_str, O);
        let rr = br.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: adaptive_meta,
                action: NativeMapAction::Remove {
                    map: p_m,
                    key: NativeMapKey::Direct {
                        val: p_k,
                        is_bool: false,
                    },
                },
            })),
            opt_u32,
            O,
        );
        br.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Value(rr),
                path: Vec::new(),
                glue: DropGlue::None,
            },
            O,
        );
        br.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let js_rem = lower_func("ssa_rem", sig_rem, br.finish());
        assert!(
            js_rem.contains("Reflect.deleteProperty"),
            "AdaptiveStrMap SSA Remove must use Reflect.deleteProperty:\n{js_rem}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             {js_dead_move}\n{js_new}\n{js_ins}\n{js_has}\n{js_rem}\n\
             const pm = new Map();\n\
             plain_ins_move_dead(pm, 'ok', 9);\n\
             assert.equal(pm.get('ok'), 9);\n\
             const am = ssa_new();\n\
             assert.equal(am.m, null);\n\
             assert.equal(Object.getPrototypeOf(am.d), null);\n\
             ssa_ins(am, '__proto__', 123);\n\
             assert.equal(ssa_has(am, '__proto__'), true);\n\
             assert.equal(am.d['__proto__'], 123);\n\
             ssa_rem(am, '__proto__');\n\
             assert.equal(ssa_has(am, '__proto__'), false);\n\
             assert.equal(am.size, 0);\n\
             for (let i = 0; i < 70; i++) ssa_ins(am, 'k' + i, i);\n\
             assert.equal(am.m, null);\n\
             assert.equal(am.size, 70);\n\
             assert.equal(ssa_has(am, 'k69'), true);\n\
             ssa_rem(am, 'k69');\n\
             assert.equal(ssa_has(am, 'k69'), false);\n\
             assert.equal(am.size, 69);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "AdaptiveStrMap SSA Node test failed:\n{}\nJS:\n{js_new}\n{js_ins}\n{js_has}\n{js_rem}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Node execution test for lower_unboxed_mut_slot_ref under polluted Object.prototype on JsMap and AdaptiveStrMap"
    )]
    fn unboxed_mut_slot_ref_executes_under_polluted_proto_and_outer_local_reassignment() {
        use crate::jir::ItemSummary;
        use mires_jir_ssa::repr::{
            FuncBuilder, NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp,
            NativeMapStorage, OpKind, RTerm,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::{Interns, StrId};
        use mires_object::jir::origin::{OriginId, OriginTable};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, DefinitionId, FnBody, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
            PointerForm, StructBoundaryKind, StructMeta, TypeDescriptor, TypeId, TypeKind,
        };
        use std::collections::BTreeMap;
        use std::num::NonZeroU64;

        const O: OriginId = OriginId(0);
        let item_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mut interns = Interns::new();
        let s_hm = interns.intern_str("HashMap");
        let s_rs = interns.intern_str("RandomState");
        let unit_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let mut_u32_ty = TypeId(4);
        let str_ty = TypeId(5);
        let ref_str = TypeId(6);
        let rs_ty = TypeId(7);
        let hm_ty = TypeId(8);

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(bool_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(u32_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: mut_u32_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(mut_u32_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unknown(false),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(str_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(ref_str),
        });
        interns.types.insert(TypeDescriptor {
            id: rs_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 7,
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
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(rs_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: hm_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 8,
                },
                args: vec![ref_str, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(hm_ty)
            },
        });
        let host_hm_ty = TypeId(9);
        interns.types.insert(TypeDescriptor {
            id: host_hm_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 9,
                },
                args: vec![ref_str, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(host_hm_ty)
            },
        });

        let build_slot_fn = |name: &str, checks_hash_capacity: bool| -> String {
            let map_ty = if checks_hash_capacity {
                hm_ty
            } else {
                host_hm_ty
            };
            let meta = NativeMapMeta {
                map_ty,
                key_ty: ref_str,
                storage: NativeMapStorage::JsMap {
                    val_ty: u32_ty,
                    unboxed_values: true,
                    preserve_key: false,
                    is_btree_str: false,
                },
                checks_hash_capacity,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![map_ty, ref_str],
                result: mut_u32_ty,
            };
            let mut b = FuncBuilder::new(item_id(21), sig.clone());
            let p_m = b.param(map_ty, O);
            let p_k = b.param(ref_str, O);
            let slot = b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::Probe {
                        map: p_m,
                        key: NativeMapKey::Direct {
                            val: p_k,
                            is_bool: false,
                        },
                    },
                })),
                u32_ty,
                O,
            );
            let mref = b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::SlotReadRef {
                        map: p_m,
                        slot,
                        mutable: true,
                    },
                })),
                mut_u32_ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(mref)));
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id(21)));
            let dummy_body = Body::Function(FnBody {
                item: item_id(21),
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let origins = OriginTable::empty(StrId(0));
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default().with_native_string(true);
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let drop_glue = BTreeMap::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = b
                .finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid SSA")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified)
                .expect("lower_unboxed_mut_slot_ref must succeed");
            jsast::stmt_to_string(&lowered.decl)
        };

        let js_host = build_slot_fn("host_slot_mut", false);
        let js_adapt = build_slot_fn("adapt_slot_mut", true);
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             Object.prototype.value = 999;\n\
             Object.prototype.writable = true;\n\
             Object.prototype.enumerable = true;\n\
             {js_host}\n{js_adapt}\n\
             // 1. HostHashMap (JsMap) unboxed mutable proxy slot.\n\
             const hm = new Map([['a', 10], ['b', 20]]);\n\
             let k = 'a';\n\
             const r = host_slot_mut(hm, k);\n\
             k = 'b';\n\
             assert.equal(r.$b[r.$o], 10);\n\
             r.$b[r.$o] = 77;\n\
             assert.equal(hm.get('a'), 77);\n\
             assert.equal(hm.get('b'), 20);\n\
             // 2. AdaptiveStrMap unboxed mutable proxy slot directly in Object.create(null) dict mode.\n\
             const d1 = Object.create(null);\n\
             d1['__proto__'] = 5;\n\
             const am = {{ m: null, d: d1, size: 1 }};\n\
             const ar = adapt_slot_mut(am, '__proto__');\n\
             assert.equal(ar.$b[ar.$o], 5);\n\
             ar.$b[ar.$o] = 55;\n\
             assert.equal(am.d['__proto__'], 55);\n\
             const d = Object.create(null);\n\
             d['__proto__'] = 88;\n\
             const am2 = {{ m: null, d, size: 64 }};\n\
             const ar2 = adapt_slot_mut(am2, '__proto__');\n\
             assert.equal(ar2.$b[ar2.$o], 88);\n\
             ar2.$b[ar2.$o] = 99;\n\
             assert.equal(am2.d['__proto__'], 99);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "unboxed_mut_slot_ref Node execution failed:\n{}\nJS:\n{js_host}\n{js_adapt}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end ReleaseSpeed inline probe vs ReleaseSize delegate Node execution test"
    )]
    fn tier1_int_probe_inlines_in_release_speed_and_delegates_in_release_size() {
        use mires_jir_ssa::repr::{
            FuncBuilder, NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp,
            NativeMapStorage, OpKind, RTerm, Tier1KeyKind, Tier1Layout, Tier1ValKind,
            TypedArrayKind,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::interns::{Interns, StrId};
        use mires_object::jir::origin::{OriginId, OriginTable};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, DefinitionId, FnBody, ItemId, Signature,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
            StructBoundaryKind, StructMeta, TypeDescriptor, TypeId, TypeKind,
        };
        use std::collections::BTreeMap;

        const O: OriginId = OriginId(0);
        let lower_probe = |fn_name: &str,
                           key_kind: Tier1KeyKind,
                           profile: mires_object::opts::Profile|
         -> String {
            let mut interns = Interns::new();
            let s_hm = interns.intern_str("HashMap");
            let map_ty = TypeId(1);
            let k_ty = TypeId(2);
            let i32_ty = TypeId(3);
            let k_desc = match key_kind {
                Tier1KeyKind::U32 => TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                Tier1KeyKind::I32 => TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W32,
                },
                Tier1KeyKind::F64 => TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            };
            interns.intern_type(TypeDescriptor {
                id: k_ty,
                name: None,
                kind: k_desc,
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(k_ty),
            });
            let mut i32_js = JsFacts::plain(i32_ty);
            i32_js.shape = JsShape::Int(IntFacts {
                signed: true,
                width: IntWidth::W32,
            });
            interns.intern_type(TypeDescriptor {
                id: i32_ty,
                name: None,
                kind: TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: i32_js,
            });
            let mut map_js = JsFacts::plain(map_ty);
            map_js.is_indirect = true;
            interns.intern_type(TypeDescriptor {
                id: map_ty,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 41,
                    },
                    args: vec![k_ty, i32_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_hm,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::StdHashMap,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
                js: map_js,
            });
            let meta = NativeMapMeta {
                map_ty,
                key_ty: k_ty,
                storage: NativeMapStorage::Tier1Map {
                    val_ty: i32_ty,
                    layout: Tier1Layout {
                        key: key_kind,
                        val: Tier1ValKind::Typed(TypedArrayKind::I32),
                        key_is_bool: false,
                    },
                },
                checks_hash_capacity: true,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![map_ty, k_ty],
                result: i32_ty,
            };
            let id = ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 77,
                },
                instantiation: 0,
            };
            let mut b = FuncBuilder::new(id, sig.clone());
            let p_m = b.param(map_ty, O);
            let p_k = b.param(k_ty, O);
            let slot = b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::Probe {
                        map: p_m,
                        key: NativeMapKey::Direct {
                            val: p_k,
                            is_bool: false,
                        },
                    },
                })),
                i32_ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(slot)));
            let js_name = JsName::new(fn_name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(id));
            let dummy_body = Body::Function(FnBody {
                item: id,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let origins = OriginTable::empty(StrId(0));
            let opts = crate::opts::Opts::for_profile(profile);
            let heap = crate::analysis::heap::HeapPlan::default();
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let drop_glue = BTreeMap::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = b
                .finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid SSA")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        let speed_u32 = lower_probe(
            "probe_u32",
            Tier1KeyKind::U32,
            mires_object::opts::Profile::ReleaseSpeed,
        );
        let speed_i32 = lower_probe(
            "probe_i32",
            Tier1KeyKind::I32,
            mires_object::opts::Profile::ReleaseSpeed,
        );
        let size_u32 = lower_probe(
            "probe_size_u32",
            Tier1KeyKind::U32,
            mires_object::opts::Profile::ReleaseSize,
        );
        let speed_f64 = lower_probe(
            "probe_f64",
            Tier1KeyKind::F64,
            mires_object::opts::Profile::ReleaseSpeed,
        );
        assert!(
            !speed_u32.contains("t1_find_u32") && speed_u32.contains("Math.imul"),
            "ReleaseSpeed U32 Probe must inline probe:\n{speed_u32}"
        );
        assert!(
            !speed_i32.contains("t1_find_i32") && speed_i32.contains("Math.imul"),
            "ReleaseSpeed I32 Probe must inline probe:\n{speed_i32}"
        );
        assert!(
            size_u32.contains("t1_find_u32"),
            "ReleaseSize U32 Probe must delegate to t1_find_u32:\n{size_u32}"
        );
        assert!(
            speed_f64.contains("t1_find_f64"),
            "F64 Probe must delegate to t1_find_f64:\n{speed_f64}"
        );

        // Execute inlined probes in Node against real Tier-1 put/del helpers (including empty map,
        // cleared tombstones, high-bit u32, negative i32, and collisions).
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             function mkHash(key, s) {{\n\
               let h = (key ^ s) | 0;\n\
               h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);\n\
               h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);\n\
               return (h ^ (h >>> 16)) >>> 0;\n\
             }}\n\
             function put(m, key) {{\n\
               const h = mkHash(key, m.s), tg = 0x80 | (h >>> 25);\n\
               let idx = h & m.m;\n\
               while (m.c[idx] >= 128 && !(m.c[idx] === tg && m.k[idx] === key)) idx = (idx + 1) & m.m;\n\
               m.c[idx] = tg; m.k[idx] = key; m.size++; return idx;\n\
             }}\n\
             {speed_u32}\n{speed_i32}\n\
             // Empty table (m: -1) and cleared table with tombstones (size: 0, c filled with 1).\n\
             const empty = {{ c: new Uint8Array(0), k: new Uint32Array(0), v: null, m: -1, size: 0, tomb: 0, s: 123 }};\n\
             assert.strictEqual(probe_u32(empty, 0), -1);\n\
             const tombOnly = {{ c: new Uint8Array(8).fill(1), k: new Uint32Array(8), v: null, m: 7, size: 0, tomb: 8, s: 123 }};\n\
             assert.strictEqual(probe_u32(tombOnly, 0), -1);\n\
             const um = {{ c: new Uint8Array(16), k: new Uint32Array(16), v: null, m: 15, size: 0, tomb: 0, s: 0x12345678 }};\n\
             const uKeys = [0, 1, 42, 0x7fffffff, 0x80000000, 0xffffffff];\n\
             const uSlots = uKeys.map(k => put(um, k));\n\
             uKeys.forEach((k, i) => assert.strictEqual(probe_u32(um, k), uSlots[i]));\n\
             assert.strictEqual(probe_u32(um, 9999), -1);\n\
             const im = {{ c: new Uint8Array(16), k: new Int32Array(16), v: null, m: 15, size: 0, tomb: 0, s: 0x55aa55aa }};\n\
             const iKeys = [-2147483648, -1, 0, 1, 12345, 2147483647];\n\
             const iSlots = iKeys.map(k => put(im, k));\n\
             iKeys.forEach((k, i) => assert.strictEqual(probe_i32(im, k), iSlots[i]));\n\
             assert.strictEqual(probe_i32(im, -42), -1);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "inlined tier1 probe Node test failed:\n{}\nJS:\n{speed_u32}\n{speed_i32}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds NativeMap New/SetInsert/Has SSA fixtures and verifies pure JS Set execution in Node"
    )]
    fn string_keyed_native_set_stays_pure_js_set_without_dict_promotion() {
        use mires_jir_ssa::repr::{
            FuncBuilder, NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp,
            NativeMapStorage, OpKind, RTerm,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{Body, FnBody, ItemSummary};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{OriginId, OriginTable};
        use mires_object::jir::semantic::{
            AbiSignature, BodySemantic, DefinitionId, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, JsFacts, LayoutFacts, NominalAbi, PinnedBoundary, StructBoundaryKind,
            StructMeta, TypeDescriptor, TypeId, TypeKind,
        };
        use mires_object::jir::StrId;
        use std::num::NonZeroU64;

        const O: OriginId = OriginId(0);
        let item_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 20,
                local_hash: h,
            },
            instantiation: 0,
        };

        let mut interns = Interns::new();
        let s_hs = interns.intern_str("HashSet");
        let s_hm = interns.intern_str("HashMap");
        let unit_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let str_ty = TypeId(3);
        let ref_str = TypeId(4);
        let u32_ty = TypeId(5);
        let hs_ty = TypeId(6);
        let hm_ty = TypeId(7);

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, NonZeroU64::MIN),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(bool_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
            js: JsFacts::plain(str_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: ref_str,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: str_ty,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(ref_str),
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(u32_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: hs_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 20,
                    local_hash: 100,
                },
                args: vec![ref_str],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hs,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashSet,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(hs_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: hm_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 20,
                    local_hash: 101,
                },
                args: vec![ref_str, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(hm_ty)
            },
        });

        let set_meta = NativeMapMeta {
            map_ty: hs_ty,
            key_ty: ref_str,
            storage: NativeMapStorage::JsSet,
            checks_hash_capacity: true,
        };
        let map_meta = NativeMapMeta {
            map_ty: hm_ty,
            key_ty: ref_str,
            storage: NativeMapStorage::JsMap {
                val_ty: u32_ty,
                unboxed_values: true,
                preserve_key: false,
                is_btree_str: false,
            },
            checks_hash_capacity: true,
        };
        assert!(
            !is_adaptive_str_map_meta(&interns.types, &interns, set_meta),
            "string-keyed NativeSet must NOT promote to AdaptiveStrMap dict mode"
        );
        assert!(
            is_adaptive_str_map_meta(&interns.types, &interns, map_meta),
            "string-keyed StdHashMap must retain AdaptiveStrMap"
        );

        let lower_one = |name: &str, sig: Signature, func: mires_jir_ssa::repr::Func| -> String {
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id(1)));
            let dummy_body = Body::Function(FnBody {
                item: item_id(1),
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let origins = OriginTable::empty(StrId(0));
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default().with_native_string(true);
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let drop_glue = BTreeMap::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid SSA")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        let sig_new = Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: hs_ty,
        };
        let mut b_new = FuncBuilder::new(item_id(1), sig_new.clone());
        let s = b_new.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: set_meta,
                action: NativeMapAction::New,
            })),
            hs_ty,
            O,
        );
        b_new.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
        let js_new = lower_one("set_new", sig_new, b_new.finish());

        let sig_ins = Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![hs_ty, ref_str],
            result: bool_ty,
        };
        let mut b_ins = FuncBuilder::new(item_id(2), sig_ins.clone());
        let pm = b_ins.param(hs_ty, O);
        let pk = b_ins.param(ref_str, O);
        let r = b_ins.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: set_meta,
                action: NativeMapAction::SetInsert {
                    map: pm,
                    key: NativeMapKey::StrRef { val: pk },
                },
            })),
            bool_ty,
            O,
        );
        b_ins.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        let js_ins = lower_one("set_insert", sig_ins, b_ins.finish());

        let sig_has = Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![hs_ty, ref_str],
            result: bool_ty,
        };
        let mut b_has = FuncBuilder::new(item_id(3), sig_has.clone());
        let pm = b_has.param(hs_ty, O);
        let pk = b_has.param(ref_str, O);
        let r = b_has.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: set_meta,
                action: NativeMapAction::Has {
                    map: pm,
                    key: NativeMapKey::StrRef { val: pk },
                },
            })),
            bool_ty,
            O,
        );
        b_has.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        let js_has = lower_one("set_has", sig_has, b_has.finish());

        assert!(
            js_new.contains("new Set()") && !js_new.contains("Object.create"),
            "string-keyed NativeSet::New must emit bare new Set():\n{js_new}"
        );
        assert!(
            js_ins.contains(".add(") && !js_ins.contains("Object.create"),
            "string-keyed NativeSet::SetInsert must emit Set.add without dict promotion:\n{js_ins}"
        );
        assert!(
            js_has.contains(".has(") && !js_has.contains("Object.create"),
            "string-keyed NativeSet::Has must emit Set.has without dict lookup:\n{js_has}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             {js_new}\n{js_ins}\n{js_has}\n\
             const s = set_new();\n\
             assert(s instanceof Set, 'must be a bare JS Set');\n\
             for (let i = 0; i < 64; i++) {{\n\
               assert.strictEqual(set_insert(s, 'kw_' + i), true);\n\
               assert.strictEqual(set_insert(s, 'kw_' + i), false);\n\
             }}\n\
             assert.strictEqual(set_insert(s, '__proto__'), true);\n\
             assert.strictEqual(set_has(s, '__proto__'), true);\n\
             assert.strictEqual(set_has(s, 'kw_63'), true);\n\
             assert.strictEqual(set_has(s, 'missing'), false);\n\
             assert(s instanceof Set, 'must stay pure JS Set after >= 32 entries');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "string-keyed NativeSet Node test failed:\n{}\nJS:\n{js_new}\n{js_ins}\n{js_has}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies direct null-prototype AdaptiveStrMap SSA emission and Node execution under polluted Object.prototype"
    )]
    fn adaptive_str_map_starts_directly_in_null_proto_dict_mode_node() {
        use mires_jir_ssa::repr::{
            FuncBuilder, NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp,
            NativeMapStorage, OpKind, RTerm,
        };
        use mires_object::jir::types::{
            AdtKind, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
            PointerForm, StructBoundaryKind, StructMeta, TypeDescriptor, TypeId, TypeKind,
        };
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let s_hm = interns.intern_str("HashMap");
        let unit_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let str_ty = TypeId(4);
        let ref_str = TypeId(5);
        let u32_ty = TypeId(6);
        let hm_ty = TypeId(7);

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, NonZeroU64::MIN),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(bool_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(usize_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
            js: JsFacts::plain(str_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(ref_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(u32_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: hm_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 21,
                    local_hash: 201,
                },
                args: vec![ref_str, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(hm_ty)
            },
        });

        let map_meta = NativeMapMeta {
            map_ty: hm_ty,
            key_ty: ref_str,
            storage: NativeMapStorage::JsMap {
                val_ty: u32_ty,
                unboxed_values: true,
                preserve_key: false,
                is_btree_str: false,
            },
            checks_hash_capacity: true,
        };
        assert!(is_adaptive_str_map_meta(&interns.types, &interns, map_meta));

        let item_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 21,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let lower_one = |name: &str, sig: Signature, func: mires_jir_ssa::repr::Func| -> String {
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id(1)));
            let dummy_body = Body::Function(FnBody {
                item: item_id(1),
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let origins = OriginTable::empty(StrId(0));
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default().with_native_string(true);
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let drop_glue = BTreeMap::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid SSA")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        let o = OriginId(0);
        let sig_new = Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: hm_ty,
        };
        let mut b_new = FuncBuilder::new(item_id(1), sig_new.clone());
        let m = b_new.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: map_meta,
                action: NativeMapAction::New,
            })),
            hm_ty,
            o,
        );
        b_new.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(m)));
        let js_new = lower_one("am_new", sig_new, b_new.finish());

        let sig_ins = Signature {
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
            arguments: vec![hm_ty, ref_str, u32_ty],
            result: unit_ty,
        };
        let mut b_ins = FuncBuilder::new(item_id(2), sig_ins.clone());
        let pm = b_ins.param(hm_ty, o);
        let pk = b_ins.param(ref_str, o);
        let pv = b_ins.param(u32_ty, o);
        b_ins.effect(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: map_meta,
                action: NativeMapAction::Insert {
                    map: pm,
                    key: NativeMapKey::StrRef { val: pk },
                    val: pv,
                },
            })),
            o,
        );
        b_ins.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let js_ins = lower_one("am_ins", sig_ins, b_ins.finish());

        let sig_has = Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![hm_ty, ref_str],
            result: bool_ty,
        };
        let mut b_has = FuncBuilder::new(item_id(3), sig_has.clone());
        let pm = b_has.param(hm_ty, o);
        let pk = b_has.param(ref_str, o);
        let r = b_has.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: map_meta,
                action: NativeMapAction::Has {
                    map: pm,
                    key: NativeMapKey::StrRef { val: pk },
                },
            })),
            bool_ty,
            o,
        );
        b_has.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        let js_has = lower_one("am_has", sig_has, b_has.finish());

        let sig_rem = Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![hm_ty, ref_str],
            result: unit_ty,
        };
        let mut b_rem = FuncBuilder::new(item_id(4), sig_rem.clone());
        let pm = b_rem.param(hm_ty, o);
        let pk = b_rem.param(ref_str, o);
        b_rem.effect(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: map_meta,
                action: NativeMapAction::Remove {
                    map: pm,
                    key: NativeMapKey::StrRef { val: pk },
                },
            })),
            o,
        );
        b_rem.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let js_rem = lower_one("am_rem", sig_rem, b_rem.finish());

        let sig_clr = Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![hm_ty],
            result: unit_ty,
        };
        let mut b_clr = FuncBuilder::new(item_id(5), sig_clr.clone());
        let pm = b_clr.param(hm_ty, o);
        b_clr.effect(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: map_meta,
                action: NativeMapAction::Clear { map: pm },
            })),
            o,
        );
        b_clr.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let js_clr = lower_one("am_clr", sig_clr, b_clr.finish());

        for (label, js) in [
            ("new", &js_new),
            ("ins", &js_ins),
            ("has", &js_has),
            ("rem", &js_rem),
            ("clr", &js_clr),
        ] {
            assert!(
                !js.contains("new Map(") && !js.contains(".d !== null"),
                "AdaptiveStrMap {label} must start directly on Object.create(null) without Map allocation or dual-mode branch:\n{js}"
            );
        }

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             Object.prototype.polluted_key = 777;\n\
             {js_new}\n{js_ins}\n{js_has}\n{js_rem}\n{js_clr}\n\
             const m = am_new();\n\
             assert.strictEqual(m.m, null);\n\
             assert.strictEqual(Object.getPrototypeOf(m.d), null);\n\
             assert.strictEqual(m.size, 0);\n\
             assert.strictEqual(am_has(m, 'polluted_key'), false);\n\
             assert.strictEqual(am_has(m, 'toString'), false);\n\
             assert.strictEqual(am_has(m, '__proto__'), false);\n\
             am_ins(m, '__proto__', 11);\n\
             am_ins(m, 'constructor', 22);\n\
             am_ins(m, 'toString', 33);\n\
             am_ins(m, '0', 44);\n\
             am_ins(m, '__proto__', 111);\n\
             assert.strictEqual(m.size, 4);\n\
             assert.strictEqual(m.d['__proto__'], 111);\n\
             assert.strictEqual(am_has(m, '__proto__'), true);\n\
             assert.strictEqual(am_has(m, '0'), true);\n\
             am_rem(m, '__proto__');\n\
             am_rem(m, '__proto__');\n\
             assert.strictEqual(m.size, 3);\n\
             assert.strictEqual(am_has(m, '__proto__'), false);\n\
             am_clr(m);\n\
             assert.strictEqual(m.m, null);\n\
             assert.strictEqual(Object.getPrototypeOf(m.d), null);\n\
             assert.strictEqual(m.size, 0);\n\
             assert.strictEqual(am_has(m, 'toString'), false);\n\
             delete Object.prototype.polluted_key;\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "AdaptiveStrMap direct null-proto dict Node test failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests H2 evaluation order and single-evaluation invariants across WithCapacity, preserve_key Insert, SetInsert, Has, Remove, and SlotWriteVal in Node"
    )]
    fn native_map_eval_order_single_eval_and_preserve_key_node() {
        use mires_jir_ssa::repr::{
            FuncBuilder, NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp,
            NativeMapStorage, OpKind, RCallee, RTerm, Tier1KeyKind, Tier1Layout, Tier1ValKind,
            TypedArrayKind,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::interns::{Interns, StrId};
        use mires_object::jir::origin::{OriginId, OriginTable};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, DefinitionId, FnBody, ItemId, Signature,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth,
            JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
            StructBoundaryKind, StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
            VariantDescriptor, WireEnumRepr,
        };
        use std::collections::BTreeMap;
        use std::num::NonZeroU64;

        const O: OriginId = OriginId(0);
        let item_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 31,
                local_hash: h,
            },
            instantiation: 0,
        };

        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_hm = interns.intern_str("HashMap");
        let s_hs = interns.intern_str("HashSet");
        let s_str_struct = interns.intern_str("String");
        let s_next_cap = interns.intern_str("next_cap");

        let unit_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let i32_ty = TypeId(4);
        let str_ty = TypeId(5);
        let ref_str_ty = TypeId(6);
        let owned_str_ty = TypeId(7);
        let t1_map_ty = TypeId(8);
        let str_map_ty = TypeId(9);
        let str_set_ty = TypeId(10);
        let opt_u32_ty = TypeId(11);

        let mk_plain = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool| {
            let shape = match kind {
                TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
                _ => JsShape::Plain,
            };
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).unwrap()),
                js: JsFacts {
                    is_indirect,
                    needs_clone: is_indirect,
                    shape,
                    ..JsFacts::plain(id)
                },
            }
        };
        interns
            .types
            .insert(mk_plain(unit_ty, TypeKind::Tuple(Vec::new()), 0, false));
        interns
            .types
            .insert(mk_plain(bool_ty, TypeKind::Bool, 1, false));
        interns.types.insert(mk_plain(
            u32_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_plain(
            i32_ty,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        let mut str_desc = mk_plain(str_ty, TypeKind::Str, 0, false);
        str_desc.layout = LayoutFacts::unsized_layout(0, NonZeroU64::MIN);
        interns.types.insert(str_desc);
        let mut ref_str_desc = mk_plain(
            ref_str_ty,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
            false,
        );
        ref_str_desc.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.types.insert(ref_str_desc);
        interns.types.insert(TypeDescriptor {
            id: owned_str_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 301,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_str_struct,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(owned_str_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t1_map_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 302,
                },
                args: vec![u32_ty, i32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t1_map_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: str_map_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 303,
                },
                args: vec![owned_str_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(str_map_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: str_set_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 304,
                },
                args: vec![ref_str_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hs,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashSet,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(str_set_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: opt_u32_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 305,
                },
                args: vec![u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: u32_ty,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(opt_u32_ty)
            },
        });

        let t1_meta = NativeMapMeta {
            map_ty: t1_map_ty,
            key_ty: u32_ty,
            storage: NativeMapStorage::Tier1Map {
                val_ty: i32_ty,
                layout: Tier1Layout {
                    key: Tier1KeyKind::U32,
                    val: Tier1ValKind::Typed(TypedArrayKind::I32),
                    key_is_bool: false,
                },
            },
            checks_hash_capacity: true,
        };
        let preserve_meta = NativeMapMeta {
            map_ty: str_map_ty,
            key_ty: owned_str_ty,
            storage: NativeMapStorage::JsMap {
                val_ty: u32_ty,
                unboxed_values: false,
                preserve_key: true,
                is_btree_str: false,
            },
            checks_hash_capacity: false,
        };
        let set_meta = NativeMapMeta {
            map_ty: str_set_ty,
            key_ty: ref_str_ty,
            storage: NativeMapStorage::JsSet,
            checks_hash_capacity: false,
        };

        // 1. End-to-end `WithCapacity`: fused complex `next_cap()` must be evaluated ONCE.
        let sig_wc = Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: t1_map_ty,
        };
        let mut b_wc = FuncBuilder::new(item_id(1), sig_wc.clone());
        let cap_v = b_wc.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 31,
                        local_hash: 901,
                    },
                    symbol: s_next_cap,
                },
                args: Vec::new(),
                track_caller: mires_object::jir::origin::CallerLocation::None,
                semantic: mires_object::jir::semantic::CallSemantic::Ordinary,
            },
            u32_ty,
            O,
        );
        let m_wc = b_wc.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: t1_meta,
                action: NativeMapAction::WithCapacity { cap: cap_v },
            })),
            t1_map_ty,
            O,
        );
        b_wc.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(m_wc)));
        let js_wc = {
            let js_name = JsName::new("mk_with_cap".to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id(1)));
            let dummy_body = Body::Function(FnBody {
                item: item_id(1),
                signature: sig_wc,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let origins = OriginTable::empty(StrId(0));
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default().with_native_string(true);
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let drop_glue = BTreeMap::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = b_wc
                .finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid SSA")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };
        assert_eq!(
            js_wc.matches("next_cap(").count(),
            1,
            "WithCapacity must evaluate complex cap expression exactly once:\n{js_wc}"
        );

        // Helper to lower a single `OpKind::NativeMap` with injected complex `Expr::Call` operands
        // directly through `JsCx::lower_native_map_op` so fused non-atomic arguments are exercised
        // directly regardless of upstream fusion heuristics.
        let lower_single_op = |fn_name: &str,
                               func: &mires_jir_ssa::repr::Func,
                               injected: &[(ValueId, Expr)],
                               op: &Op,
                               str_repr: crate::lower::StrWireRepr|
         -> String {
            let js_name = JsName::new(fn_name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name, Some(func.item));
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default().with_native_string(true);
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let drop_glue = BTreeMap::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let plan = crate::lower::plan::Plan::default();
            let mut cx = JsCx::for_test(
                func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans,
                    str_repr,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            for (vid, expr) in injected {
                cx.state.insert_expr(*vid, expr.clone());
            }
            let lowered = cx.lower_native_map_op(op).expect("lowers op");
            let mut body = Vec::new();
            for temp in &cx.state.temps {
                body.push(jsast::let_uninit(temp.clone()));
            }
            match lowered {
                Lowered::Done(stmts) => body.extend(stmts),
                Lowered::Value(stmts, expr) | Lowered::Virtual(stmts, expr) => {
                    body.extend(stmts);
                    body.push(jsast::ret(expr));
                }
                Lowered::Pair(stmts, _) => body.extend(stmts),
            }
            format!(
                "function {fn_name}() {{\n{}\n}}",
                jsast::program_to_string(&body)
            )
        };
        let empty_sig = || Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: unit_ty,
        };

        // 2. `WithCapacity` with complex `next_cap()` directly via `lower_native_map_op`.
        let js_wc_direct = {
            let mut b = FuncBuilder::new(item_id(2), empty_sig());
            let c = b.param(u32_ty, O);
            let op_v = b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta: t1_meta,
                    action: NativeMapAction::WithCapacity { cap: c },
                })),
                t1_map_ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(op_v)));
            let f = b.finish();
            let op = f.blocks[FuncBuilder::ENTRY].plain_ops[0].clone();
            lower_single_op(
                "wc_direct",
                &f,
                &[(c, jsast::call(jsast::id("next_cap"), vec![]))],
                &op,
                crate::lower::StrWireRepr::Bytes,
            )
        };
        assert_eq!(
            js_wc_direct.matches("next_cap()").count(),
            1,
            "direct WithCapacity must emit next_cap() once:\n{js_wc_direct}"
        );

        // 3a. `preserve_key` Insert (`orig_id == primary_val`, `preserve_orig: Some(k)`):
        //     `get_map()` -> `make_key()` (ONCE!) -> `make_val()` -> `.get()` -> `.set()` on miss.
        let js_preserve_same = {
            let mut b = FuncBuilder::new(item_id(3), empty_sig());
            let m = b.param(str_map_ty, O);
            let k = b.param(owned_str_ty, O);
            let v = b.param(u32_ty, O);
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta: preserve_meta,
                    action: NativeMapAction::Insert {
                        map: m,
                        key: NativeMapKey::OwnedString {
                            val: k,
                            preserve_orig: Some(k),
                        },
                        val: v,
                    },
                })),
                opt_u32_ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            let f = b.finish();
            let op = f.blocks[FuncBuilder::ENTRY].plain_ops[0].clone();
            lower_single_op(
                "ins_preserve_same",
                &f,
                &[
                    (m, jsast::call(jsast::id("get_map"), vec![])),
                    (k, jsast::call(jsast::id("make_key"), vec![])),
                    (v, jsast::call(jsast::id("make_val"), vec![])),
                ],
                &op,
                crate::lower::StrWireRepr::Bytes,
            )
        };
        assert_eq!(
            js_preserve_same.matches("make_key()").count(),
            1,
            "preserve_key Insert with orig==primary must evaluate make_key() once:\n{js_preserve_same}"
        );

        // 3b. `preserve_key` Insert with distinct `preserve_orig: Some(orig)` and dead result (`None`):
        //     `get_map()` -> `make_key()` -> `make_orig()` -> `make_val()` -> `.get()`.
        let js_preserve_distinct = {
            let mut b = FuncBuilder::new(item_id(4), empty_sig());
            let m = b.param(str_map_ty, O);
            let k = b.param(owned_str_ty, O);
            let orig = b.param(owned_str_ty, O);
            let v = b.param(u32_ty, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta: preserve_meta,
                    action: NativeMapAction::Insert {
                        map: m,
                        key: NativeMapKey::OwnedString {
                            val: k,
                            preserve_orig: Some(orig),
                        },
                        val: v,
                    },
                })),
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let f = b.finish();
            let op = f.blocks[FuncBuilder::ENTRY].plain_ops[0].clone();
            lower_single_op(
                "ins_preserve_distinct",
                &f,
                &[
                    (m, jsast::call(jsast::id("get_map"), vec![])),
                    (k, jsast::call(jsast::id("make_key"), vec![])),
                    (orig, jsast::call(jsast::id("make_orig"), vec![])),
                    (v, jsast::call(jsast::id("make_val"), vec![])),
                ],
                &op,
                crate::lower::StrWireRepr::Bytes,
            )
        };

        // 4. `SetInsert` (`JsSet`, live result) with side-effecting `key_expr` that mutates `recv`:
        //    `get_set()` -> `make_set_key()` -> read `.size` -> `.add()`.
        let js_set_ins = {
            let mut b = FuncBuilder::new(item_id(5), empty_sig());
            let m = b.param(str_set_ty, O);
            let k = b.param(ref_str_ty, O);
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta: set_meta,
                    action: NativeMapAction::SetInsert {
                        map: m,
                        key: NativeMapKey::Direct {
                            val: k,
                            is_bool: false,
                        },
                    },
                })),
                bool_ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            let f = b.finish();
            let op = f.blocks[FuncBuilder::ENTRY].plain_ops[0].clone();
            lower_single_op(
                "set_ins_order",
                &f,
                &[
                    (m, jsast::call(jsast::id("get_set"), vec![])),
                    (k, jsast::call(jsast::id("make_set_key"), vec![])),
                ],
                &op,
                crate::lower::StrWireRepr::HostUtf16,
            )
        };

        // 5. `Has` on fat `StrRef` key (emits prelude statements for `key`):
        //    `get_set()` MUST evaluate BEFORE `make_fat_key()`.
        let js_has_fat = {
            let mut b = FuncBuilder::new(item_id(6), empty_sig());
            let m = b.param(str_set_ty, O);
            let k = b.param(ref_str_ty, O);
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta: set_meta,
                    action: NativeMapAction::Has {
                        map: m,
                        key: NativeMapKey::StrRef { val: k },
                    },
                })),
                bool_ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            let f = b.finish();
            let op = f.blocks[FuncBuilder::ENTRY].plain_ops[0].clone();
            lower_single_op(
                "has_fat_order",
                &f,
                &[
                    (m, jsast::call(jsast::id("get_set"), vec![])),
                    (k, jsast::call(jsast::id("make_fat_key"), vec![])),
                ],
                &op,
                crate::lower::StrWireRepr::FatSlice,
            )
        };

        // 6. `SlotWriteVal` (Tier-1): `get_t1()` -> `get_slot()` -> `make_val()`.
        let js_slot_write = {
            let mut b = FuncBuilder::new(item_id(7), empty_sig());
            let m = b.param(t1_map_ty, O);
            let s = b.param(i32_ty, O);
            let v = b.param(i32_ty, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta: t1_meta,
                    action: NativeMapAction::SlotWriteVal {
                        map: m,
                        slot: s,
                        val: v,
                    },
                })),
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let f = b.finish();
            let op = f.blocks[FuncBuilder::ENTRY].plain_ops[0].clone();
            lower_single_op(
                "slot_write_order",
                &f,
                &[
                    (m, jsast::call(jsast::id("get_t1"), vec![])),
                    (s, jsast::call(jsast::id("get_slot"), vec![])),
                    (v, jsast::call(jsast::id("make_val"), vec![])),
                ],
                &op,
                crate::lower::StrWireRepr::Bytes,
            )
        };

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             let log = [];\n\
             let capCount = 0;\n\
             const __rt = {{\n\
               t1_new: (kc, vc, cap) => ({{ kc, vc, cap }}),\n\
               _cap_overflow: () => {{ throw new Error('overflow'); }},\n\
               bstr_of: (b, o, l) => {{ log.push('bstr_of'); return b.slice(o, o + l); }},\n\
             }};\n\
             function next_cap() {{ capCount++; return 16; }}\n\
             {js_wc}\n{js_wc_direct}\n{js_preserve_same}\n{js_preserve_distinct}\n\
             {js_set_ins}\n{js_has_fat}\n{js_slot_write}\n\
             // 1. WithCapacity evaluates cap once.\n\
             const r1 = mk_with_cap();\n\
             assert.strictEqual(capCount, 1);\n\
             assert.strictEqual(r1.cap, 16);\n\
             const r2 = wc_direct();\n\
             assert.strictEqual(capCount, 2);\n\
             assert.strictEqual(r2.cap, 16);\n\
             // 2. preserve_key Insert (orig == primary) miss then hit.\n\
             const backing = new Map();\n\
             const trackedMap = {{\n\
               get(k) {{ log.push('get'); return backing.get(k); }},\n\
               set(k, v) {{ log.push('set'); return backing.set(k, v); }},\n\
             }};\n\
             let nextKey = {{ s: 'alpha', id: 1 }};\n\
             let nextOrig = {{ s: 'alpha', id: 99 }};\n\
             let nextVal = 10;\n\
             function get_map() {{ log.push('map'); return trackedMap; }}\n\
             function make_key() {{ log.push('key'); return nextKey; }}\n\
             function make_orig() {{ log.push('orig'); return nextOrig; }}\n\
             function make_val() {{ log.push('val'); return nextVal; }}\n\
             log = [];\n\
             const missRes = ins_preserve_same();\n\
             assert.deepStrictEqual(log, ['map', 'key', 'val', 'get', 'set']);\n\
             assert.strictEqual(missRes.TAG, 'None');\n\
             assert.strictEqual(backing.get('alpha')[0], 10);\n\
             assert.strictEqual(backing.get('alpha')[1].id, 1);\n\
             log = [];\n\
             nextKey = {{ s: 'alpha', id: 2 }};\n\
             nextVal = 20;\n\
             const hitRes = ins_preserve_same();\n\
             assert.deepStrictEqual(log, ['map', 'key', 'val', 'get']);\n\
             assert.strictEqual(hitRes.TAG, 'Some');\n\
             assert.strictEqual(hitRes._0, 10);\n\
             assert.strictEqual(backing.get('alpha')[0], 20);\n\
             assert.strictEqual(backing.get('alpha')[1].id, 1);\n\
             // 3. preserve_key Insert with distinct orig evaluates orig BEFORE val and get on both miss & hit.\n\
             log = [];\n\
             nextKey = {{ s: 'beta', id: 3 }};\n\
             nextOrig = {{ s: 'beta', id: 33 }};\n\
             nextVal = 30;\n\
             ins_preserve_distinct();\n\
             assert.deepStrictEqual(log, ['map', 'key', 'orig', 'val', 'get', 'set']);\n\
             assert.strictEqual(backing.get('beta')[1].id, 33);\n\
             log = [];\n\
             nextVal = 40;\n\
             ins_preserve_distinct();\n\
             assert.deepStrictEqual(log, ['map', 'key', 'orig', 'val', 'get']);\n\
             assert.strictEqual(backing.get('beta')[0], 40);\n\
             assert.strictEqual(backing.get('beta')[1].id, 33);\n\
             // 4. SetInsert evaluates key BEFORE reading recv.size.\n\
             const jsSet = new Set(['already']);\n\
             let setKeyToReturn = 'already';\n\
             let mutateDuringKey = true;\n\
             function get_set() {{ log.push('set_recv'); return jsSet; }}\n\
             function make_set_key() {{\n\
               log.push('set_key');\n\
               if (mutateDuringKey) jsSet.add('side_effect_' + jsSet.size);\n\
               return setKeyToReturn;\n\
             }}\n\
             log = [];\n\
             assert.strictEqual(set_ins_order(), false, 'existing key must return false even when key_expr grew the set');\n\
             assert.deepStrictEqual(log, ['set_recv', 'set_key']);\n\
             log = [];\n\
             setKeyToReturn = 'brand_new';\n\
             assert.strictEqual(set_ins_order(), true);\n\
             assert.deepStrictEqual(log, ['set_recv', 'set_key']);\n\
             // 5. Has with fat StrRef key evaluates recv BEFORE key prelude.\n\
             function make_fat_key() {{ log.push('fat_key'); return {{ $b: 'already', $o: 0, $l: 7 }}; }}\n\
             log = [];\n\
             assert.strictEqual(has_fat_order(), true);\n\
             assert.deepStrictEqual(log, ['set_recv', 'fat_key', 'bstr_of']);\n\
             // 6. SlotWriteVal evaluates map -> slot -> val.\n\
             const t1 = {{ v: new Int32Array(4) }};\n\
             function get_t1() {{ log.push('t1'); return t1; }}\n\
             function get_slot() {{ log.push('slot'); return 2; }}\n\
             log = [];\n\
             nextVal = 777;\n\
             slot_write_order();\n\
             assert.deepStrictEqual(log, ['t1', 'slot', 'val']);\n\
             assert.strictEqual(t1.v[2], 777);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "H2 native_map eval-order Node test failed:\n{}\nJS:\n{js_wc}\n{js_preserve_same}\n{js_preserve_distinct}\n{js_set_ins}\n{js_has_fat}\n{js_slot_write}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
