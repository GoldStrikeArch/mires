//! Phase C JavaScript lowering for first-class typed SSA [`OpKind::NativeMap`] operations.
//!
//! Resolves physical key encoding (`NativeString` vs `BaselineString`, `HostUtf16` vs `Bytes` vs
//! `FatSlice`, `NativeVec` vs baseline `Vec`, and scalarized `PackedPair` bit-packing) against
//! the final `HeapPlan` and `StrWireRepr` of the enclosing function, and lowers void-result
//! `Insert`/`SetInsert`/`Remove` (`op.result.is_none()`) directly to fast mutation paths with
//! zero `arguments.length` guards and zero dead `Option`/`bool` materialization.

use crate::jir::decline::OpClass;
use crate::lower::semantic_ops::map::{
    is_u16_ty, is_u8_ty, native_vec_string_field, BaselineStringLayout,
};
use crate::ptr;
use mires_jir_ssa::repr::{
    NativeMapAction, NativeMapKey, NativeMapKeyKind, NativeMapKind, NativeMapMeta, NativeMapOp, Op,
    OpKind, Tier1ArrayField, ValueId,
};
use mires_jsast::jsast::{self, AssignTarget, BinOp, Expr, Stmt};
use mires_object::jir::semantic::ConstTree;
use mires_object::jir::types::TypeId;
use mires_runtime::rt_helper::ShimHelper;

use super::super::call::Lowered;
use super::super::value;
use super::super::{decline, shim_call, JsCx, Res};

const HASH_MAX_ITEMS_32: f64 = 0x2fff_ffffu32 as f64;

fn tier1_find_helper(key_code: u8) -> ShimHelper {
    match key_code {
        1 => ShimHelper::T1FindI32,
        2 => ShimHelper::T1FindF64,
        _ => ShimHelper::T1FindU32,
    }
}

fn tier1_put_helper(key_code: u8) -> ShimHelper {
    match key_code {
        1 => ShimHelper::T1PutI32,
        2 => ShimHelper::T1PutF64,
        _ => ShimHelper::T1PutU32,
    }
}

fn tier1_del_helper(key_code: u8) -> ShimHelper {
    match key_code {
        1 => ShimHelper::T1DelI32,
        2 => ShimHelper::T1DelF64,
        _ => ShimHelper::T1DelU32,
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
                if meta.checks_hash_capacity && !self.const_u32_le(*cap, 0x2fff_ffff) {
                    let cap_ref = self.bind_if_complex(cap_expr.clone(), &mut prelude);
                    prelude.push(jsast::if_(
                        jsast::binary(BinOp::Gt, cap_ref, jsast::num(HASH_MAX_ITEMS_32)),
                        vec![jsast::expr_stmt(shim_call(
                            ShimHelper::JsAbort,
                            vec![jsast::string("capacity overflow")],
                        ))],
                    ));
                }
                let expr = if meta.kind.is_tier1() {
                    shim_call(
                        ShimHelper::T1New,
                        vec![
                            jsast::num(f64::from(meta.tier1_key_code)),
                            jsast::num(f64::from(meta.tier1_val_code)),
                            cap_expr,
                        ],
                    )
                } else {
                    self.emit_native_map_new(meta)
                };
                Ok(Lowered::Value(prelude, expr))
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
                let recv = self.native_map_recv(*map)?;
                let key_expr = self.emit_native_map_key(meta, key, &mut prelude)?;
                let expr = if meta.kind.is_tier1() {
                    jsast::binary(
                        BinOp::Ge,
                        shim_call(tier1_find_helper(meta.tier1_key_code), vec![recv, key_expr]),
                        jsast::num(0),
                    )
                } else {
                    jsast::method_call(recv, "has", vec![key_expr])
                };
                Ok(Lowered::Value(prelude, expr))
            }
            NativeMapAction::Probe { map, key } => {
                let recv = self.native_map_recv(*map)?;
                let key_expr = self.emit_native_map_key(meta, key, &mut prelude)?;
                let expr = match meta.kind {
                    NativeMapKind::JsMap => jsast::method_call(recv, "get", vec![key_expr]),
                    NativeMapKind::JsSet => jsast::method_call(recv, "has", vec![key_expr]),
                    NativeMapKind::Tier1Map | NativeMapKind::Tier1Set => {
                        shim_call(tier1_find_helper(meta.tier1_key_code), vec![recv, key_expr])
                    }
                };
                Ok(Lowered::Value(prelude, expr))
            }
            NativeMapAction::SlotIsHit { slot } => {
                let s = self.expr_of(*slot)?;
                let expr = match meta.kind {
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
                if val_is_zst {
                    return Ok(Lowered::Value(prelude, jsast::undefined()));
                }
                let s = self.expr_of(*slot)?;
                let expr = if meta.kind.is_tier1() {
                    let recv = self.native_map_recv(*map)?;
                    jsast::index(jsast::member(recv, "v"), s)
                } else if (val_is_indirect && !meta.preserve_key) || meta.unboxed_values {
                    s
                } else {
                    jsast::index(s, jsast::num(0))
                };
                Ok(Lowered::Value(prelude, expr))
            }
            NativeMapAction::SlotReadRef { map, slot, mutable } => {
                let (val_is_indirect, val_is_zst, val_align) = self.native_map_val_info(meta)?;
                if val_is_zst {
                    return Ok(Lowered::Value(
                        prelude,
                        ptr::slot(jsast::null(), jsast::num(val_align as f64)),
                    ));
                }
                if !meta.kind.is_tier1() && !val_is_indirect && meta.unboxed_values && *mutable {
                    return self.lower_unboxed_mut_slot_ref(meta, *map, *slot, prelude);
                }
                let s = self.expr_of(*slot)?;
                let expr = if meta.kind.is_tier1() {
                    let recv = self.native_map_recv(*map)?;
                    if val_is_indirect {
                        jsast::index(jsast::member(recv, "v"), s)
                    } else {
                        ptr::slot(jsast::member(recv, "v"), s)
                    }
                } else if val_is_indirect {
                    if meta.preserve_key {
                        jsast::index(s, jsast::num(0))
                    } else {
                        s
                    }
                } else if meta.unboxed_values {
                    ptr::slot(jsast::array(vec![s]), jsast::num(0))
                } else {
                    ptr::slot(s, jsast::num(0))
                };
                Ok(Lowered::Value(prelude, expr))
            }
            NativeMapAction::SlotWriteVal { map, slot, val } => {
                let (val_is_indirect, val_is_zst, _) = self.native_map_val_info(meta)?;
                if val_is_zst {
                    return Ok(Lowered::Done(prelude));
                }
                let val_expr = self.expr_of(*val)?;
                let s = self.expr_of(*slot)?;
                if meta.kind.is_tier1() {
                    let recv = self.native_map_recv(*map)?;
                    prelude.push(jsast::assign_stmt(
                        AssignTarget::Index(Box::new(jsast::member(recv, "v")), Box::new(s)),
                        val_expr,
                    ));
                } else if !val_is_indirect && !meta.unboxed_values {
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
                self.lower_native_map_insert(op, nm, *map, key, *val, prelude)
            }
            NativeMapAction::SetInsert { map, key } => {
                self.lower_native_set_insert(op, meta, *map, key, prelude)
            }
            NativeMapAction::Remove { map, key } => {
                self.lower_native_map_remove(op, meta, *map, key, prelude)
            }
            NativeMapAction::Clear { map } => {
                let recv = self.native_map_recv(*map)?;
                if meta.kind.is_tier1() {
                    prelude.push(jsast::expr_stmt(shim_call(ShimHelper::T1Clear, vec![recv])));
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
                        vec![jsast::expr_stmt(shim_call(
                            ShimHelper::JsAbort,
                            vec![jsast::string("capacity overflow")],
                        ))],
                    ));
                    if meta.kind.is_tier1() {
                        prelude.push(jsast::expr_stmt(shim_call(
                            ShimHelper::T1Reserve,
                            vec![recv_ref, add_ref],
                        )));
                    }
                } else if meta.kind.is_tier1() {
                    prelude.push(jsast::expr_stmt(shim_call(
                        ShimHelper::T1Reserve,
                        vec![recv, add],
                    )));
                }
                Ok(Lowered::Done(prelude))
            }
        }
    }

    fn emit_native_map_new(&mut self, meta: NativeMapMeta) -> Expr {
        match meta.kind {
            NativeMapKind::JsMap => jsast::new(jsast::id("Map"), vec![]),
            NativeMapKind::JsSet => jsast::new(jsast::id("Set"), vec![]),
            NativeMapKind::Tier1Map | NativeMapKind::Tier1Set => shim_call(
                ShimHelper::T1New,
                vec![
                    jsast::num(f64::from(meta.tier1_key_code)),
                    jsast::num(f64::from(meta.tier1_val_code)),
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
        let Some(raw_v_ty) = meta.val_ty else {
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
        if matches!(expr, Expr::Ident(_) | Expr::Num(_) | Expr::Bool(_)) {
            expr
        } else {
            let (stmt, id) = self.temp(expr);
            prelude.push(stmt);
            id
        }
    }

    fn const_u32_le(&self, v: ValueId, bound: u32) -> bool {
        let Some(op) = self.def_of(v) else {
            return false;
        };
        matches!(
            op.kind,
            OpKind::Const(ConstTree::Scalar { bits, bytes: 1 | 2 | 4 }) if (bits as u32) <= bound
        )
    }

    fn emit_native_map_key(
        &mut self,
        meta: NativeMapMeta,
        key: &NativeMapKey,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Expr> {
        let primary = self.expr_of(key.primary)?;
        match key.kind {
            NativeMapKeyKind::Direct { is_bool } => {
                if meta.kind.is_tier1() && (is_bool || meta.tier1_key_is_bool) {
                    Ok(jsast::cond(primary, jsast::num(1), jsast::num(0)))
                } else {
                    Ok(primary)
                }
            }
            NativeMapKeyKind::PackedPair {
                a_bits,
                b_bits,
                a_bool,
                b_bool,
            } => {
                let sec_id = key.secondary.ok_or_else(|| {
                    decline(
                        OpClass::Statement,
                        "PackedPair key missing secondary operand",
                    )
                })?;
                let secondary = self.expr_of(sec_id)?;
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
            NativeMapKeyKind::StrRef => {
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
            NativeMapKeyKind::OwnedString => {
                if self.heap().native_string_enabled {
                    Ok(jsast::member(primary, "s"))
                } else if self.heap().native_vec_enabled {
                    let peeled_k = self.table.peeled(meta.key_ty);
                    let vec_key = native_vec_string_field(self.table, self.interns, peeled_k)
                        .ok_or_else(|| {
                            decline(OpClass::Statement, "missing String vec field for NativeMap")
                        })?;
                    let vec_expr = self.bind_if_complex(jsast::member(primary, vec_key), prelude);
                    Ok(shim_call(
                        ShimHelper::BstrOf,
                        vec![
                            jsast::member(vec_expr.clone(), "buf"),
                            jsast::num(0),
                            jsast::member(vec_expr, "len"),
                        ],
                    ))
                } else {
                    let peeled_k = self.table.peeled(meta.key_ty);
                    let layout = BaselineStringLayout::of(self.table, self.interns, peeled_k)
                        .ok_or_else(|| {
                            decline(OpClass::Statement, "missing baseline String layout")
                        })?;
                    let k_ref = self.bind_if_complex(primary, prelude);
                    let ptr_expr =
                        self.bind_if_complex(layout.member(k_ref.clone(), &layout.ptr), prelude);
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
            NativeMapKeyKind::U16SliceRef => {
                if self.utf16_str_enabled() {
                    Ok(primary)
                } else {
                    let (buf, off, len) =
                        self.native_map_slice_parts(key.primary, primary, prelude);
                    Ok(shim_call(ShimHelper::U16Key, vec![buf, off, len]))
                }
            }
            NativeMapKeyKind::OwnedU16Vec => {
                if self.utf16_str_enabled() && self.heap().native_vec_enabled {
                    Ok(jsast::member(primary, "buf"))
                } else if self.heap().native_vec_enabled {
                    let v_ref = self.bind_if_complex(primary, prelude);
                    Ok(shim_call(
                        ShimHelper::U16Key,
                        vec![
                            jsast::member(v_ref.clone(), "buf"),
                            jsast::num(0),
                            jsast::member(v_ref, "len"),
                        ],
                    ))
                } else {
                    let peeled_k = self.table.peeled(meta.key_ty);
                    let layout =
                        BaselineStringLayout::of_vec(self.table, self.interns, peeled_k, is_u16_ty)
                            .ok_or_else(|| {
                                decline(OpClass::Statement, "missing baseline Vec<u16> layout")
                            })?;
                    let k_ref = self.bind_if_complex(primary, prelude);
                    let ptr_expr =
                        self.bind_if_complex(layout.member(k_ref.clone(), &layout.ptr), prelude);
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
            NativeMapKeyKind::U8SliceRef => {
                let (buf, off, len) = self.native_map_slice_parts(key.primary, primary, prelude);
                Ok(shim_call(ShimHelper::BstrOf, vec![buf, off, len]))
            }
            NativeMapKeyKind::OwnedU8Vec => {
                if self.heap().native_vec_enabled {
                    let v_ref = self.bind_if_complex(primary, prelude);
                    Ok(shim_call(
                        ShimHelper::BstrOf,
                        vec![
                            jsast::member(v_ref.clone(), "buf"),
                            jsast::num(0),
                            jsast::member(v_ref, "len"),
                        ],
                    ))
                } else {
                    let peeled_k = self.table.peeled(meta.key_ty);
                    let layout =
                        BaselineStringLayout::of_vec(self.table, self.interns, peeled_k, is_u8_ty)
                            .ok_or_else(|| {
                                decline(OpClass::Statement, "missing baseline Vec<u8> layout")
                            })?;
                    let k_ref = self.bind_if_complex(primary, prelude);
                    let ptr_expr =
                        self.bind_if_complex(layout.member(k_ref.clone(), &layout.ptr), prelude);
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
            if nv == none_variant {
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
                    let key = value::field_key_name(self.interns, v.fields[0].key)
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
                        probe_key = Some(key.clone());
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
        let map_ref = self.bind_if_complex(recv, &mut prelude);
        let key_expr = self.emit_native_map_key(meta, &key, &mut prelude)?;
        let key_ref = self.bind_if_complex(key_expr, &mut prelude);
        let null_proto = || jsast::method_call(jsast::id("Object"), "create", vec![jsast::null()]);
        let (desc_stmt, desc_id) = self.temp(null_proto());
        prelude.push(desc_stmt);
        prelude.push(jsast::assign_stmt(
            AssignTarget::member(desc_id.clone(), "get"),
            jsast::arrow(
                vec![],
                jsast::method_call(map_ref.clone(), "get", vec![key_ref.clone()]),
            ),
        ));
        prelude.push(jsast::assign_stmt(
            AssignTarget::member(desc_id.clone(), "set"),
            jsast::arrow(
                vec!["$v".to_owned()],
                jsast::method_call(map_ref, "set", vec![key_ref, jsast::id("$v")]),
            ),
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

    fn lower_native_map_insert(
        &mut self,
        op: &Op,
        nm: &NativeMapOp,
        map: ValueId,
        key: &NativeMapKey,
        val: ValueId,
        mut prelude: Vec<Stmt>,
    ) -> Res<Lowered> {
        let meta = nm.meta;
        let (val_is_indirect, val_is_zst, _) = self.native_map_val_info(meta)?;
        let recv_expr = self.native_map_recv(map)?;
        let recv = self.bind_if_complex(recv_expr, &mut prelude);
        let key_expr = self.emit_native_map_key(meta, key, &mut prelude)?;
        let val_expr = if val_is_zst {
            // Store a non-`undefined` marker so `map.get(k) !== undefined` distinguishes presence
            // from absence on ZST-valued maps such as `BTreeSet` (`BTreeMap<K, ()>`).
            jsast::num(1)
        } else {
            self.expr_of(val)?
        };

        if meta.kind.is_tier1() {
            let (idx_stmt, idx_id) = self.temp(shim_call(
                tier1_put_helper(meta.tier1_key_code),
                vec![
                    recv.clone(),
                    key_expr,
                    jsast::num(f64::from(meta.tier1_val_code)),
                ],
            ));
            prelude.push(idx_stmt);
            let Some(res) = op.result else {
                // Void fast path: zero old-value read, zero Option boxing, zero `arguments.length`.
                if !val_is_zst {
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
                return Ok(Lowered::Done(prelude));
            };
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

        // Tier-2 `JsMap`.
        let key_ref = self.bind_if_complex(key_expr, &mut prelude);
        let Some(res) = op.result else {
            // Void fast path: direct `m.set(k, v)` when `!preserve_key`, zero Option wrap!
            if meta.preserve_key {
                let orig_id = key.preserve_orig.unwrap_or(key.primary);
                let orig_expr = self.expr_of(orig_id)?;
                let (e_stmt, e_id) = self.temp(jsast::method_call(
                    recv.clone(),
                    "get",
                    vec![key_ref.clone()],
                ));
                prelude.push(e_stmt);
                prelude.push(jsast::if_else(
                    jsast::binary(BinOp::StrictEq, e_id.clone(), jsast::undefined()),
                    vec![jsast::expr_stmt(jsast::method_call(
                        recv,
                        "set",
                        vec![key_ref, jsast::array(vec![val_expr.clone(), orig_expr])],
                    ))],
                    vec![jsast::assign_stmt(
                        AssignTarget::Index(Box::new(e_id), Box::new(jsast::num(0))),
                        val_expr,
                    )],
                ));
            } else {
                let stored = if val_is_indirect || meta.unboxed_values {
                    val_expr
                } else {
                    jsast::array(vec![val_expr])
                };
                prelude.push(jsast::expr_stmt(jsast::method_call(
                    recv,
                    "set",
                    vec![key_ref, stored],
                )));
            }
            return Ok(Lowered::Done(prelude));
        };

        let opt_ty = self.ty_of(res)?;
        let none_e = self.emit_option_none(opt_ty)?;
        let (e_stmt, e_id) = self.temp(jsast::method_call(
            recv.clone(),
            "get",
            vec![key_ref.clone()],
        ));
        prelude.push(e_stmt);
        let (res_stmt, res_name) = self.temp_let(none_e);
        prelude.push(res_stmt);

        if meta.preserve_key {
            let orig_id = key.preserve_orig.unwrap_or(key.primary);
            let orig_expr = self.expr_of(orig_id)?;
            let (old_stmt, old_id) = self.temp(jsast::index(e_id.clone(), jsast::num(0)));
            let some_e = self.emit_option_some(opt_ty, old_id)?;
            prelude.push(jsast::if_else(
                jsast::binary(BinOp::StrictEq, e_id.clone(), jsast::undefined()),
                vec![jsast::expr_stmt(jsast::method_call(
                    recv,
                    "set",
                    vec![key_ref, jsast::array(vec![val_expr.clone(), orig_expr])],
                ))],
                vec![
                    old_stmt,
                    jsast::assign_stmt(
                        AssignTarget::Index(Box::new(e_id), Box::new(jsast::num(0))),
                        val_expr,
                    ),
                    jsast::assign_stmt(AssignTarget::ident(res_name.clone()), some_e),
                ],
            ));
        } else if val_is_indirect || meta.unboxed_values {
            let some_e = self.emit_option_some(opt_ty, e_id.clone())?;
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
        } else {
            let (old_stmt, old_id) = self.temp(jsast::index(e_id.clone(), jsast::num(0)));
            let some_e = self.emit_option_some(opt_ty, old_id)?;
            prelude.push(jsast::if_else(
                jsast::binary(BinOp::StrictEq, e_id.clone(), jsast::undefined()),
                vec![jsast::expr_stmt(jsast::method_call(
                    recv,
                    "set",
                    vec![key_ref, jsast::array(vec![val_expr.clone()])],
                ))],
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
        key: &NativeMapKey,
        mut prelude: Vec<Stmt>,
    ) -> Res<Lowered> {
        let recv = self.native_map_recv(map)?;
        let key_expr = self.emit_native_map_key(meta, key, &mut prelude)?;
        if meta.kind.is_tier1() {
            let call = shim_call(
                tier1_put_helper(meta.tier1_key_code),
                vec![recv, key_expr, jsast::num(-1)],
            );
            if op.result.is_none() {
                prelude.push(jsast::expr_stmt(call));
                Ok(Lowered::Done(prelude))
            } else {
                Ok(Lowered::Value(
                    prelude,
                    jsast::binary(BinOp::Lt, call, jsast::num(0)),
                ))
            }
        } else if op.result.is_none() {
            prelude.push(jsast::expr_stmt(jsast::method_call(
                recv,
                "add",
                vec![key_expr],
            )));
            Ok(Lowered::Done(prelude))
        } else {
            let recv_ref = self.bind_if_complex(recv, &mut prelude);
            let (sz_stmt, sz_id) = self.temp(jsast::member(recv_ref.clone(), "size"));
            prelude.push(sz_stmt);
            prelude.push(jsast::expr_stmt(jsast::method_call(
                recv_ref.clone(),
                "add",
                vec![key_expr],
            )));
            Ok(Lowered::Value(
                prelude,
                jsast::binary(BinOp::StrictNe, jsast::member(recv_ref, "size"), sz_id),
            ))
        }
    }

    fn lower_native_map_remove(
        &mut self,
        op: &Op,
        meta: NativeMapMeta,
        map: ValueId,
        key: &NativeMapKey,
        mut prelude: Vec<Stmt>,
    ) -> Res<Lowered> {
        let recv = self.native_map_recv(map)?;
        let key_expr = self.emit_native_map_key(meta, key, &mut prelude)?;
        if meta.kind.is_set() {
            if meta.kind.is_tier1() {
                let call = shim_call(tier1_del_helper(meta.tier1_key_code), vec![recv, key_expr]);
                if op.result.is_none() {
                    prelude.push(jsast::expr_stmt(call));
                    Ok(Lowered::Done(prelude))
                } else {
                    Ok(Lowered::Value(
                        prelude,
                        jsast::binary(BinOp::Ge, call, jsast::num(0)),
                    ))
                }
            } else {
                let call = jsast::method_call(recv, "delete", vec![key_expr]);
                if op.result.is_none() {
                    prelude.push(jsast::expr_stmt(call));
                    Ok(Lowered::Done(prelude))
                } else {
                    Ok(Lowered::Value(prelude, call))
                }
            }
        } else if meta.kind.is_tier1() {
            let recv_ref = self.bind_if_complex(recv, &mut prelude);
            let call = shim_call(
                tier1_del_helper(meta.tier1_key_code),
                vec![recv_ref.clone(), key_expr],
            );
            let Some(res) = op.result else {
                prelude.push(jsast::expr_stmt(call));
                return Ok(Lowered::Done(prelude));
            };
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
                    jsast::member(recv_ref.clone(), "v"),
                    idx_id.clone(),
                ));
                let some_e = self.emit_option_some(opt_ty, v_id)?;
                let mut body = vec![v_stmt];
                if meta.tier1_val_code == 8 {
                    body.push(jsast::assign_stmt(
                        AssignTarget::Index(
                            Box::new(jsast::member(recv_ref, "v")),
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
            let Some(res) = op.result else {
                prelude.push(jsast::expr_stmt(jsast::method_call(
                    recv,
                    "delete",
                    vec![key_expr],
                )));
                return Ok(Lowered::Done(prelude));
            };
            let (val_is_indirect, _, _) = self.native_map_val_info(meta)?;
            let recv_ref = self.bind_if_complex(recv, &mut prelude);
            let key_ref = self.bind_if_complex(key_expr, &mut prelude);
            let (e_stmt, e_id) = self.temp(jsast::method_call(
                recv_ref.clone(),
                "get",
                vec![key_ref.clone()],
            ));
            prelude.push(e_stmt);
            let opt_ty = self.ty_of(res)?;
            let none_e = self.emit_option_none(opt_ty)?;
            let (res_stmt, res_name) = self.temp_let(none_e);
            prelude.push(res_stmt);
            let unwrapped = if (val_is_indirect && !meta.preserve_key) || meta.unboxed_values {
                e_id.clone()
            } else {
                jsast::index(e_id.clone(), jsast::num(0))
            };
            let some_e = self.emit_option_some(opt_ty, unwrapped)?;
            prelude.push(jsast::if_(
                jsast::binary(BinOp::StrictNe, e_id, jsast::undefined()),
                vec![
                    jsast::expr_stmt(jsast::method_call(recv_ref, "delete", vec![key_ref])),
                    jsast::assign_stmt(AssignTarget::ident(res_name.clone()), some_e),
                ],
            ));
            Ok(Lowered::Value(prelude, jsast::id(res_name)))
        }
    }

    fn temp_let(&mut self, init: Expr) -> (Stmt, String) {
        self.temp_var(init)
    }
}
