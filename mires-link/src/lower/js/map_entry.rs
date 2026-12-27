//! Phase C zero-allocation scalarization of non-escaping `StdHashMap::entry` calls.
//!
//! When a committed `HashMap::entry(&mut map, key)` returns an `Entry<'_, K, V>` that never escapes
//! the current function (only inspected by `Discriminant`, variant `Field` extraction into
//! `OccupiedEntry`/`VacantEntry`, and direct calls to their leaf methods such as `into_mut`,
//! `get`, `get_mut`, `insert`, `remove`, `key`, `into_key`, and `VacantEntry` drop), this pass
//! replaces the `Entry` enum and `OccupiedEntry`/`VacantEntry` handles with scalar function-top
//! locals (`$emN`, `$ekN`, `$esN`/`$evN`, and `$erkN` when `preserve_key` is active).
//!
//! This eliminates all temporary `{ TAG, _0 }` and `{ m, i }` / `{ m, k, v }` heap allocations as
//! well as the JS helper call overhead for idiomatic `*map.entry(k).or_insert_with(...)` and
//! `match map.entry(k)` loops on both Tier-1 flat TypedArray tables and Tier-2 JS `Map`s.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, Op, OpKind, RCallee, RTerm, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, CompoundOp, Expr, Stmt};
use mires_object::item::JsName;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::DropGlue;
use mires_object::jir::types::{TypeId, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use crate::lower::semantic_ops::map::{
    emit_pack_tuple, emit_unpack_tuple, emit_unwrap_slot_to_obj, EntryKeyEncoding, EntryValLayout,
    HashAuxOp, MapEntryMeta, MapInlineOp,
};
use crate::ptr;

use super::call::Lowered;
use super::{shim_call, value, JsCx, Res};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ScalarEntryRole {
    Entry(usize),
    Occupied(usize),
    OccupiedRef(usize),
    Vacant(usize),
    VacantRef(usize),
}

#[derive(Clone, Copy, Debug)]
struct ScalarEntrySlot {
    meta: MapEntryMeta,
    entry_ty: TypeId,
}

impl ScalarEntrySlot {
    fn map_var(idx: usize) -> String {
        format!("$em{idx}")
    }

    fn key_var(idx: usize) -> String {
        format!("$ek{idx}")
    }

    fn state_var(idx: usize) -> String {
        format!("$es{idx}")
    }

    fn raw_key_var(idx: usize) -> String {
        format!("$erk{idx}")
    }
}

/// Per-function plan of non-escaping `StdHashMap::entry` sites lowered directly to scalar locals.
#[derive(Default)]
pub(super) struct ScalarEntryPlan {
    entries: Vec<ScalarEntrySlot>,
    /// Root `HashMap::entry` result `ValueId` -> entry slot index.
    entry_calls: BTreeMap<ValueId, usize>,
    /// Every SSA value representing a scalarized `Entry`, `OccupiedEntry`, `VacantEntry`, or
    /// direct borrow of one, mapped to its role and entry slot index.
    roles: BTreeMap<ValueId, ScalarEntryRole>,
    /// Values whose declarations and defining ops (`Copy`/`Move`/`Field`/`BorrowView`) are elided.
    skipped_values: BTreeSet<ValueId>,
}

impl ScalarEntryPlan {
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn is_skipped_decl(&self, v: ValueId) -> bool {
        self.skipped_values.contains(&v)
    }

    pub(super) fn decls(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.entries.len() * 3);
        for (idx, slot) in self.entries.iter().enumerate() {
            out.push(ScalarEntrySlot::map_var(idx));
            out.push(ScalarEntrySlot::key_var(idx));
            out.push(ScalarEntrySlot::state_var(idx));
            if slot.meta.preserve_key {
                out.push(ScalarEntrySlot::raw_key_var(idx));
            }
        }
        out
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass non-escaping HashMap::entry SSA use audit covering all Entry/Occupied/Vacant roles"
    )]
    pub(super) fn analyze(
        func: &Func,
        table: &TypeTable,
        interns: &Interns,
        map_inline_ops: Option<&BTreeMap<JsName, MapInlineOp>>,
    ) -> Self {
        let Some(inline_ops) = map_inline_ops else {
            return Self::default();
        };
        if inline_ops.is_empty() {
            return Self::default();
        }

        // Fast scan: check whether this function actually calls any committed `HashMap::entry`.
        let mut candidates: Vec<(ValueId, MapEntryMeta, TypeId)> = Vec::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                if args.len() != 2 {
                    continue;
                }
                let Some(name) = interns.str(*link_name) else {
                    continue;
                };
                let Some(&MapInlineOp::Entry(meta)) = inline_ops.get(name) else {
                    continue;
                };
                let Some(map_arg_ty) = func.values.get(args[0]).map(|v| v.ty) else {
                    continue;
                };
                if value::is_slot(table, map_arg_ty) {
                    continue;
                }
                let Some(entry_ty) = func.values.get(res).map(|v| v.ty) else {
                    continue;
                };
                if value::variant_tag(table, interns, entry_ty, meta.occ_variant).is_none()
                    || value::variant_tag(table, interns, entry_ty, meta.vac_variant).is_none()
                {
                    continue;
                }
                candidates.push((res, meta, entry_ty));
            }
        }
        if candidates.is_empty() {
            return Self::default();
        }

        // Build per-value use index once for functions that have at least one `entry()` call.
        let n = func.values.len();
        let mut op_uses: Vec<Vec<&Op>> = vec![Vec::new(); n];
        let mut has_term_use: Vec<bool> = vec![false; n];
        for block in &func.blocks {
            for op in block.all_ops() {
                for u in op.kind.uses() {
                    if let Some(slot) = op_uses.get_mut(u.0 as usize) {
                        slot.push(op);
                    }
                }
            }
            for u in block.term.uses() {
                if let Some(flag) = has_term_use.get_mut(u.0 as usize) {
                    *flag = true;
                }
            }
            if let RTerm::Invoke { .. } = &block.term {
                // `block.term.uses()` already covers `Invoke` args and unwind/normal edge args.
            }
        }

        let is_vacant_drop = |glue: &DropGlue, expected_map: TypeId| -> bool {
            match glue {
                DropGlue::None => true,
                DropGlue::Direct(target) => interns.str(target.link_name).is_some_and(|s| {
                    matches!(
                        inline_ops.get(s),
                        Some(MapInlineOp::EntryAux {
                            map_ty,
                            op: HashAuxOp::VacantDrop,
                        }) if *map_ty == expected_map
                    )
                }),
                DropGlue::Dynamic => false,
            }
        };

        let mut plan = Self::default();
        for (root_val, meta, entry_ty) in candidates {
            let idx = plan.entries.len();
            let mut local_roles: BTreeMap<ValueId, ScalarEntryRole> = BTreeMap::new();
            let mut local_skipped: BTreeSet<ValueId> = BTreeSet::new();
            let mut stack: Vec<(ValueId, ScalarEntryRole)> =
                vec![(root_val, ScalarEntryRole::Entry(idx))];
            local_roles.insert(root_val, ScalarEntryRole::Entry(idx));
            local_skipped.insert(root_val);

            let mut ok = true;
            while let Some((v, role)) = stack.pop() {
                if has_term_use.get(v.0 as usize).copied().unwrap_or(true) {
                    ok = false;
                    break;
                }
                for &op in op_uses.get(v.0 as usize).into_iter().flatten() {
                    let step_ok = match (role, &op.kind) {
                        (_, OpKind::Copy(src) | OpKind::Move(src)) if *src == v => {
                            if let Some(res) = op.result {
                                if let Some(&prev) = local_roles.get(&res) {
                                    prev == role
                                } else {
                                    local_roles.insert(res, role);
                                    local_skipped.insert(res);
                                    stack.push((res, role));
                                    true
                                }
                            } else {
                                false
                            }
                        }
                        (ScalarEntryRole::Entry(_), OpKind::Discriminant(base)) if *base == v => {
                            true
                        }
                        (
                            ScalarEntryRole::Entry(_),
                            OpKind::Field {
                                base,
                                variant: Some(var),
                                field: 0,
                            },
                        ) if *base == v => {
                            let next_role = if *var == meta.occ_variant {
                                Some(ScalarEntryRole::Occupied(idx))
                            } else if *var == meta.vac_variant {
                                Some(ScalarEntryRole::Vacant(idx))
                            } else {
                                None
                            };
                            match (next_role, op.result) {
                                (Some(nr), Some(res)) => {
                                    if let Some(&prev) = local_roles.get(&res) {
                                        prev == nr
                                    } else {
                                        local_roles.insert(res, nr);
                                        local_skipped.insert(res);
                                        stack.push((res, nr));
                                        true
                                    }
                                }
                                _ => false,
                            }
                        }
                        (
                            ScalarEntryRole::Entry(_),
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue,
                            },
                        ) if *r == v && path.is_empty() && matches!(glue, DropGlue::None) => true,
                        (
                            ScalarEntryRole::Occupied(_),
                            OpKind::BorrowView {
                                root: Root::Value(r),
                                path,
                                ..
                            },
                        ) if *r == v && path.is_empty() => {
                            if let Some(res) = op.result {
                                let nr = ScalarEntryRole::OccupiedRef(idx);
                                if let Some(&prev) = local_roles.get(&res) {
                                    prev == nr
                                } else {
                                    local_roles.insert(res, nr);
                                    local_skipped.insert(res);
                                    stack.push((res, nr));
                                    true
                                }
                            } else {
                                false
                            }
                        }
                        (
                            ScalarEntryRole::Vacant(_),
                            OpKind::BorrowView {
                                root: Root::Value(r),
                                path,
                                mutable: false,
                            },
                        ) if *r == v && path.is_empty() => {
                            if let Some(res) = op.result {
                                let nr = ScalarEntryRole::VacantRef(idx);
                                if let Some(&prev) = local_roles.get(&res) {
                                    prev == nr
                                } else {
                                    local_roles.insert(res, nr);
                                    local_skipped.insert(res);
                                    stack.push((res, nr));
                                    true
                                }
                            } else {
                                false
                            }
                        }
                        (
                            ScalarEntryRole::Occupied(_)
                            | ScalarEntryRole::OccupiedRef(_)
                            | ScalarEntryRole::VacantRef(_),
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue: DropGlue::None,
                            },
                        ) if *r == v && path.is_empty() => true,
                        (
                            ScalarEntryRole::Vacant(_),
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue,
                            },
                        ) if *r == v && path.is_empty() && is_vacant_drop(glue, meta.map_ty) => {
                            true
                        }
                        (
                            _,
                            OpKind::Call {
                                callee: RCallee::Direct { link_name, .. },
                                args,
                                ..
                            },
                        ) if args.first() == Some(&v) && !args[1..].contains(&v) => interns
                            .str(*link_name)
                            .and_then(|s| inline_ops.get(s))
                            .is_some_and(|inline| match (role, inline) {
                                (
                                    ScalarEntryRole::Occupied(_),
                                    MapInlineOp::EntryAux { map_ty, op },
                                ) if *map_ty == meta.map_ty => matches!(
                                    op,
                                    HashAuxOp::OccupiedIntoMut | HashAuxOp::OccupiedRemove
                                ),
                                (
                                    ScalarEntryRole::OccupiedRef(_),
                                    MapInlineOp::EntryAux { map_ty, op },
                                ) if *map_ty == meta.map_ty => matches!(
                                    op,
                                    HashAuxOp::OccupiedGet
                                        | HashAuxOp::OccupiedGetMut
                                        | HashAuxOp::OccupiedInsert
                                ),
                                (
                                    ScalarEntryRole::Vacant(_),
                                    MapInlineOp::EntryAux { map_ty, op },
                                ) if *map_ty == meta.map_ty => match op {
                                    HashAuxOp::VacantInsert => true,
                                    HashAuxOp::VacantIntoKey => {
                                        meta.preserve_key
                                            || matches!(
                                                meta.key_encoding,
                                                EntryKeyEncoding::Direct { .. }
                                                    | EntryKeyEncoding::PackedTuple(_)
                                            )
                                    }
                                    _ => false,
                                },
                                (
                                    ScalarEntryRole::VacantRef(_),
                                    MapInlineOp::EntryAux { map_ty, op },
                                ) if *map_ty == meta.map_ty => {
                                    *op == HashAuxOp::VacantKey
                                        && (meta.preserve_key
                                            || matches!(
                                                meta.key_encoding,
                                                EntryKeyEncoding::Direct { .. }
                                                    | EntryKeyEncoding::PackedTuple(_)
                                            ))
                                }
                                _ => false,
                            }),
                        _ => false,
                    };
                    if !step_ok {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }

            if ok && local_roles.keys().all(|v| !plan.roles.contains_key(v)) {
                plan.entries.push(ScalarEntrySlot { meta, entry_ty });
                plan.entry_calls.insert(root_val, idx);
                plan.roles.extend(local_roles);
                plan.skipped_values.extend(local_skipped);
            }
        }

        plan
    }
}

fn encode_entry_key(key_expr: Expr, meta: MapEntryMeta) -> Expr {
    match meta.key_encoding {
        EntryKeyEncoding::Direct { is_bool } => {
            if is_bool && meta.tier1.is_some() {
                jsast::cond(key_expr, jsast::num(1), jsast::num(0))
            } else {
                key_expr
            }
        }
        EntryKeyEncoding::PackedTuple(spec) => emit_pack_tuple(key_expr, spec),
        EntryKeyEncoding::NativeString => jsast::member(key_expr, "s"),
        EntryKeyEncoding::NativeUtf16StrVec => jsast::member(key_expr, "buf"),
        EntryKeyEncoding::NativeVecU16 => shim_call(
            ShimHelper::U16Key,
            vec![
                jsast::member(key_expr.clone(), "buf"),
                jsast::num(0),
                jsast::member(key_expr, "len"),
            ],
        ),
        EntryKeyEncoding::NativeVecU8 => shim_call(
            ShimHelper::BstrOf,
            vec![
                jsast::member(key_expr.clone(), "buf"),
                jsast::num(0),
                jsast::member(key_expr, "len"),
            ],
        ),
        EntryKeyEncoding::U16SliceRef => shim_call(
            ShimHelper::U16Key,
            vec![
                ptr::slot_buf(key_expr.clone()),
                ptr::slot_off(key_expr.clone()),
                ptr::slot_len(key_expr),
            ],
        ),
        EntryKeyEncoding::U8SliceRef => shim_call(
            ShimHelper::BstrOf,
            vec![
                ptr::slot_buf(key_expr.clone()),
                ptr::slot_off(key_expr.clone()),
                ptr::slot_len(key_expr),
            ],
        ),
        EntryKeyEncoding::ObjIdUnwrapSlot => emit_unwrap_slot_to_obj(key_expr),
    }
}

fn decode_scalar_vacant_key(idx: usize, meta: MapEntryMeta) -> Expr {
    if meta.preserve_key {
        return jsast::id(ScalarEntrySlot::raw_key_var(idx));
    }
    let key_id = jsast::id(ScalarEntrySlot::key_var(idx));
    match meta.key_encoding {
        EntryKeyEncoding::Direct { is_bool } => {
            if is_bool && meta.tier1.is_some() {
                jsast::binary(BinOp::StrictNe, key_id, jsast::num(0))
            } else {
                key_id
            }
        }
        EntryKeyEncoding::PackedTuple(spec) => emit_unpack_tuple(key_id, spec),
        _ => key_id,
    }
}

fn zst_ref(align: u64) -> Expr {
    ptr::slot(jsast::null(), jsast::num(align as f64))
}

fn tier1_val_ref_expr(map_id: Expr, slot_expr: Expr, meta: MapEntryMeta) -> Expr {
    match meta.val_layout {
        EntryValLayout::Zst { align } => zst_ref(align),
        EntryValLayout::Indirect => jsast::index(jsast::member(map_id, "v"), slot_expr),
        EntryValLayout::Direct => ptr::slot(jsast::member(map_id, "v"), slot_expr),
    }
}

fn tier2_val_ref_expr(entry_expr: Expr, meta: MapEntryMeta) -> Expr {
    match meta.val_layout {
        EntryValLayout::Zst { align } => zst_ref(align),
        EntryValLayout::Indirect => {
            if meta.preserve_key {
                jsast::index(entry_expr, jsast::num(0))
            } else {
                entry_expr
            }
        }
        EntryValLayout::Direct => ptr::slot(entry_expr, jsast::num(0)),
    }
}

fn tier2_val_owned_expr(entry_expr: Expr, meta: MapEntryMeta) -> Expr {
    match meta.val_layout {
        EntryValLayout::Zst { .. } => jsast::undefined(),
        EntryValLayout::Direct => jsast::index(entry_expr, jsast::num(0)),
        EntryValLayout::Indirect => {
            if meta.preserve_key {
                jsast::index(entry_expr, jsast::num(0))
            } else {
                entry_expr
            }
        }
    }
}

impl<'a> JsCx<'a> {
    pub(super) fn is_skipped_scalar_entry_decl(&self, v: ValueId) -> bool {
        self.scalar_entries.is_skipped_decl(v)
    }

    pub(super) fn scalar_entry_decls(&self) -> Vec<String> {
        self.scalar_entries.decls()
    }

    /// Lowers scalarized `HashMap::entry` calls and elides alias/extract/drop ops for their
    /// non-escaping `Entry`, `OccupiedEntry`, and `VacantEntry` values.
    pub(super) fn try_scalar_entry_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        if self.scalar_entries.is_empty() {
            return Ok(None);
        }

        // Elide no-op / VacantDrop drops on scalarized Entry / OccupiedEntry / VacantEntry values.
        if let OpKind::Drop {
            root: Root::Value(r),
            path,
            ..
        } = &op.kind
        {
            if path.is_empty() && self.scalar_entries.roles.contains_key(r) {
                return Ok(Some(Vec::new()));
            }
        }

        let Some(result) = op.result else {
            return Ok(None);
        };

        if let Some(&idx) = self.scalar_entries.entry_calls.get(&result) {
            let OpKind::Call { args, .. } = &op.kind else {
                return Ok(None);
            };
            let meta = self.scalar_entries.entries[idx].meta;
            let map_expr = self.expr_of(args[0])?;
            let key_expr = self.expr_of(args[1])?;
            let mut stmts = Vec::with_capacity(4);
            let map_var = ScalarEntrySlot::map_var(idx);
            let key_var = ScalarEntrySlot::key_var(idx);
            let state_var = ScalarEntrySlot::state_var(idx);
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(map_var.clone()),
                map_expr,
            ));
            let key_src = if meta.preserve_key {
                let rk_var = ScalarEntrySlot::raw_key_var(idx);
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(rk_var.clone()),
                    key_expr,
                ));
                jsast::id(rk_var)
            } else if matches!(
                meta.key_encoding,
                EntryKeyEncoding::PackedTuple(_)
                    | EntryKeyEncoding::NativeVecU16
                    | EntryKeyEncoding::NativeVecU8
                    | EntryKeyEncoding::U16SliceRef
                    | EntryKeyEncoding::U8SliceRef
                    | EntryKeyEncoding::ObjIdUnwrapSlot
            ) && !matches!(&key_expr, Expr::Ident(_))
            {
                let (stmt, id) = self.temp(key_expr);
                stmts.push(stmt);
                id
            } else {
                key_expr
            };
            let encoded_key = encode_entry_key(key_src, meta);
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(key_var.clone()),
                encoded_key,
            ));
            let state_expr = if let Some(layout) = meta.tier1 {
                shim_call(
                    super::emit::native_map::tier1_find_helper(layout.key),
                    vec![jsast::id(map_var), jsast::id(key_var)],
                )
            } else if meta.adaptive_str {
                let m = jsast::id(map_var);
                let k = jsast::id(key_var);
                jsast::cond(
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(m.clone(), "d"),
                        jsast::null(),
                    ),
                    jsast::index(jsast::member(m.clone(), "d"), k.clone()),
                    jsast::method_call(jsast::member(m, "m"), "get", vec![k]),
                )
            } else {
                jsast::method_call(jsast::id(map_var), "get", vec![jsast::id(key_var)])
            };
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(state_var),
                state_expr,
            ));
            return Ok(Some(stmts));
        }

        if self.scalar_entries.skipped_values.contains(&result) {
            return Ok(Some(Vec::new()));
        }

        Ok(None)
    }

    /// Emits the discriminant test for a scalarized `Entry` (`$es < 0` on Tier-1, `$es === undefined`
    /// on Tier-2) without ever allocating an `Entry` enum object.
    pub(super) fn try_scalar_entry_discriminant(
        &self,
        base: ValueId,
        result: ValueId,
        result_ty: TypeId,
    ) -> Option<Expr> {
        let Some(&ScalarEntryRole::Entry(idx)) = self.scalar_entries.roles.get(&base) else {
            return None;
        };
        let slot = self.scalar_entries.entries[idx];
        let state_id = jsast::id(ScalarEntrySlot::state_var(idx));
        let is_vacant = if slot.meta.tier1.is_some() {
            jsast::binary(BinOp::Lt, state_id, jsast::num(0))
        } else {
            jsast::binary(BinOp::StrictEq, state_id, jsast::undefined())
        };
        let as_tag = self.plan.tag_values.contains(&result);
        let (vac_lit, occ_lit) = if as_tag {
            (
                value::variant_tag(
                    self.table,
                    self.interns,
                    slot.entry_ty,
                    slot.meta.vac_variant,
                )?,
                value::variant_tag(
                    self.table,
                    self.interns,
                    slot.entry_ty,
                    slot.meta.occ_variant,
                )?,
            )
        } else {
            let discr_repr = self.table.int_repr(result_ty);
            (
                value::discriminant_literal_for(
                    self.table,
                    slot.entry_ty,
                    slot.meta.vac_variant,
                    Some(result_ty),
                    discr_repr,
                ),
                value::discriminant_literal_for(
                    self.table,
                    slot.entry_ty,
                    slot.meta.occ_variant,
                    Some(result_ty),
                    discr_repr,
                ),
            )
        };
        Some(jsast::cond(is_vacant, vac_lit, occ_lit))
    }

    /// Lowers direct calls to `OccupiedEntry::*` / `VacantEntry::*` on a scalarized entry handle.
    #[expect(
        clippy::too_many_lines,
        reason = "handles all OccupiedEntry and VacantEntry inline operations across Tier-1, JsMap, and AdaptiveStrMap"
    )]
    pub(super) fn try_lower_scalar_entry_call(
        &mut self,
        callee: &RCallee,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if self.scalar_entries.is_empty() {
            return Ok(None);
        }
        let Some(inline_ops) = self.plans.repr.map_inline_ops else {
            return Ok(None);
        };
        let RCallee::Direct { link_name, .. } = callee else {
            return Ok(None);
        };
        let Some(name) = self.interns.str(*link_name) else {
            return Ok(None);
        };
        let Some(&MapInlineOp::EntryAux { map_ty, op }) = inline_ops.get(name) else {
            return Ok(None);
        };
        let Some(&recv) = args.first() else {
            return Ok(None);
        };
        let idx = match self.scalar_entries.roles.get(&recv).copied() {
            Some(
                ScalarEntryRole::Occupied(i)
                | ScalarEntryRole::OccupiedRef(i)
                | ScalarEntryRole::Vacant(i)
                | ScalarEntryRole::VacantRef(i),
            ) => i,
            _ => return Ok(None),
        };
        let meta = self.scalar_entries.entries[idx].meta;
        if meta.map_ty != map_ty {
            return Ok(None);
        }
        let map_id = jsast::id(ScalarEntrySlot::map_var(idx));
        let key_id = jsast::id(ScalarEntrySlot::key_var(idx));
        let state_var = ScalarEntrySlot::state_var(idx);
        let state_id = jsast::id(state_var.clone());

        match op {
            HashAuxOp::OccupiedGet | HashAuxOp::OccupiedGetMut | HashAuxOp::OccupiedIntoMut => {
                let expr = if meta.tier1.is_some() {
                    tier1_val_ref_expr(map_id, state_id, meta)
                } else {
                    tier2_val_ref_expr(state_id, meta)
                };
                Ok(Some(Lowered::value(expr)))
            }
            HashAuxOp::OccupiedInsert => {
                let [_, val_arg] = args else {
                    return Ok(None);
                };
                if meta.val_layout.is_zst() {
                    return Ok(Some(Lowered::value(jsast::undefined())));
                }
                let val_expr = self.expr_of(*val_arg)?;
                if meta.tier1.is_some() {
                    let (old_stmt, old_id) = self.temp(jsast::index(
                        jsast::member(map_id.clone(), "v"),
                        state_id.clone(),
                    ));
                    let write_stmt = jsast::assign_stmt(
                        jsast::AssignTarget::index(jsast::member(map_id, "v"), state_id),
                        val_expr,
                    );
                    Ok(Some(Lowered::Value(vec![old_stmt, write_stmt], old_id)))
                } else if meta.preserve_key || !meta.val_layout.is_indirect() {
                    let (old_stmt, old_id) =
                        self.temp(jsast::index(state_id.clone(), jsast::num(0)));
                    let write_stmt = jsast::assign_stmt(
                        jsast::AssignTarget::index(state_id, jsast::num(0)),
                        val_expr,
                    );
                    Ok(Some(Lowered::Value(vec![old_stmt, write_stmt], old_id)))
                } else {
                    let (old_stmt, old_id) = self.temp(state_id);
                    let (v_stmt, v_id) = self.temp(val_expr);
                    let update_state =
                        jsast::assign_stmt(jsast::AssignTarget::ident(state_var), v_id.clone());
                    let set_stmt = if meta.adaptive_str {
                        jsast::if_else(
                            jsast::binary(
                                BinOp::StrictNe,
                                jsast::member(map_id.clone(), "d"),
                                jsast::null(),
                            ),
                            vec![jsast::assign_stmt(
                                jsast::AssignTarget::index(
                                    jsast::member(map_id.clone(), "d"),
                                    key_id.clone(),
                                ),
                                v_id.clone(),
                            )],
                            vec![jsast::expr_stmt(jsast::method_call(
                                jsast::member(map_id, "m"),
                                "set",
                                vec![key_id, v_id],
                            ))],
                        )
                    } else {
                        jsast::expr_stmt(jsast::method_call(map_id, "set", vec![key_id, v_id]))
                    };
                    Ok(Some(Lowered::Value(
                        vec![old_stmt, v_stmt, update_state, set_stmt],
                        old_id,
                    )))
                }
            }
            HashAuxOp::OccupiedRemove => {
                if let Some(layout) = meta.tier1 {
                    let mut stmts = Vec::with_capacity(5);
                    let ret_expr = if meta.val_layout.is_zst() {
                        jsast::undefined()
                    } else {
                        let (old_stmt, old_id) = self.temp(jsast::index(
                            jsast::member(map_id.clone(), "v"),
                            state_id.clone(),
                        ));
                        stmts.push(old_stmt);
                        old_id
                    };
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(
                            jsast::member(map_id.clone(), "c"),
                            state_id.clone(),
                        ),
                        jsast::num(1),
                    ));
                    stmts.push(jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Sub,
                        jsast::AssignTarget::member(map_id.clone(), "size"),
                        jsast::num(1),
                    )));
                    stmts.push(jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::AssignTarget::member(map_id.clone(), "tomb"),
                        jsast::num(1),
                    )));
                    if layout.val.is_js_array() && !meta.val_layout.is_zst() {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(jsast::member(map_id, "v"), state_id),
                            jsast::undefined(),
                        ));
                    }
                    Ok(Some(Lowered::Value(stmts, ret_expr)))
                } else if meta.adaptive_str {
                    let del_stmt = jsast::if_else(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::member(map_id.clone(), "d"),
                            jsast::null(),
                        ),
                        vec![
                            jsast::expr_stmt(jsast::method_call(
                                jsast::id("Reflect"),
                                "deleteProperty",
                                vec![jsast::member(map_id.clone(), "d"), key_id.clone()],
                            )),
                            jsast::expr_stmt(jsast::compound_assign(
                                CompoundOp::Sub,
                                jsast::AssignTarget::member(map_id.clone(), "size"),
                                jsast::num(1),
                            )),
                        ],
                        vec![jsast::if_(
                            jsast::method_call(
                                jsast::member(map_id.clone(), "m"),
                                "delete",
                                vec![key_id],
                            ),
                            vec![jsast::expr_stmt(jsast::compound_assign(
                                CompoundOp::Sub,
                                jsast::AssignTarget::member(map_id, "size"),
                                jsast::num(1),
                            ))],
                        )],
                    );
                    Ok(Some(Lowered::Value(
                        vec![del_stmt],
                        tier2_val_owned_expr(state_id, meta),
                    )))
                } else {
                    let del_stmt =
                        jsast::expr_stmt(jsast::method_call(map_id, "delete", vec![key_id]));
                    Ok(Some(Lowered::Value(
                        vec![del_stmt],
                        tier2_val_owned_expr(state_id, meta),
                    )))
                }
            }
            HashAuxOp::VacantInsert => {
                let [_, val_arg] = args else {
                    return Ok(None);
                };
                if let Some(layout) = meta.tier1 {
                    let mut stmts = Vec::with_capacity(2);
                    let v_code = jsast::num(f64::from(layout.val.code()));
                    let (slot_stmt, slot_id) = self.temp(jsast::unary(
                        jsast::UnOp::BitNot,
                        shim_call(
                            super::emit::native_map::tier1_put_helper(layout.key),
                            vec![map_id.clone(), key_id, v_code],
                        ),
                    ));
                    stmts.push(slot_stmt);
                    if !meta.val_layout.is_zst() {
                        let val_expr = self.expr_of(*val_arg)?;
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(
                                jsast::member(map_id.clone(), "v"),
                                slot_id.clone(),
                            ),
                            val_expr,
                        ));
                    }
                    let ret_expr = tier1_val_ref_expr(map_id, slot_id, meta);
                    Ok(Some(Lowered::Value(stmts, ret_expr)))
                } else {
                    let val_expr = if meta.val_layout.is_zst() {
                        jsast::num(0)
                    } else {
                        self.expr_of(*val_arg)?
                    };
                    let stored = if meta.preserve_key {
                        jsast::array(vec![val_expr, jsast::id(ScalarEntrySlot::raw_key_var(idx))])
                    } else if meta.val_layout.is_zst() || meta.val_layout.is_indirect() {
                        val_expr
                    } else {
                        jsast::array(vec![val_expr])
                    };
                    let (nv_stmt, nv_id) = self.temp(stored);
                    let set_stmt = if meta.adaptive_str {
                        jsast::if_else(
                            jsast::binary(
                                BinOp::StrictNe,
                                jsast::member(map_id.clone(), "d"),
                                jsast::null(),
                            ),
                            vec![
                                jsast::assign_stmt(
                                    jsast::AssignTarget::index(
                                        jsast::member(map_id.clone(), "d"),
                                        key_id.clone(),
                                    ),
                                    nv_id.clone(),
                                ),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    jsast::AssignTarget::member(map_id.clone(), "size"),
                                    jsast::num(1),
                                )),
                            ],
                            vec![
                                jsast::expr_stmt(jsast::method_call(
                                    jsast::member(map_id.clone(), "m"),
                                    "set",
                                    vec![key_id, nv_id.clone()],
                                )),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    jsast::AssignTarget::member(map_id.clone(), "size"),
                                    jsast::num(1),
                                )),
                                jsast::if_(
                                    jsast::binary(
                                        BinOp::Ge,
                                        jsast::member(map_id.clone(), "size"),
                                        jsast::num(
                                            crate::lower::semantic_ops::map::ADAPTIVE_STR_PROMOTE_THRESHOLD,
                                        ),
                                    ),
                                    crate::lower::semantic_ops::map::emit_adaptive_promote_stmts(
                                        map_id, false,
                                    ),
                                ),
                            ],
                        )
                    } else {
                        jsast::expr_stmt(jsast::method_call(
                            map_id,
                            "set",
                            vec![key_id, nv_id.clone()],
                        ))
                    };
                    let ret_expr = tier2_val_ref_expr(nv_id, meta);
                    Ok(Some(Lowered::Value(vec![nv_stmt, set_stmt], ret_expr)))
                }
            }
            HashAuxOp::VacantKey => {
                let owned = decode_scalar_vacant_key(idx, meta);
                let k_ref = if meta.key_is_indirect {
                    owned
                } else {
                    ptr::slot(jsast::array(vec![owned]), jsast::num(0))
                };
                Ok(Some(Lowered::value(k_ref)))
            }
            HashAuxOp::VacantIntoKey => {
                Ok(Some(Lowered::value(decode_scalar_vacant_key(idx, meta))))
            }
            HashAuxOp::VacantDrop => Ok(Some(Lowered::Done(Vec::new()))),
            _ => Ok(None),
        }
    }
}
