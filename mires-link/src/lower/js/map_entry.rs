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

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RCallee, RTerm, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, CompoundOp, Expr, Stmt};
use mires_object::item::JsName;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::DropGlue;
use mires_object::jir::types::{TypeId, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use crate::lower::semantic_ops::map::{
    emit_pack_tuple, emit_unpack_tuple, emit_unwrap_slot_to_obj, val_ty_supports_unboxed_mut_ref,
    EntryKeyEncoding, EntryValLayout, HashAuxOp, HashIterFamily, MapEntryMeta, MapInlineOp,
    Tier1IterNextMeta,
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
    /// Non-escaping `&mut V` produced by `OccupiedIntoMut` / `OccupiedGetMut` / `VacantInsert` on
    /// a Tier-2 [`EntryValLayout::UnboxedDirect`] map. Reads load `$esN` directly; stores update
    /// `$esN` and write back to `$emN` without ever allocating an `Object.defineProperty` wrapper.
    UnboxedMutRef(usize),
    Tier1IterOpt(usize),
    Tier1IterRef(usize),
}

#[derive(Clone, Copy, Debug)]
struct ScalarEntrySlot {
    meta: MapEntryMeta,
    entry_ty: TypeId,
}

#[derive(Clone, Copy, Debug)]
struct ScalarTier1IterSlot {
    meta: Tier1IterNextMeta,
    opt_ty: TypeId,
    none_variant: u32,
    some_variant: u32,
}

impl ScalarTier1IterSlot {
    fn hit_var(idx: usize) -> String {
        format!("$t1h{idx}")
    }

    fn val_var(idx: usize) -> String {
        format!("$t1v{idx}")
    }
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

/// Per-function plan of non-escaping `StdHashMap::entry` and Tier-1 iterator `next()` sites
/// lowered directly to scalar locals.
#[derive(Default)]
pub(super) struct ScalarEntryPlan {
    entries: Vec<ScalarEntrySlot>,
    /// Root `HashMap::entry` result `ValueId` -> entry slot index.
    entry_calls: BTreeMap<ValueId, usize>,
    /// Non-escaping Tier-1 `Keys::next` / `Values::next` / `Set::Iter::next` slots.
    tier1_iters: Vec<ScalarTier1IterSlot>,
    /// Root Tier-1 `Iterator::next` result `ValueId` -> `tier1_iters` slot index.
    tier1_iter_calls: BTreeMap<ValueId, usize>,
    /// Every SSA value representing a scalarized `Entry`, `OccupiedEntry`, `VacantEntry`,
    /// `UnboxedDirect` `&mut V`, Tier-1 iterator `Option<&T>` / `&T`, or direct borrow of one,
    /// mapped to its role and index.
    roles: BTreeMap<ValueId, ScalarEntryRole>,
    /// Values whose declarations and defining ops (`Copy`/`Move`/`Field`/`BorrowView`) are elided.
    skipped_values: BTreeSet<ValueId>,
    /// For edge-crossing `UnboxedMutRef` values, the CFG block parameters they flow into via
    /// `Goto`/`Switch` edges (used to match `plan.physical_slots` cleanly with zero object allocs).
    unboxed_ref_edge_targets: BTreeMap<ValueId, Vec<ValueId>>,
}

impl ScalarEntryPlan {
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.tier1_iters.is_empty()
    }

    pub(super) fn is_skipped_decl(&self, v: ValueId) -> bool {
        self.skipped_values.contains(&v)
    }

    fn edge_targets_physical_slot(&self, v: ValueId, physical_slots: &BTreeSet<ValueId>) -> bool {
        self.unboxed_ref_edge_targets
            .get(&v)
            .is_some_and(|targets| targets.iter().any(|t| physical_slots.contains(t)))
    }

    pub(super) fn decls(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.entries.len() * 3 + self.tier1_iters.len() * 2);
        for (idx, slot) in self.entries.iter().enumerate() {
            out.push(ScalarEntrySlot::map_var(idx));
            out.push(ScalarEntrySlot::key_var(idx));
            out.push(ScalarEntrySlot::state_var(idx));
            if slot.meta.preserve_key {
                out.push(ScalarEntrySlot::raw_key_var(idx));
            }
        }
        for idx in 0..self.tier1_iters.len() {
            out.push(ScalarTier1IterSlot::hit_var(idx));
            out.push(ScalarTier1IterSlot::val_var(idx));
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

        // Fast scan: check whether this function calls any committed `HashMap::entry` or
        // Tier-1 scalar `Iterator::next`.
        let mut candidates: Vec<(ValueId, MapEntryMeta, TypeId)> = Vec::new();
        let mut tier1_candidates: Vec<(ValueId, Tier1IterNextMeta, TypeId, u32, u32)> = Vec::new();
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
                let Some(name) = interns.str(*link_name) else {
                    continue;
                };
                match inline_ops.get(name) {
                    Some(&MapInlineOp::Entry(meta)) if args.len() == 2 => {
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
                            || value::variant_tag(table, interns, entry_ty, meta.vac_variant)
                                .is_none()
                        {
                            continue;
                        }
                        candidates.push((res, meta, entry_ty));
                    }
                    Some(&MapInlineOp::Tier1IterNext(meta))
                        if args.len() == 1
                            && matches!(
                                meta.family,
                                HashIterFamily::MapKeys
                                    | HashIterFamily::SetIter
                                    | HashIterFamily::MapValues
                            ) =>
                    {
                        let Some(iter_arg_ty) = func.values.get(args[0]).map(|v| v.ty) else {
                            continue;
                        };
                        if value::is_slot(table, iter_arg_ty) {
                            continue;
                        }
                        let Some(opt_ty) = func.values.get(res).map(|v| v.ty) else {
                            continue;
                        };
                        let Some((none_var, some_var)) =
                            find_direct_ref_option_variants(table, interns, opt_ty)
                        else {
                            continue;
                        };
                        tier1_candidates.push((res, meta, opt_ty, none_var, some_var));
                    }
                    _ => {}
                }
            }
        }
        if candidates.is_empty() && tier1_candidates.is_empty() {
            return Self::default();
        }

        // Build per-value use index once for functions that have at least one `entry()` call.
        let n = func.values.len();
        let mut op_uses: Vec<Vec<&Op>> = vec![Vec::new(); n];
        let mut has_term_use: Vec<bool> = vec![false; n];
        let mut block_params_set: BTreeSet<ValueId> = BTreeSet::new();
        let mut entry_params_set: BTreeSet<ValueId> = BTreeSet::new();
        let mut edge_targets_by_arg: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
        let mut incoming_param_args: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
        let mut non_edge_term_use: Vec<bool> = vec![false; n];
        for (bi, block) in func.blocks.iter_enumerated() {
            for &p in &block.params {
                block_params_set.insert(p);
                if bi.0 == 0 {
                    entry_params_set.insert(p);
                }
            }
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
            match &block.term {
                RTerm::Goto(t) => {
                    for (pi, &arg) in t.args.iter().enumerate() {
                        if let Some(&param) = func.blocks[t.block].params.get(pi) {
                            edge_targets_by_arg.entry(arg).or_default().push(param);
                            incoming_param_args.entry(param).or_default().push(arg);
                        } else if let Some(flag) = non_edge_term_use.get_mut(arg.0 as usize) {
                            *flag = true;
                        }
                    }
                }
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    if let Some(flag) = non_edge_term_use.get_mut(scrut.0 as usize) {
                        *flag = true;
                    }
                    for target in cases
                        .iter()
                        .map(|c| &c.target)
                        .chain(std::iter::once(default))
                    {
                        for (pi, &arg) in target.args.iter().enumerate() {
                            if let Some(&param) = func.blocks[target.block].params.get(pi) {
                                edge_targets_by_arg.entry(arg).or_default().push(param);
                                incoming_param_args.entry(param).or_default().push(arg);
                            } else if let Some(flag) = non_edge_term_use.get_mut(arg.0 as usize) {
                                *flag = true;
                            }
                        }
                    }
                }
                _ => {
                    for u in block.term.uses() {
                        if let Some(flag) = non_edge_term_use.get_mut(u.0 as usize) {
                            *flag = true;
                        }
                    }
                }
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
            let mut unboxed_ref_roots: Vec<ValueId> = Vec::new();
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
                        ) if args.first() == Some(&v) && !args[1..].contains(&v) => {
                            let aux = interns.str(*link_name).and_then(|s| inline_ops.get(s));
                            let mut mut_ref_op = false;
                            let matched = aux.is_some_and(|inline| match (role, inline) {
                                (
                                    ScalarEntryRole::Occupied(_),
                                    MapInlineOp::EntryAux { map_ty, op },
                                ) if *map_ty == meta.map_ty => {
                                    if *op == HashAuxOp::OccupiedIntoMut {
                                        mut_ref_op = true;
                                        true
                                    } else {
                                        *op == HashAuxOp::OccupiedRemove
                                    }
                                }
                                (
                                    ScalarEntryRole::OccupiedRef(_),
                                    MapInlineOp::EntryAux { map_ty, op },
                                ) if *map_ty == meta.map_ty => {
                                    if *op == HashAuxOp::OccupiedGetMut {
                                        mut_ref_op = true;
                                        true
                                    } else {
                                        matches!(
                                            op,
                                            HashAuxOp::OccupiedGet | HashAuxOp::OccupiedInsert
                                        )
                                    }
                                }
                                (
                                    ScalarEntryRole::Vacant(_),
                                    MapInlineOp::EntryAux { map_ty, op },
                                ) if *map_ty == meta.map_ty => match op {
                                    HashAuxOp::VacantInsert => {
                                        mut_ref_op = true;
                                        true
                                    }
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
                            });
                            if matched && mut_ref_op && meta.val_layout.is_unboxed_direct() {
                                if let Some(res) = op.result {
                                    unboxed_ref_roots.push(res);
                                }
                            }
                            matched
                        }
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

            // Phase 2 (for `EntryValLayout::UnboxedDirect`): verify every `&mut V` produced by
            // `OccupiedIntoMut` / `OccupiedGetMut` / `VacantInsert` stays strictly local (only
            // unused, reborrowed, merged via `Goto`/`Switch` block-param phis whose incoming edges
            // all come from this exact entry slot, or directly read/written via `Deref`/`StoreThrough`).
            let mut local_unboxed_edge_targets: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
            if ok && meta.val_layout.is_unboxed_direct() && !unboxed_ref_roots.is_empty() {
                let mut unboxed_refs: BTreeSet<ValueId> = BTreeSet::new();
                let mut unboxed_phis: Vec<ValueId> = Vec::new();
                let mut ref_work: Vec<ValueId> = Vec::new();
                let ref_role = ScalarEntryRole::UnboxedMutRef(idx);
                for root in unboxed_ref_roots {
                    if let Some(&prev) = local_roles.get(&root) {
                        if prev != ref_role {
                            ok = false;
                            break;
                        }
                    } else {
                        local_roles.insert(root, ref_role);
                        unboxed_refs.insert(root);
                        ref_work.push(root);
                    }
                }
                while ok {
                    let Some(rv) = ref_work.pop() else {
                        break;
                    };
                    if non_edge_term_use
                        .get(rv.0 as usize)
                        .copied()
                        .unwrap_or(true)
                    {
                        ok = false;
                        break;
                    }
                    if let Some(targets) = edge_targets_by_arg.get(&rv) {
                        for &target_param in targets {
                            if entry_params_set.contains(&target_param) {
                                ok = false;
                                break;
                            }
                            if let Some(&prev) = local_roles.get(&target_param) {
                                if prev != ref_role {
                                    ok = false;
                                    break;
                                }
                            } else {
                                local_roles.insert(target_param, ref_role);
                                unboxed_refs.insert(target_param);
                                unboxed_phis.push(target_param);
                                ref_work.push(target_param);
                            }
                        }
                        if !ok {
                            break;
                        }
                        local_unboxed_edge_targets.insert(rv, targets.clone());
                    }
                    for &op in op_uses.get(rv.0 as usize).into_iter().flatten() {
                        let step_ok = match &op.kind {
                            OpKind::Copy(src) | OpKind::Move(src) if *src == rv => {
                                if let Some(res) = op.result {
                                    if let Some(&prev) = local_roles.get(&res) {
                                        prev == ref_role
                                    } else {
                                        local_roles.insert(res, ref_role);
                                        unboxed_refs.insert(res);
                                        ref_work.push(res);
                                        true
                                    }
                                } else {
                                    false
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(r),
                                path,
                                ..
                            } if *r == rv && path.as_slice() == [Proj::Deref] => {
                                if let Some(res) = op.result {
                                    if let Some(&prev) = local_roles.get(&res) {
                                        prev == ref_role
                                    } else {
                                        local_roles.insert(res, ref_role);
                                        unboxed_refs.insert(res);
                                        ref_work.push(res);
                                        true
                                    }
                                } else {
                                    false
                                }
                            }
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue: DropGlue::None,
                            } if *r == rv && path.is_empty() => true,
                            OpKind::Deref(src) if *src == rv => op.result.is_some_and(|r| {
                                func.values
                                    .get(r)
                                    .is_some_and(|vd| val_ty_supports_unboxed_mut_ref(table, vd.ty))
                            }),
                            OpKind::StoreThrough { ptr, v } if *ptr == rv && *v != rv => func
                                .values
                                .get(*v)
                                .is_some_and(|vd| val_ty_supports_unboxed_mut_ref(table, vd.ty)),
                            _ => false,
                        };
                        if !step_ok {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    // Fail closed if any merged block param has ANY incoming edge from outside
                    // this entry slot's `unboxed_refs` set.
                    for phi in unboxed_phis {
                        let all_incoming_ok = incoming_param_args.get(&phi).is_some_and(|args| {
                            !args.is_empty() && args.iter().all(|a| unboxed_refs.contains(a))
                        });
                        if !all_incoming_ok {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    // Elide JS declarations ONLY for `UnboxedMutRef` values that never cross a
                    // CFG edge (neither block params nor terminator edge args), so `emit_edge_copy`
                    // never writes to an undeclared identifier.
                    for rv in unboxed_refs {
                        if !block_params_set.contains(&rv)
                            && !has_term_use.get(rv.0 as usize).copied().unwrap_or(true)
                        {
                            local_skipped.insert(rv);
                        }
                    }
                }
            }

            if ok && local_roles.keys().all(|v| !plan.roles.contains_key(v)) {
                plan.entries.push(ScalarEntrySlot { meta, entry_ty });
                plan.entry_calls.insert(root_val, idx);
                plan.roles.extend(local_roles);
                plan.skipped_values.extend(local_skipped);
                plan.unboxed_ref_edge_targets
                    .extend(local_unboxed_edge_targets);
            }
        }

        // Audit non-escaping Tier-1 `Keys::next` / `Values::next` / `Set::Iter::next` calls:
        // when the returned `Option<&T>` and unwrapped `&T` never escape to terminators, calls,
        // or pointer identity ops (only `Discriminant`, `Field(some, 0)`, aliases, and `Deref`),
        // replace the call + `{ $b, $o }` slot allocation with an inline scan into two scalar
        // locals (`$t1hN` hit flag, `$t1vN` unboxed value).
        for (root_val, meta, opt_ty, none_variant, some_variant) in tier1_candidates {
            let idx = plan.tier1_iters.len();
            let mut local_roles: BTreeMap<ValueId, ScalarEntryRole> = BTreeMap::new();
            let mut local_skipped: BTreeSet<ValueId> = BTreeSet::new();
            let mut work: Vec<(ValueId, ScalarEntryRole)> = Vec::new();
            local_roles.insert(root_val, ScalarEntryRole::Tier1IterOpt(idx));
            local_skipped.insert(root_val);
            work.push((root_val, ScalarEntryRole::Tier1IterOpt(idx)));
            let mut ok = true;

            while let Some((val, role)) = work.pop() {
                if has_term_use.get(val.0 as usize).copied().unwrap_or(true) {
                    ok = false;
                    break;
                }
                let Some(uses) = op_uses.get(val.0 as usize) else {
                    ok = false;
                    break;
                };
                for &use_op in uses {
                    let step_ok = match (&role, &use_op.kind) {
                        (ScalarEntryRole::Tier1IterOpt(_), OpKind::Discriminant(base))
                            if *base == val =>
                        {
                            true
                        }
                        (
                            ScalarEntryRole::Tier1IterOpt(_) | ScalarEntryRole::Tier1IterRef(_),
                            OpKind::Copy(src) | OpKind::Move(src),
                        ) if *src == val => {
                            if let Some(next) = use_op.result {
                                if local_roles.insert(next, role).is_none() {
                                    local_skipped.insert(next);
                                    work.push((next, role));
                                }
                                true
                            } else {
                                false
                            }
                        }
                        (
                            ScalarEntryRole::Tier1IterOpt(_) | ScalarEntryRole::Tier1IterRef(_),
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue: DropGlue::None,
                            },
                        ) if *r == val && path.is_empty() => true,
                        (
                            ScalarEntryRole::Tier1IterOpt(_),
                            OpKind::Field {
                                base,
                                variant,
                                field: 0,
                            },
                        ) if *base == val
                            && (*variant == Some(some_variant) || variant.is_none()) =>
                        {
                            if let Some(next) = use_op.result {
                                let next_role = ScalarEntryRole::Tier1IterRef(idx);
                                if local_roles.insert(next, next_role).is_none() {
                                    local_skipped.insert(next);
                                    work.push((next, next_role));
                                }
                                true
                            } else {
                                false
                            }
                        }
                        (
                            ScalarEntryRole::Tier1IterRef(_),
                            OpKind::BorrowView {
                                root: Root::Value(r),
                                path,
                                mutable: false,
                            },
                        ) if *r == val && path.as_slice() == [Proj::Deref] => {
                            if let Some(next) = use_op.result {
                                let next_role = ScalarEntryRole::Tier1IterRef(idx);
                                if local_roles.insert(next, next_role).is_none() {
                                    local_skipped.insert(next);
                                    work.push((next, next_role));
                                }
                                true
                            } else {
                                false
                            }
                        }
                        (ScalarEntryRole::Tier1IterRef(_), OpKind::Deref(src)) if *src == val => {
                            use_op.result.is_some_and(|r| {
                                func.values.get(r).is_some_and(|v| {
                                    !table.is_indirect(v.ty)
                                        && !table.is_zst(v.ty)
                                        && !matches!(
                                            table.int_repr(v.ty),
                                            mires_object::jir::types::IntRepr::BigInt
                                        )
                                })
                            })
                        }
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
                plan.tier1_iters.push(ScalarTier1IterSlot {
                    meta,
                    opt_ty,
                    none_variant,
                    some_variant,
                });
                plan.tier1_iter_calls.insert(root_val, idx);
                plan.roles.extend(local_roles);
                plan.skipped_values.extend(local_skipped);
            }
        }

        plan
    }
}

fn find_direct_ref_option_variants(
    table: &TypeTable,
    interns: &Interns,
    opt_ty: TypeId,
) -> Option<(u32, u32)> {
    use mires_object::jir::types::TypeKind;
    let peeled = table.peeled(opt_ty);
    let variants = table.variants(peeled);
    if variants.len() != 2 {
        return None;
    }
    let mut none_var = None;
    let mut some_var = None;
    for (idx, v) in variants.iter().enumerate() {
        let mut non_zst = v.fields.iter().filter(|f| !table.is_zst(f.ty));
        match (non_zst.next(), non_zst.next()) {
            (None, _) => none_var = Some(idx as u32),
            (Some(only), None) => {
                let f_peeled = table.peeled(only.ty);
                let TypeKind::Reference {
                    pointee,
                    mutable: false,
                } = table.get(f_peeled)?.kind
                else {
                    return None;
                };
                if table.is_indirect(pointee) || table.is_zst(pointee) {
                    return None;
                }
                some_var = Some(idx as u32);
            }
            _ => return None,
        }
    }
    let (nv, sv) = (none_var?, some_var?);
    let is_null_niche = matches!(
        table.enum_repr(peeled),
        Some(mires_object::jir::types::EnumRepr::Specialized(
            mires_object::jir::types::SpecializedEnumRepr::NullNiche { .. }
        ))
    );
    if !is_null_niche {
        value::variant_tag(table, interns, opt_ty, nv)?;
        value::variant_tag(table, interns, opt_ty, sv)?;
    }
    Some((nv, sv))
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
        EntryValLayout::Direct | EntryValLayout::UnboxedDirect => {
            ptr::slot(jsast::member(map_id, "v"), slot_expr)
        }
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
        EntryValLayout::UnboxedDirect => ptr::slot(jsast::array(vec![entry_expr]), jsast::num(0)),
    }
}

fn tier2_val_owned_expr(entry_expr: Expr, meta: MapEntryMeta) -> Expr {
    match meta.val_layout {
        EntryValLayout::Zst { .. } => jsast::undefined(),
        EntryValLayout::Direct => jsast::index(entry_expr, jsast::num(0)),
        EntryValLayout::UnboxedDirect => entry_expr,
        EntryValLayout::Indirect => {
            if meta.preserve_key {
                jsast::index(entry_expr, jsast::num(0))
            } else {
                entry_expr
            }
        }
    }
}

/// Emits `$esN = val_expr;` plus map insertion of `$esN` under `$ekN` for a Tier-2
/// [`EntryValLayout::UnboxedDirect`] `VacantEntry::insert` (handling `AdaptiveStrMap` size +
/// promotion and `JsMap` `.set`, with ZERO `[v]` cell or `Object.defineProperty` allocation).
fn emit_unboxed_vacant_insert_stmts(idx: usize, meta: MapEntryMeta, val_expr: Expr) -> Vec<Stmt> {
    let map_id = jsast::id(ScalarEntrySlot::map_var(idx));
    let key_id = jsast::id(ScalarEntrySlot::key_var(idx));
    let state_var = ScalarEntrySlot::state_var(idx);
    let state_id = jsast::id(state_var.clone());
    let assign_state = jsast::assign_stmt(jsast::AssignTarget::ident(state_var), val_expr);
    let set_stmt = if meta.adaptive_str {
        jsast::if_else(
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(map_id.clone(), "d"),
                jsast::null(),
            ),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::index(jsast::member(map_id.clone(), "d"), key_id.clone()),
                    state_id.clone(),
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
                    vec![key_id, state_id],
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
                        jsast::num(crate::lower::semantic_ops::map::ADAPTIVE_STR_PROMOTE_THRESHOLD),
                    ),
                    crate::lower::semantic_ops::map::emit_adaptive_promote_stmts(map_id, false),
                ),
            ],
        )
    } else {
        jsast::expr_stmt(jsast::method_call(map_id, "set", vec![key_id, state_id]))
    };
    vec![assign_state, set_stmt]
}

/// Emits `$esN = val_expr;` plus map overwrite of the already-present `$ekN` entry for a Tier-2
/// [`EntryValLayout::UnboxedDirect`] `StoreThrough` on a scalarized `&mut V`.
fn emit_unboxed_overwrite_stmts(idx: usize, meta: MapEntryMeta, val_expr: Expr) -> Vec<Stmt> {
    let map_id = jsast::id(ScalarEntrySlot::map_var(idx));
    let key_id = jsast::id(ScalarEntrySlot::key_var(idx));
    let state_var = ScalarEntrySlot::state_var(idx);
    let state_id = jsast::id(state_var.clone());
    let assign_state = jsast::assign_stmt(jsast::AssignTarget::ident(state_var), val_expr);
    let set_stmt = if meta.adaptive_str {
        jsast::if_else(
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(map_id.clone(), "d"),
                jsast::null(),
            ),
            vec![jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::member(map_id.clone(), "d"), key_id.clone()),
                state_id.clone(),
            )],
            vec![jsast::expr_stmt(jsast::method_call(
                jsast::member(map_id, "m"),
                "set",
                vec![key_id, state_id],
            ))],
        )
    } else {
        jsast::expr_stmt(jsast::method_call(map_id, "set", vec![key_id, state_id]))
    };
    vec![assign_state, set_stmt]
}

impl<'a> JsCx<'a> {
    pub(super) fn is_skipped_scalar_entry_decl(&self, v: ValueId) -> bool {
        self.scalar_entries.is_skipped_decl(v)
    }

    pub(super) fn scalar_entry_decls(&self) -> Vec<String> {
        self.scalar_entries.decls()
    }

    /// Binds a zero-allocation placeholder for an edge-crossing `UnboxedMutRef` value whose actual
    /// reads and writes are lowered directly against `$esN`/`$emN`.
    fn assign_unboxed_mut_ref_dummy(&mut self, result: ValueId, stmts: &mut Vec<Stmt>) -> Res<()> {
        if self.plan.physical_slots.contains(&result) {
            if let Some(name) = self.name_of(result) {
                let base = name.to_owned();
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(format!("{base}$buf")),
                    jsast::null(),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(format!("{base}$off")),
                    jsast::num(0),
                ));
            }
            return Ok(());
        }
        let dummy = if self
            .scalar_entries
            .edge_targets_physical_slot(result, &self.plan.physical_slots)
        {
            ptr::slot(jsast::null(), jsast::num(0))
        } else {
            jsast::undefined()
        };
        if self.is_inline(result) {
            self.cache_expr(result, dummy);
        } else if let Some(name) = self.name_of(result) {
            let target_name = name.to_owned();
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(target_name),
                dummy,
            ));
        }
        Ok(())
    }

    fn try_unboxed_mut_ref_op_stmts(
        &mut self,
        op: &Op,
        result: ValueId,
        idx: usize,
    ) -> Res<Option<Vec<Stmt>>> {
        let meta = self.scalar_entries.entries[idx].meta;
        let skipped = self.scalar_entries.skipped_values.contains(&result);
        match &op.kind {
            OpKind::Call { callee, args, .. } => {
                let RCallee::Direct { link_name, .. } = callee else {
                    return Ok(None);
                };
                let Some(inline_ops) = self.plans.repr.map_inline_ops else {
                    return Ok(None);
                };
                let Some(name) = self.interns.str(*link_name) else {
                    return Ok(None);
                };
                let Some(&MapInlineOp::EntryAux { map_ty, op: aux_op }) = inline_ops.get(name)
                else {
                    return Ok(None);
                };
                if map_ty != meta.map_ty {
                    return Ok(None);
                }
                let mut stmts = match aux_op {
                    HashAuxOp::OccupiedIntoMut | HashAuxOp::OccupiedGetMut => Vec::new(),
                    HashAuxOp::VacantInsert => {
                        let [_, val_arg] = args.as_slice() else {
                            return Ok(None);
                        };
                        let val_expr = self.expr_of(*val_arg)?;
                        emit_unboxed_vacant_insert_stmts(idx, meta, val_expr)
                    }
                    _ => return Ok(None),
                };
                if !skipped {
                    self.assign_unboxed_mut_ref_dummy(result, &mut stmts)?;
                }
                Ok(Some(stmts))
            }
            OpKind::Copy(_) | OpKind::Move(_) | OpKind::BorrowView { .. } => {
                if skipped {
                    return Ok(Some(Vec::new()));
                }
                let mut stmts = Vec::new();
                self.assign_unboxed_mut_ref_dummy(result, &mut stmts)?;
                Ok(Some(stmts))
            }
            _ => Ok(None),
        }
    }

    /// Lowers scalarized `HashMap::entry` calls and elides alias/extract/drop ops for their
    /// non-escaping `Entry`, `OccupiedEntry`, `VacantEntry`, and `UnboxedDirect` `&mut V` values.
    pub(super) fn try_scalar_entry_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        if self.scalar_entries.is_empty() {
            return Ok(None);
        }

        // Elide no-op / VacantDrop drops on scalarized Entry / OccupiedEntry / VacantEntry /
        // UnboxedMutRef values.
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

        // Direct scalar writeback (`*r = val`) on a scalarized `UnboxedDirect` `&mut V`.
        if let OpKind::StoreThrough { ptr, v } = &op.kind {
            if let Some(&ScalarEntryRole::UnboxedMutRef(idx)) = self.scalar_entries.roles.get(ptr) {
                let meta = self.scalar_entries.entries[idx].meta;
                let val_expr = self.expr_of(*v)?;
                return Ok(Some(emit_unboxed_overwrite_stmts(idx, meta, val_expr)));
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

        if let Some(&idx) = self.scalar_entries.tier1_iter_calls.get(&result) {
            let OpKind::Call { args, .. } = &op.kind else {
                return Ok(None);
            };
            let meta = self.scalar_entries.tier1_iters[idx].meta;
            let iter_expr = self.expr_of(args[0])?;
            let hit_var = ScalarTier1IterSlot::hit_var(idx);
            let val_var = ScalarTier1IterSlot::val_var(idx);
            let mut stmts = Vec::with_capacity(4);
            let (e_stmt, e_id) = self.temp(iter_expr);
            stmts.push(e_stmt);
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(hit_var.clone()),
                jsast::boolean(false),
            ));
            let (m_stmt, m_id) = self.temp(jsast::member(e_id.clone(), "m"));
            let (c_stmt, c_id) = self.temp(jsast::member(m_id.clone(), "c"));
            let (i_stmt, i_name) = self.temp_var(jsast::member(e_id.clone(), "i"));
            let i_id = jsast::id(i_name.clone());
            let (l_stmt, l_id) = self.temp(jsast::member(c_id.clone(), "length"));
            let raw_val = match meta.family {
                HashIterFamily::MapKeys | HashIterFamily::SetIter => {
                    let elem = jsast::index(jsast::member(m_id, "k"), i_id.clone());
                    if meta.layout.key_is_bool {
                        jsast::binary(BinOp::StrictNe, elem, jsast::num(0))
                    } else {
                        elem
                    }
                }
                HashIterFamily::MapValues => jsast::index(jsast::member(m_id, "v"), i_id.clone()),
                _ => return Ok(None),
            };
            let scan_body = vec![
                m_stmt,
                c_stmt,
                i_stmt,
                l_stmt,
                jsast::while_(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::Lt, i_id.clone(), l_id.clone()),
                        jsast::binary(BinOp::Lt, jsast::index(c_id, i_id.clone()), jsast::num(128)),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::AssignTarget::ident(i_name),
                        jsast::num(1),
                    ))],
                ),
                jsast::if_else(
                    jsast::binary(BinOp::Lt, i_id.clone(), l_id),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::member(e_id.clone(), "i"),
                            jsast::binary(BinOp::Add, i_id.clone(), jsast::num(1)),
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            CompoundOp::Sub,
                            jsast::AssignTarget::member(e_id.clone(), "n"),
                            jsast::num(1),
                        )),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident(hit_var),
                            jsast::boolean(true),
                        ),
                        jsast::assign_stmt(jsast::AssignTarget::ident(val_var), raw_val),
                    ],
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::member(e_id.clone(), "i"),
                        i_id,
                    )],
                ),
            ];
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictNe, jsast::member(e_id, "n"), jsast::num(0)),
                scan_body,
            ));
            return Ok(Some(stmts));
        }

        if let OpKind::Deref(src) = &op.kind {
            let raw_opt = match self.scalar_entries.roles.get(src).copied() {
                Some(ScalarEntryRole::Tier1IterRef(idx)) => {
                    Some(jsast::id(ScalarTier1IterSlot::val_var(idx)))
                }
                Some(ScalarEntryRole::UnboxedMutRef(idx)) => {
                    Some(jsast::id(ScalarEntrySlot::state_var(idx)))
                }
                _ => None,
            };
            if let Some(raw) = raw_opt {
                let expr = if self.is_word32_u32(result) {
                    jsast::binary(BinOp::BitOr, raw, jsast::num(0))
                } else {
                    raw
                };
                if self.is_inline(result) {
                    self.cache_expr(result, expr);
                    return Ok(Some(Vec::new()));
                }
                if let Some(name) = self.name_of(result) {
                    let target_name = name.to_owned();
                    return Ok(Some(vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(target_name),
                        expr,
                    )]));
                }
            }
        }

        // Lower `UnboxedDirect` `&mut V` producers (`OccupiedIntoMut`, `OccupiedGetMut`,
        // `VacantInsert`) and edge-crossing aliases BEFORE the `skipped_values` early return so
        // `VacantInsert` ALWAYS inserts into `$emN` even when its returned `&mut V` is discarded.
        if let Some(&ScalarEntryRole::UnboxedMutRef(idx)) = self.scalar_entries.roles.get(&result) {
            if let Some(stmts) = self.try_unboxed_mut_ref_op_stmts(op, result, idx)? {
                return Ok(Some(stmts));
            }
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
        let as_tag = self.plan.tag_values.contains(&result);
        match self.scalar_entries.roles.get(&base).copied() {
            Some(ScalarEntryRole::Entry(idx)) => {
                let slot = self.scalar_entries.entries[idx];
                let state_id = jsast::id(ScalarEntrySlot::state_var(idx));
                let is_vacant = if slot.meta.tier1.is_some() {
                    jsast::binary(BinOp::Lt, state_id, jsast::num(0))
                } else {
                    jsast::binary(BinOp::StrictEq, state_id, jsast::undefined())
                };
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
            Some(ScalarEntryRole::Tier1IterOpt(idx)) => {
                let slot = self.scalar_entries.tier1_iters[idx];
                let hit_id = jsast::id(ScalarTier1IterSlot::hit_var(idx));
                let (some_lit, none_lit) = if as_tag {
                    let peeled = self.table.peeled(slot.opt_ty);
                    if let Some(repr) = self.table.enum_repr(peeled) {
                        if let Some((none_var, _, _)) = repr.niche_variants() {
                            if let Some(none_expr) = value::niche_none_expr(self.table, repr) {
                                let non_none = jsast::num(1);
                                return Some(if none_var.as_u32() == slot.none_variant {
                                    jsast::cond(hit_id, non_none, none_expr)
                                } else {
                                    jsast::cond(hit_id, none_expr, non_none)
                                });
                            }
                        }
                    }
                    (
                        value::variant_tag(
                            self.table,
                            self.interns,
                            slot.opt_ty,
                            slot.some_variant,
                        )?,
                        value::variant_tag(
                            self.table,
                            self.interns,
                            slot.opt_ty,
                            slot.none_variant,
                        )?,
                    )
                } else {
                    let discr_repr = self.table.int_repr(result_ty);
                    (
                        value::discriminant_literal_for(
                            self.table,
                            slot.opt_ty,
                            slot.some_variant,
                            Some(result_ty),
                            discr_repr,
                        ),
                        value::discriminant_literal_for(
                            self.table,
                            slot.opt_ty,
                            slot.none_variant,
                            Some(result_ty),
                            discr_repr,
                        ),
                    )
                };
                Some(jsast::cond(hit_id, some_lit, none_lit))
            }
            _ => None,
        }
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
            HashAuxOp::OccupiedGet => {
                let expr = if meta.tier1.is_some() {
                    tier1_val_ref_expr(map_id, state_id, meta)
                } else {
                    tier2_val_ref_expr(state_id, meta)
                };
                Ok(Some(Lowered::value(expr)))
            }
            HashAuxOp::OccupiedGetMut | HashAuxOp::OccupiedIntoMut => {
                if meta.val_layout.is_unboxed_direct() {
                    // Void-result call (`op.result == None`): no side effects, no wrapper alloc.
                    return Ok(Some(Lowered::Done(Vec::new())));
                }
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
                } else if meta.preserve_key || meta.val_layout == EntryValLayout::Direct {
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
                if meta.val_layout.is_unboxed_direct() {
                    let val_expr = self.expr_of(*val_arg)?;
                    let stmts = emit_unboxed_vacant_insert_stmts(idx, meta, val_expr);
                    return Ok(Some(Lowered::Done(stmts)));
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    use crate::item::ItemSummary;
    use crate::lower::semantic_ops::map::{
        Tier1KeyKind, Tier1Layout, Tier1ValKind, TypedArrayKind,
    };
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RBlockId, RTerm, SwitchCase};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody, ItemId,
        Signature,
    };
    use mires_object::jir::types::{
        AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth,
        JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
        SpecializedEnumRepr, StructMeta, TypeDescriptor, TypeKind, VariantDescriptor, VariantIdx,
        WireEnumRepr,
    };

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds full SSA loops for Keys, Values, NullNiche Option<&T>, and escaping-ref fail-closed cases with Node execution"
    )]
    fn tier1_iter_next_scalarizes_non_escaping_keys_and_values_and_fails_closed() {
        let mut interns = Interns::default();
        let nz4 = NonZeroU64::new(4).unwrap();
        let nz1 = NonZeroU64::new(1).unwrap();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_iter = interns.intern_str("Iter");
        let s_keys_next = interns.intern_str("t1_keys_next");
        let s_vals_next = interns.intern_str("t1_vals_next");

        let u32_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let ref_u32_ty = TypeId(3);
        let ref_bool_ty = TypeId(4);
        let iter_ty = TypeId(5);
        let mut_iter_ty = TypeId(6);
        let opt_ref_u32_ty = TypeId(7);
        let opt_ref_bool_ty = TypeId(8);
        let map_ty = TypeId(9);

        let mut u32_js = JsFacts::plain(u32_ty);
        u32_js.shape = JsShape::Int(mires_object::jir::types::IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: u32_js,
        });
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts::plain(bool_ty),
        });
        for (id, pt) in [(ref_u32_ty, u32_ty), (ref_bool_ty, bool_ty)] {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(PointerForm::Slot);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: pt,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, nz4),
                js,
            });
        }
        let mut iter_js = JsFacts::plain(iter_ty);
        iter_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: iter_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_iter,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: iter_js,
        });
        let mut mut_iter_js = JsFacts::plain(mut_iter_ty);
        mut_iter_js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(TypeDescriptor {
            id: mut_iter_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: iter_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: mut_iter_js,
        });
        for (opt_id, payload, hash) in [
            (opt_ref_u32_ty, ref_u32_ty, 20u64),
            (opt_ref_bool_ty, ref_bool_ty, 21u64),
        ] {
            let mut opt_js = JsFacts::plain(opt_id);
            opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            interns.intern_type(TypeDescriptor {
                id: opt_id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![payload],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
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
                                    key: FieldKey::Name(s_f0),
                                    ty: payload,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            boundary_kind: EnumBoundaryKind::Option,
                            ..EnumMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: opt_js,
            });
            interns.types.set_specialized_enum_repr(
                opt_id,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
        }

        let mut inline_ops = BTreeMap::new();
        inline_ops.insert(
            JsName::from("t1_keys_next"),
            MapInlineOp::Tier1IterNext(Tier1IterNextMeta {
                map_ty,
                family: HashIterFamily::MapKeys,
                layout: Tier1Layout {
                    key: Tier1KeyKind::U32,
                    val: Tier1ValKind::Typed(TypedArrayKind::U32),
                    key_is_bool: false,
                },
            }),
        );
        inline_ops.insert(
            JsName::from("t1_vals_next"),
            MapInlineOp::Tier1IterNext(Tier1IterNextMeta {
                map_ty,
                family: HashIterFamily::MapValues,
                layout: Tier1Layout {
                    key: Tier1KeyKind::U32,
                    val: Tier1ValKind::JsArray,
                    key_is_bool: false,
                },
            }),
        );

        let opts = crate::opts::Opts::default();
        let whole_plans = crate::lower::WholeProgramPlans {
            repr: crate::lower::CommittedReprBundle {
                map_inline_ops: Some(&inline_ops),
                ..crate::lower::CommittedReprBundle::default()
            },
            ..crate::lower::WholeProgramPlans::default()
        };
        let lower_fn = |name: &str,
                        arg_tys: Vec<TypeId>,
                        ret_ty: TypeId,
                        build: &dyn Fn(&mut FuncBuilder, OriginId)|
         -> String {
            let o = OriginId(0);
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: arg_tys.clone(),
                    result: ret_ty,
                    abi: AbiSignature {
                        parameters: arg_tys.len() as u16,
                        ..AbiSignature::default()
                    },
                },
            );
            build(&mut b, o);
            let verified = b
                .finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("test func must verify")
                .into_abi_rewritten_unchanged();
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let dummy = Body::Function(FnBody {
                item: verified.item,
                signature: verified.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &whole_plans,
                ascii: None,
            };
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("must lower")
                    .decl,
            )
        };

        // Positive 1: Non-escaping Keys::next -> Discriminant -> Field -> Deref.
        let js_next_key = lower_fn("next_key_or_zero", vec![mut_iter_ty], u32_ty, &|b, o| {
            let it = b.param(mut_iter_ty, o);
            let bb_some = b.block();
            let bb_none = b.block();
            let opt = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: s_keys_next,
                    },
                    args: vec![it],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                opt_ref_u32_ty,
                o,
            );
            let discr = b.op(FuncBuilder::ENTRY, OpKind::Discriminant(opt), u32_ty, o);
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase::bare(1, bb_some)],
                    default: BlockTarget::bare(bb_none),
                },
            );
            let kref = b.op(
                bb_some,
                OpKind::Field {
                    base: opt,
                    variant: Some(1),
                    field: 0,
                },
                ref_u32_ty,
                o,
            );
            let kval = b.op(bb_some, OpKind::Deref(kref), u32_ty, o);
            b.terminate(bb_some, RTerm::Return(Some(kval)));
            let z = b.op(
                bb_none,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                u32_ty,
                o,
            );
            b.terminate(bb_none, RTerm::Return(Some(z)));
        });

        // Positive 2: Non-escaping Values::next on bool (stored in JS Array as true/false).
        let js_next_bool_val =
            lower_fn("next_bool_or_true", vec![mut_iter_ty], bool_ty, &|b, o| {
                let it = b.param(mut_iter_ty, o);
                let bb_some = b.block();
                let bb_none = b.block();
                let opt = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 9,
                                    local_hash: 3,
                                },
                                instantiation: 0,
                            },
                            link_name: s_vals_next,
                        },
                        args: vec![it],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    opt_ref_bool_ty,
                    o,
                );
                let discr = b.op(FuncBuilder::ENTRY, OpKind::Discriminant(opt), u32_ty, o);
                b.terminate(
                    FuncBuilder::ENTRY,
                    RTerm::Switch {
                        scrut: discr,
                        scrut_ty: u32_ty,
                        cases: vec![SwitchCase::bare(1, bb_some)],
                        default: BlockTarget::bare(bb_none),
                    },
                );
                let vref = b.op(
                    bb_some,
                    OpKind::Field {
                        base: opt,
                        variant: Some(1),
                        field: 0,
                    },
                    ref_bool_ty,
                    o,
                );
                let vval = b.op(bb_some, OpKind::Deref(vref), bool_ty, o);
                b.terminate(bb_some, RTerm::Return(Some(vval)));
                let t = b.op(
                    bb_none,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    o,
                );
                b.terminate(bb_none, RTerm::Return(Some(t)));
            });

        // Negative: Escaping Option<&u32> returned directly must NOT scalarize.
        let js_escaping = lower_fn(
            "escaping_next",
            vec![mut_iter_ty],
            opt_ref_u32_ty,
            &|b, o| {
                let it = b.param(mut_iter_ty, o);
                let opt = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 9,
                                    local_hash: 2,
                                },
                                instantiation: 0,
                            },
                            link_name: s_keys_next,
                        },
                        args: vec![it],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    opt_ref_u32_ty,
                    o,
                );
                let _unused_block = RBlockId(0);
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(opt)));
            },
        );

        assert!(
            !js_next_key.contains("t1_keys_next")
                && !js_next_key.contains("$b")
                && js_next_key.contains("$t1h0")
                && js_next_key.contains(".n !== 0"),
            "non-escaping Tier-1 Keys::next must scalarize with zero call and zero {{$b,$o}} slot:\n{js_next_key}"
        );
        assert!(
            !js_next_bool_val.contains("t1_vals_next")
                && !js_next_bool_val.contains("$b")
                && js_next_bool_val.contains("$t1h0")
                && js_next_bool_val.contains(".v[")
                && !js_next_bool_val.contains(".v[$t3] !== 0"),
            "non-escaping Tier-1 bool Values::next must read JS booleans directly without !== 0:\n{js_next_bool_val}"
        );
        assert!(
            js_escaping.contains("t1_keys_next(") && !js_escaping.contains("$t1h0"),
            "escaping Option<&K> must fail closed to normal t1_keys_next call:\n{js_escaping}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             {js_next_key}\n{js_next_bool_val}\n\
             // Empty iterator over tombstone-filled table: n === 0 short-circuits without scanning c!\n\
             const trapC = new Proxy(new Uint8Array(64).fill(1), {{ get() {{ throw new Error('must not scan when n===0'); }} }});\n\
             const emptyIt = {{ m: {{ c: trapC, k: new Uint32Array(64), v: new Uint32Array(64) }}, i: 0, n: 0 }};\n\
             assert.strictEqual(next_key_or_zero(emptyIt), 0);\n\
             assert.strictEqual(emptyIt.i, 0);\n\
             // Populated table with tombstones + 0xFFFF_FFFF key:\n\
             const c = new Uint8Array([1, 0, 0x80, 1, 0xff, 0]);\n\
             const k = new Uint32Array([99, 88, 0xffffffff, 77, 42, 66]);\n\
             const v = [true, true, false, true, true, false];\n\
             const ki = {{ m: {{ c, k, v }}, i: 0, n: 2 }};\n\
             assert.strictEqual(next_key_or_zero(ki) >>> 0, 0xffffffff);\n\
             assert.strictEqual(ki.n, 1);\n\
             assert.strictEqual(next_key_or_zero(ki) >>> 0, 42);\n\
             assert.strictEqual(ki.n, 0);\n\
             assert.strictEqual(next_key_or_zero(ki), 0);\n\
             // Bool values: false must stay false (not coerced to true)!\n\
             const vi = {{ m: {{ c, k, v }}, i: 0, n: 2 }};\n\
             assert.strictEqual(next_bool_or_true(vi), false);\n\
             assert.strictEqual(next_bool_or_true(vi), true);\n\
             assert.strictEqual(next_bool_or_true(vi), true);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run tier1_iter_next scalarization test");
        assert!(
            out.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}\nscript:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
            script
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises discarded or_insert, *entry.or_insert(0) += 1 (including falsy 0 & AdaptiveStrMap promotion), OccupiedInsert/Remove, and fail-closed escaping/partial-phi cases in Node"
    )]
    fn unboxed_direct_entry_scalarizes_zero_alloc_and_fails_closed() {
        let mut interns = Interns::default();
        let nz4 = NonZeroU64::new(4).unwrap();
        let nz1 = NonZeroU64::new(1).unwrap();
        let s_occ = interns.intern_str("Occupied");
        let s_vac = interns.intern_str("Vacant");
        let s_f0 = interns.intern_str("_0");
        let s_map = interns.intern_str("HashMap");
        let s_occ_st = interns.intern_str("OccupiedEntry");
        let s_vac_st = interns.intern_str("VacantEntry");
        let s_entry_fn = interns.intern_str("hm_entry");
        let s_occ_into = interns.intern_str("occ_into_mut");
        let s_vac_ins = interns.intern_str("vac_insert");
        let s_occ_ins = interns.intern_str("occ_insert");
        let s_occ_rem = interns.intern_str("occ_remove");
        let s_ext = interns.intern_str("ext_sink");

        let unit_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let mut_u32_ty = TypeId(3);
        let map_ty = TypeId(4);
        let mut_map_ty = TypeId(5);
        let occ_ty = TypeId(6);
        let occ_ref_ty = TypeId(7);
        let vac_ty = TypeId(8);
        let entry_ty = TypeId(9);
        let str_ty = TypeId(10);
        let ref_str_ty = TypeId(11);

        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, nz1),
            js: JsFacts::plain(unit_ty),
        });
        let mut u32_js = JsFacts::plain(u32_ty);
        u32_js.shape = JsShape::Int(mires_object::jir::types::IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: u32_js,
        });
        let mut mut_u32_js = JsFacts::plain(mut_u32_ty);
        mut_u32_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(TypeDescriptor {
            id: mut_u32_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: mut_u32_js,
        });
        interns.intern_type(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, nz1),
            js: JsFacts::plain(str_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_str_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(ref_str_ty),
        });
        for (id, name, hash) in [
            (map_ty, s_map, 10u64),
            (occ_ty, s_occ_st, 11u64),
            (vac_ty, s_vac_st, 12u64),
        ] {
            let mut js = JsFacts::plain(id);
            js.is_indirect = true;
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::new(),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, nz4),
                js,
            });
        }
        for (id, pt) in [(mut_map_ty, map_ty), (occ_ref_ty, occ_ty)] {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(PointerForm::Thin);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: pt,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, nz4),
                js,
            });
        }
        let mut entry_js = JsFacts::plain(entry_ty);
        entry_js.is_indirect = true;
        entry_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: entry_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 13,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_occ,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: occ_ty,
                                offset: 0,
                            }]),
                        },
                        VariantDescriptor {
                            name: s_vac,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: vac_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: entry_js,
        });

        let mk_inline_ops = |adaptive_str: bool| -> BTreeMap<JsName, MapInlineOp> {
            let mut m = BTreeMap::new();
            m.insert(
                JsName::from("hm_entry"),
                MapInlineOp::Entry(MapEntryMeta {
                    map_ty,
                    occ_variant: 0,
                    vac_variant: 1,
                    key_is_indirect: false,
                    val_layout: EntryValLayout::UnboxedDirect,
                    preserve_key: false,
                    key_encoding: EntryKeyEncoding::Direct { is_bool: false },
                    tier1: None,
                    adaptive_str,
                }),
            );
            m.insert(
                JsName::from("occ_into_mut"),
                MapInlineOp::EntryAux {
                    map_ty,
                    op: HashAuxOp::OccupiedIntoMut,
                },
            );
            m.insert(
                JsName::from("vac_insert"),
                MapInlineOp::EntryAux {
                    map_ty,
                    op: HashAuxOp::VacantInsert,
                },
            );
            m.insert(
                JsName::from("occ_insert"),
                MapInlineOp::EntryAux {
                    map_ty,
                    op: HashAuxOp::OccupiedInsert,
                },
            );
            m.insert(
                JsName::from("occ_remove"),
                MapInlineOp::EntryAux {
                    map_ty,
                    op: HashAuxOp::OccupiedRemove,
                },
            );
            m
        };

        let opts = crate::opts::Opts::default();
        let item_of = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };
        let lower_case = |name: &str,
                          adaptive_str: bool,
                          arg_tys: Vec<TypeId>,
                          ret_ty: TypeId,
                          build: &dyn Fn(&mut FuncBuilder, OriginId)|
         -> String {
            let inline_ops = mk_inline_ops(adaptive_str);
            let whole_plans = crate::lower::WholeProgramPlans {
                repr: crate::lower::CommittedReprBundle {
                    map_inline_ops: Some(&inline_ops),
                    ..crate::lower::CommittedReprBundle::default()
                },
                ..crate::lower::WholeProgramPlans::default()
            };
            let o = OriginId(0);
            let mut b = FuncBuilder::new(
                item_of(1),
                Signature {
                    arguments: arg_tys.clone(),
                    result: ret_ty,
                    abi: AbiSignature {
                        parameters: arg_tys.len() as u16,
                        ..AbiSignature::default()
                    },
                },
            );
            build(&mut b, o);
            let verified = b
                .finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("test func must verify")
                .into_abi_rewritten_unchanged();
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let dummy = Body::Function(FnBody {
                item: verified.item,
                signature: verified.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &whole_plans,
                ascii: None,
            };
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("must lower")
                    .decl,
            )
        };

        // 1. Discarded `map.entry(k).or_insert(v);` (both JsMap and AdaptiveStrMap).
        let build_or_insert_discard = |b: &mut FuncBuilder, o: OriginId| {
            let m = b.param(mut_map_ty, o);
            let k = b.param(ref_str_ty, o);
            let v = b.param(u32_ty, o);
            let bb_occ = b.block();
            let bb_vac = b.block();
            let bb_join = b.block();
            let e = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(2),
                        link_name: s_entry_fn,
                    },
                    args: vec![m, k],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                entry_ty,
                o,
            );
            let d = b.op(FuncBuilder::ENTRY, OpKind::Discriminant(e), u32_ty, o);
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: d,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase::bare(0, bb_occ)],
                    default: BlockTarget::bare(bb_vac),
                },
            );
            let occ = b.op(
                bb_occ,
                OpKind::Field {
                    base: e,
                    variant: Some(0),
                    field: 0,
                },
                occ_ty,
                o,
            );
            let _r1 = b.op(
                bb_occ,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(3),
                        link_name: s_occ_into,
                    },
                    args: vec![occ],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                mut_u32_ty,
                o,
            );
            b.terminate(bb_occ, RTerm::Goto(BlockTarget::bare(bb_join)));
            let vac = b.op(
                bb_vac,
                OpKind::Field {
                    base: e,
                    variant: Some(1),
                    field: 0,
                },
                vac_ty,
                o,
            );
            let _r2 = b.op(
                bb_vac,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(4),
                        link_name: s_vac_ins,
                    },
                    args: vec![vac, v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                mut_u32_ty,
                o,
            );
            b.terminate(bb_vac, RTerm::Goto(BlockTarget::bare(bb_join)));
            b.terminate(bb_join, RTerm::Return(None));
        };

        // 2. Merged phi `*map.entry(k).or_insert(0) += 1` (tests OccupiedIntoMut + VacantInsert
        //    merged into join block param `r: &mut u32`, followed by Deref + Add + StoreThrough).
        let build_inc_entry = |b: &mut FuncBuilder, o: OriginId| {
            let m = b.param(mut_map_ty, o);
            let k = b.param(ref_str_ty, o);
            let bb_occ = b.block();
            let bb_vac = b.block();
            let bb_join = b.block();
            let r_phi = b.block_param(bb_join, mut_u32_ty, o);
            let e = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(2),
                        link_name: s_entry_fn,
                    },
                    args: vec![m, k],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                entry_ty,
                o,
            );
            let d = b.op(FuncBuilder::ENTRY, OpKind::Discriminant(e), u32_ty, o);
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: d,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase::bare(0, bb_occ)],
                    default: BlockTarget::bare(bb_vac),
                },
            );
            let occ = b.op(
                bb_occ,
                OpKind::Field {
                    base: e,
                    variant: Some(0),
                    field: 0,
                },
                occ_ty,
                o,
            );
            let r1 = b.op(
                bb_occ,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(3),
                        link_name: s_occ_into,
                    },
                    args: vec![occ],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                mut_u32_ty,
                o,
            );
            b.terminate(bb_occ, RTerm::Goto(BlockTarget::new(bb_join, vec![r1])));
            let vac = b.op(
                bb_vac,
                OpKind::Field {
                    base: e,
                    variant: Some(1),
                    field: 0,
                },
                vac_ty,
                o,
            );
            let zero = b.op(
                bb_vac,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                u32_ty,
                o,
            );
            let r2 = b.op(
                bb_vac,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(4),
                        link_name: s_vac_ins,
                    },
                    args: vec![vac, zero],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                mut_u32_ty,
                o,
            );
            b.terminate(bb_vac, RTerm::Goto(BlockTarget::new(bb_join, vec![r2])));
            let cur = b.op(bb_join, OpKind::Deref(r_phi), u32_ty, o);
            let one = b.op(
                bb_join,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                u32_ty,
                o,
            );
            let next = b.op(
                bb_join,
                OpKind::Binary {
                    op: mires_object::jir::semantic::BinaryOp::Add,
                    l: cur,
                    r: one,
                    ty: u32_ty,
                },
                u32_ty,
                o,
            );
            b.effect(
                bb_join,
                OpKind::StoreThrough {
                    ptr: r_phi,
                    v: next,
                },
                o,
            );
            b.terminate(bb_join, RTerm::Return(Some(next)));
        };

        // 3. OccupiedInsert / OccupiedRemove on UnboxedDirect.
        let build_replace_or_remove = |b: &mut FuncBuilder, o: OriginId| {
            let m = b.param(mut_map_ty, o);
            let k = b.param(ref_str_ty, o);
            let v = b.param(u32_ty, o);
            let bb_occ = b.block();
            let bb_vac = b.block();
            let e = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(2),
                        link_name: s_entry_fn,
                    },
                    args: vec![m, k],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                entry_ty,
                o,
            );
            let d = b.op(FuncBuilder::ENTRY, OpKind::Discriminant(e), u32_ty, o);
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: d,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase::bare(0, bb_occ)],
                    default: BlockTarget::bare(bb_vac),
                },
            );
            let occ = b.op(
                bb_occ,
                OpKind::Field {
                    base: e,
                    variant: Some(0),
                    field: 0,
                },
                occ_ty,
                o,
            );
            let occ_ref = b.op(
                bb_occ,
                OpKind::BorrowView {
                    root: Root::Value(occ),
                    path: Vec::new(),
                    mutable: true,
                },
                occ_ref_ty,
                o,
            );
            let old = b.op(
                bb_occ,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(5),
                        link_name: s_occ_ins,
                    },
                    args: vec![occ_ref, v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                u32_ty,
                o,
            );
            let _rem = b.op(
                bb_occ,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(6),
                        link_name: s_occ_rem,
                    },
                    args: vec![occ],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                u32_ty,
                o,
            );
            b.terminate(bb_occ, RTerm::Return(Some(old)));
            let z = b.op(
                bb_vac,
                OpKind::Const(ConstTree::Scalar {
                    bits: 999,
                    width: IntWidth::W32,
                }),
                u32_ty,
                o,
            );
            b.terminate(bb_vac, RTerm::Return(Some(z)));
        };

        // 4. Negative (fail closed): escaping `&mut u32` passed to opaque call `ext_sink(r)` must
        //    NOT scalarize `hm_entry`.
        let build_escaping = |b: &mut FuncBuilder, o: OriginId| {
            let m = b.param(mut_map_ty, o);
            let k = b.param(ref_str_ty, o);
            let v = b.param(u32_ty, o);
            let bb_occ = b.block();
            let bb_vac = b.block();
            let e = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(2),
                        link_name: s_entry_fn,
                    },
                    args: vec![m, k],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                entry_ty,
                o,
            );
            let d = b.op(FuncBuilder::ENTRY, OpKind::Discriminant(e), u32_ty, o);
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: d,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase::bare(0, bb_occ)],
                    default: BlockTarget::bare(bb_vac),
                },
            );
            let occ = b.op(
                bb_occ,
                OpKind::Field {
                    base: e,
                    variant: Some(0),
                    field: 0,
                },
                occ_ty,
                o,
            );
            let r1 = b.op(
                bb_occ,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(3),
                        link_name: s_occ_into,
                    },
                    args: vec![occ],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                mut_u32_ty,
                o,
            );
            b.effect(
                bb_occ,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(7),
                        link_name: s_ext,
                    },
                    args: vec![r1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                o,
            );
            b.terminate(bb_occ, RTerm::Return(None));
            let vac = b.op(
                bb_vac,
                OpKind::Field {
                    base: e,
                    variant: Some(1),
                    field: 0,
                },
                vac_ty,
                o,
            );
            let _r2 = b.op(
                bb_vac,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(4),
                        link_name: s_vac_ins,
                    },
                    args: vec![vac, v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                mut_u32_ty,
                o,
            );
            b.terminate(bb_vac, RTerm::Return(None));
        };

        // 5. Negative (fail closed): phi merging `OccupiedIntoMut` with an external `&mut u32`
        //    parameter must NOT scalarize.
        let build_partial_phi = |b: &mut FuncBuilder, o: OriginId| {
            let m = b.param(mut_map_ty, o);
            let k = b.param(ref_str_ty, o);
            let ext_ref = b.param(mut_u32_ty, o);
            let bb_occ = b.block();
            let bb_vac = b.block();
            let bb_join = b.block();
            let r_phi = b.block_param(bb_join, mut_u32_ty, o);
            let e = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(2),
                        link_name: s_entry_fn,
                    },
                    args: vec![m, k],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                entry_ty,
                o,
            );
            let d = b.op(FuncBuilder::ENTRY, OpKind::Discriminant(e), u32_ty, o);
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: d,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase::bare(0, bb_occ)],
                    default: BlockTarget::bare(bb_vac),
                },
            );
            let occ = b.op(
                bb_occ,
                OpKind::Field {
                    base: e,
                    variant: Some(0),
                    field: 0,
                },
                occ_ty,
                o,
            );
            let r1 = b.op(
                bb_occ,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(3),
                        link_name: s_occ_into,
                    },
                    args: vec![occ],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                mut_u32_ty,
                o,
            );
            b.terminate(bb_occ, RTerm::Goto(BlockTarget::new(bb_join, vec![r1])));
            b.terminate(
                bb_vac,
                RTerm::Goto(BlockTarget::new(bb_join, vec![ext_ref])),
            );
            let cur = b.op(bb_join, OpKind::Deref(r_phi), u32_ty, o);
            b.terminate(bb_join, RTerm::Return(Some(cur)));
        };

        let js_disc_map = lower_case(
            "or_ins_map",
            false,
            vec![mut_map_ty, ref_str_ty, u32_ty],
            unit_ty,
            &build_or_insert_discard,
        );
        let js_disc_adap = lower_case(
            "or_ins_adap",
            true,
            vec![mut_map_ty, ref_str_ty, u32_ty],
            unit_ty,
            &build_or_insert_discard,
        );
        let js_inc_map = lower_case(
            "inc_map",
            false,
            vec![mut_map_ty, ref_str_ty],
            u32_ty,
            &build_inc_entry,
        );
        let js_inc_adap = lower_case(
            "inc_adap",
            true,
            vec![mut_map_ty, ref_str_ty],
            u32_ty,
            &build_inc_entry,
        );
        let js_rep_map = lower_case(
            "rep_rem_map",
            false,
            vec![mut_map_ty, ref_str_ty, u32_ty],
            u32_ty,
            &build_replace_or_remove,
        );
        let js_escaping = lower_case(
            "esc_entry",
            false,
            vec![mut_map_ty, ref_str_ty, u32_ty],
            unit_ty,
            &build_escaping,
        );
        let js_partial = lower_case(
            "partial_phi_entry",
            false,
            vec![mut_map_ty, ref_str_ty, mut_u32_ty],
            u32_ty,
            &build_partial_phi,
        );

        for (label, js) in [
            ("or_ins_map", &js_disc_map),
            ("or_ins_adap", &js_disc_adap),
            ("inc_map", &js_inc_map),
            ("inc_adap", &js_inc_adap),
            ("rep_rem_map", &js_rep_map),
        ] {
            assert!(
                !js.contains("hm_entry(")
                    && !js.contains("vac_insert(")
                    && !js.contains("occ_into_mut(")
                    && !js.contains("defineProperty")
                    && js.contains("$es0"),
                "{label} must scalarize with zero hm_entry/vac_insert/defineProperty:\n{js}"
            );
        }
        assert!(
            js_escaping.contains("hm_entry(") && !js_escaping.contains("$es0"),
            "escaping &mut V must fail closed:\n{js_escaping}"
        );
        assert!(
            js_partial.contains("hm_entry(") && !js_partial.contains("$es0"),
            "partial phi merging external &mut V must fail closed:\n{js_partial}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             {js_disc_map}\n{js_disc_adap}\n{js_inc_map}\n{js_inc_adap}\n{js_rep_map}\n\
             // 1. JsMap discarded or_insert: falsy 0 MUST count as Occupied (not overwritten!).\n\
             const m = new Map();\n\
             or_ins_map(m, 'a', 0);\n\
             assert.strictEqual(m.get('a'), 0);\n\
             or_ins_map(m, 'a', 99);\n\
             assert.strictEqual(m.get('a'), 0, 'falsy 0 must remain occupied');\n\
             // 2. JsMap *entry.or_insert(0) += 1.\n\
             assert.strictEqual(inc_map(m, 'cnt'), 1);\n\
             assert.strictEqual(inc_map(m, 'cnt'), 2);\n\
             assert.strictEqual(m.get('cnt'), 2);\n\
             assert.strictEqual(inc_map(m, 'a'), 1);\n\
             assert.strictEqual(m.get('a'), 1);\n\
             // 3. OccupiedInsert + OccupiedRemove on UnboxedDirect.\n\
             assert.strictEqual(rep_rem_map(m, 'cnt', 77), 2);\n\
             assert.strictEqual(m.has('cnt'), false);\n\
             assert.strictEqual(rep_rem_map(m, 'missing', 77), 999);\n\
             // 4. AdaptiveStrMap across 40 keys (triggers promotion to Object.create(null) at 32) + __proto__!\n\
             const am = {{ m: new Map(), d: null, size: 0 }};\n\
             or_ins_adap(am, '__proto__', 0);\n\
             or_ins_adap(am, '__proto__', 55);\n\
             assert.strictEqual(am.m.get('__proto__'), 0);\n\
             for (let i = 0; i < 40; i++) {{\n\
               assert.strictEqual(inc_adap(am, 'k' + i), 1);\n\
               assert.strictEqual(inc_adap(am, 'k' + i), 2);\n\
             }}\n\
             assert.notStrictEqual(am.d, null, 'AdaptiveStrMap must have promoted at size >= 32');\n\
             assert.strictEqual(am.size, 41);\n\
             assert.strictEqual(am.d['__proto__'], 0);\n\
             assert.strictEqual(inc_adap(am, '__proto__'), 1);\n\
             assert.strictEqual(am.d['__proto__'], 1);\n\
             assert.strictEqual(am.d['k39'], 2);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run unboxed_direct_entry test");
        assert!(
            out.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}\nscript:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
            script
        );
    }
}
