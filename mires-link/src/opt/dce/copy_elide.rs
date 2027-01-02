//! Copy/clone elision, `PtrMetadata` CSE, single-store cell forwarding, and `ref -> raw -> ref`
//! round-trip elimination.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::bitset::BitSet;
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;

use crate::jir::repr::{
    Carrier, CellId, DefSite, Defs, Dominators, Func, FuncMut, NativeMapAction, Op, OpKind, OpLoc,
    Proj, RBlockId, RTerm, Root, ValueDef, ValueId,
};
use crate::jir::semantic::{CallSemantic, CastKind, ConstTree, DropGlue, TypeId, UnaryOp};
use crate::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, FieldIdx, FloatWidth, IntWidth, PinnedBoundary,
    RepresentationCandidate, TypeKind,
};
use crate::jir::TypeTable;

use super::super::cfg::Cfg;
use super::super::copy_elide::{
    elide_same_block_fresh_and_readonly_copies_with_cache_and_interns, single_exec_per_origin,
    FreshOwnedTypeCache,
};
use super::{
    is_direct_non_cloned, peeled_desc, ptr_info_fast, reset_index_vec, substitute, CfgCache,
    DceScratch,
};

#[cfg(test)]
pub(super) fn elide_redundant_copies(
    func: &mut Func,
    table: &TypeTable,
    cfg: &mut CfgCache,
    fresh_types: &mut FreshOwnedTypeCache,
) -> bool {
    let mut scratch = DceScratch::default();
    let (changed, _) = FuncMut::track(func, |fm| {
        elide_redundant_copies_with(fm, table, None, cfg, &mut scratch, fresh_types)
    });
    changed
}

/// Rewrites redundant single-use same-block `OpKind::Copy(v1)` into `OpKind::Move(v1)` when `v1`
/// is a provably fresh, uniquely-owned value, and forwards read-only / copy-only `Copy(src)` uses
/// across barrier-free dominated CFG paths.
///
/// Runs a linear, allocation-free pre-filter over `DceScratch` before invoking the full
/// dominator + def-use copy-elision pass so functions whose cloning `Copy` ops can neither turn
/// into `Move` nor forward read-only uses return immediately without building `Cfg`.
pub(super) fn elide_redundant_copies_with(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &mut CfgCache,
    scratch: &mut DceScratch,
    fresh_types: &mut FreshOwnedTypeCache,
) -> bool {
    const FLAG_MAY_FRESH: u8 = 1 << 0;
    const FLAG_SEEN_MOVE: u8 = 1 << 1;
    const FLAG_BAD_COPY_RES: u8 = 1 << 2;
    const FLAG_NON_NARROW_USE: u8 = 1 << 3;

    let n_values = func.values.len();
    reset_index_vec(&mut scratch.val_uses, n_values, 0);
    reset_index_vec(&mut scratch.val_flags, n_values, 0);

    let uses = &mut scratch.val_uses;
    let flags = &mut scratch.val_flags;
    let mut clone_copies: Vec<(ValueId, ValueId)> = Vec::new();
    let mut non_clone_tys = [TypeId(0); 8];
    let mut non_clone_len = 0usize;

    for block in &func.blocks {
        for &p in &block.params {
            if func.values[p].carrier == Carrier::Baseline {
                flags[p] |= FLAG_MAY_FRESH;
            }
        }
        for op in &block.plain_ops {
            if let Some(res) = op.result {
                let res_def = func.values[res];
                if res_def.carrier == Carrier::Baseline {
                    match &op.kind {
                        OpKind::Copy(src) => {
                            flags[res] |= FLAG_MAY_FRESH;
                            let src_def = func.values[*src];
                            if src_def.carrier == Carrier::Baseline
                                && src_def.ty == res_def.ty
                                && !non_clone_tys[..non_clone_len].contains(&res_def.ty)
                            {
                                if table.needs_clone(res_def.ty) {
                                    clone_copies.push((res, *src));
                                } else if non_clone_len < non_clone_tys.len() {
                                    non_clone_tys[non_clone_len] = res_def.ty;
                                    non_clone_len += 1;
                                }
                            }
                        }
                        OpKind::Move(_)
                        | OpKind::Cast {
                            kind: CastKind::Transmute,
                            ..
                        }
                        | OpKind::Field { .. }
                        | OpKind::Deref(_)
                        | OpKind::CellLoad(_)
                        | OpKind::Repeat { .. }
                        | OpKind::Aggregate {
                            active_field: None, ..
                        }
                        | OpKind::Call { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_) => {
                            flags[res] |= FLAG_MAY_FRESH;
                        }
                        _ => {}
                    }
                }
            }
            match &op.kind {
                OpKind::Discriminant(v) | OpKind::Copy(v) => {
                    uses[*v] = uses[*v].saturating_add(1);
                    flags[*v] |= FLAG_NON_NARROW_USE;
                }
                OpKind::Field {
                    base: v, variant, ..
                } => {
                    uses[*v] = uses[*v].saturating_add(1);
                    if variant.is_some() {
                        flags[*v] |= FLAG_NON_NARROW_USE;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable: false,
                } => {
                    uses[*v] = uses[*v].saturating_add(1);
                    if !matches!(path.first(), Some(Proj::Field { .. })) {
                        flags[*v] |= FLAG_NON_NARROW_USE;
                    }
                    for step in path {
                        if let Proj::Index(i) = step {
                            uses[*i] = uses[*i].saturating_add(1);
                            flags[*i] |= FLAG_BAD_COPY_RES;
                        }
                    }
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue: DropGlue::None,
                } => {
                    uses[*v] = uses[*v].saturating_add(1);
                    for step in path {
                        if let Proj::Index(i) = step {
                            uses[*i] = uses[*i].saturating_add(1);
                            flags[*i] |= FLAG_BAD_COPY_RES;
                        }
                    }
                }
                OpKind::Move(v) => {
                    uses[*v] = uses[*v].saturating_add(1);
                    if (flags[*v] & FLAG_SEEN_MOVE) != 0 {
                        flags[*v] |= FLAG_BAD_COPY_RES;
                    } else {
                        flags[*v] |= FLAG_SEEN_MOVE;
                    }
                }
                kind => {
                    kind.for_each_use(|v| {
                        uses[v] = uses[v].saturating_add(1);
                        flags[v] |= FLAG_BAD_COPY_RES;
                    });
                }
            }
        }
        if let Some(invoke_op) = block.invoke_op() {
            if let Some(res) = invoke_op.result {
                if func.values[res].carrier == Carrier::Baseline
                    && matches!(
                        invoke_op.kind,
                        OpKind::Call { .. } | OpKind::NativeVec(_) | OpKind::SoaVec(_)
                    )
                {
                    flags[res] |= FLAG_MAY_FRESH;
                }
            }
            invoke_op.kind.for_each_use(|v| {
                uses[v] = uses[v].saturating_add(1);
                flags[v] |= FLAG_BAD_COPY_RES;
            });
        }
        match &block.term {
            RTerm::Goto(target) => {
                for &v in &target.args {
                    uses[v] = uses[v].saturating_add(1);
                    flags[v] |= FLAG_NON_NARROW_USE;
                }
            }
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                uses[*scrut] = uses[*scrut].saturating_add(1);
                flags[*scrut] |= FLAG_BAD_COPY_RES;
                for case in cases {
                    for &v in &case.target.args {
                        uses[v] = uses[v].saturating_add(1);
                        flags[v] |= FLAG_NON_NARROW_USE;
                    }
                }
                for &v in &default.args {
                    uses[v] = uses[v].saturating_add(1);
                    flags[v] |= FLAG_NON_NARROW_USE;
                }
            }
            term => {
                term.for_each_use(|v| {
                    uses[v] = uses[v].saturating_add(1);
                    flags[v] |= FLAG_BAD_COPY_RES;
                });
            }
        }
    }

    let any_candidate = clone_copies.iter().any(|&(res, src)| {
        (flags[src] & FLAG_MAY_FRESH) != 0
            || (uses[res] > 0 && (flags[res] & FLAG_BAD_COPY_RES) == 0)
    });
    if !any_candidate {
        return false;
    }

    let any_single_use_src = clone_copies.iter().any(|&(_, src)| uses[src] == 1);
    let any_narrow_cand = clone_copies.iter().any(|&(res, _)| {
        uses[res] > 0
            && (flags[res] & (FLAG_BAD_COPY_RES | FLAG_SEEN_MOVE | FLAG_NON_NARROW_USE)) == 0
            && is_narrowable_struct_or_tuple(table, func.values[res].ty)
    });

    let mut changed = elide_same_block_fresh_and_readonly_copies_with_cache_and_interns(
        func,
        table,
        interns,
        cfg,
        fresh_types,
    );
    if changed || any_single_use_src {
        changed |= elide_cross_block_fresh_copies(func, table, cfg, fresh_types);
    }
    if changed || any_narrow_cand {
        changed |= narrow_field_only_struct_copies(func, table, cfg);
    }
    changed
}

fn is_fresh_owned_value_ty(
    table: &TypeTable,
    fresh_types: &mut FreshOwnedTypeCache,
    ty: TypeId,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    if fresh_types.is_fresh_owned_call_result_ty(table, ty) {
        return true;
    }
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if !desc.layout.is_sized()
        || desc.boundary() != PinnedBoundary::None
        || desc.js.crosses_transparent_union
    {
        return false;
    }
    if desc.layout.is_zst() {
        return true;
    }
    // Canonical global `Vec<T, Global>` and `String` are uniquely owned containers (never `Copy`);
    // their `{ buf, len }` / `{ s, cap }` JS wrappers are never aliased across by-value returns.
    if matches!(
        desc.candidate(),
        RepresentationCandidate::Vec | RepresentationCandidate::String
    ) && desc.allocator() == AllocatorIdentity::Global
    {
        return true;
    }
    if let Some(inner) = desc.js.transparent {
        if desc.js.needs_clone {
            return false;
        }
        return is_fresh_owned_value_ty(table, fresh_types, inner.ty, depth - 1);
    }
    match &desc.kind {
        TypeKind::Tuple(elems) => elems
            .iter()
            .all(|&e| is_fresh_owned_value_ty(table, fresh_types, e, depth - 1)),
        TypeKind::Array { element, .. } => {
            is_fresh_owned_value_ty(table, fresh_types, *element, depth - 1)
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields
            .iter()
            .all(|f| is_fresh_owned_value_ty(table, fresh_types, f.ty, depth - 1)),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if desc.boundary_kind() == BoundaryKind::Option
            || desc.boundary_kind() == BoundaryKind::Result =>
        {
            variants.iter().all(|v| {
                v.fields
                    .iter()
                    .all(|f| is_fresh_owned_value_ty(table, fresh_types, f.ty, depth - 1))
            })
        }
        _ => false,
    }
}

fn is_fresh_owned_call(callee: &crate::jir::repr::RCallee, semantic: &CallSemantic) -> bool {
    matches!(
        callee,
        crate::jir::repr::RCallee::Direct { .. }
            | crate::jir::repr::RCallee::Indirect { .. }
            | crate::jir::repr::RCallee::Virtual { .. }
    ) && matches!(semantic, CallSemantic::Ordinary | CallSemantic::Standard(_))
}

fn contains_owned_container(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if matches!(
        desc.candidate(),
        RepresentationCandidate::Vec | RepresentationCandidate::String
    ) && desc.allocator() == AllocatorIdentity::Global
    {
        return true;
    }
    if let Some(inner) = desc.js.transparent {
        return contains_owned_container(table, inner.ty, depth - 1);
    }
    match &desc.kind {
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&e| contains_owned_container(table, e, depth - 1)),
        TypeKind::Array { element, .. } => contains_owned_container(table, *element, depth - 1),
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields
            .iter()
            .any(|f| contains_owned_container(table, f.ty, depth - 1)),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if desc.boundary_kind() == BoundaryKind::Option
            || desc.boundary_kind() == BoundaryKind::Result =>
        {
            variants.iter().any(|v| {
                v.fields
                    .iter()
                    .any(|f| contains_owned_container(table, f.ty, depth - 1))
            })
        }
        _ => false,
    }
}

struct CrossBlockCopyUses {
    total_uses: IndexVec<ValueId, usize>,
    bad_field_base: BitSet<ValueId>,
}

fn collect_cross_block_copy_uses(func: &Func, table: &TypeTable) -> Option<CrossBlockCopyUses> {
    // Fast O(ops) pre-check before counting uses or building `Cfg`: a rewrite can only fire on a
    // cloning `Copy` when the function either produces a `NativeMap` value or copies a type
    // containing an owned container (`Vec`/`String`).
    let mut has_native_map_producer = false;
    let mut any_clone_copy = false;
    let mut any_container_clone_copy = false;
    for b in &func.blocks {
        for op in &b.plain_ops {
            let Some(res) = op.result else { continue };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline {
                continue;
            }
            match &op.kind {
                OpKind::NativeMap(m)
                    if matches!(
                        m.action,
                        NativeMapAction::New
                            | NativeMapAction::WithCapacity { .. }
                            | NativeMapAction::Insert { .. }
                            | NativeMapAction::Remove { .. }
                    ) =>
                {
                    has_native_map_producer = true;
                }
                OpKind::Copy(src) => {
                    let src_def = func.values[*src];
                    if src_def.carrier == Carrier::Baseline
                        && src_def.ty == res_def.ty
                        && table.needs_clone(res_def.ty)
                    {
                        any_clone_copy = true;
                        if !any_container_clone_copy
                            && contains_owned_container(table, res_def.ty, 8)
                        {
                            any_container_clone_copy = true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if !any_clone_copy || (!has_native_map_producer && !any_container_clone_copy) {
        return None;
    }

    let n_values = func.values.len();
    let mut total_uses: IndexVec<ValueId, usize> = IndexVec::from_elem(0, n_values);
    let mut bad_field_base: BitSet<ValueId> = BitSet::with_capacity(n_values);
    let mut first_field: IndexVec<ValueId, Option<(Option<u32>, u32)>> =
        IndexVec::from_elem(None, n_values);
    let mut extra_fields: BTreeMap<ValueId, BTreeSet<(Option<u32>, u32)>> = BTreeMap::new();
    let mut copy_srcs: Vec<(ValueId, TypeId)> = Vec::new();

    for block in &func.blocks {
        for op in &block.plain_ops {
            if let (Some(res), OpKind::Copy(src)) = (op.result, &op.kind) {
                let res_def = func.values[res];
                let src_def = func.values[*src];
                if res_def.carrier == Carrier::Baseline
                    && src_def.carrier == Carrier::Baseline
                    && src_def.ty == res_def.ty
                    && table.needs_clone(res_def.ty)
                {
                    copy_srcs.push((*src, res_def.ty));
                }
            }
            match &op.kind {
                OpKind::Discriminant(v) => {
                    total_uses[*v] += 1;
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue: DropGlue::None,
                } => {
                    total_uses[*v] += 1;
                    for step in path {
                        if let Proj::Index(i) = step {
                            total_uses[*i] += 1;
                            bad_field_base.insert(*i);
                        }
                    }
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    total_uses[*base] += 1;
                    if !bad_field_base.contains(*base) {
                        let key = (*variant, *field);
                        match first_field[*base] {
                            None => first_field[*base] = Some(key),
                            Some(prev) if prev == key => {
                                bad_field_base.insert(*base);
                            }
                            Some(_) => {
                                if !extra_fields.entry(*base).or_default().insert(key) {
                                    bad_field_base.insert(*base);
                                }
                            }
                        }
                    }
                }
                kind => {
                    kind.for_each_use(|v| {
                        total_uses[v] += 1;
                        bad_field_base.insert(v);
                    });
                }
            }
        }
        if let Some(inv) = block.invoke_op() {
            inv.kind.for_each_use(|v| {
                total_uses[v] += 1;
                bad_field_base.insert(v);
            });
        }
        block.term.for_each_use(|v| {
            total_uses[v] += 1;
            bad_field_base.insert(v);
        });
    }

    let has_single_use_candidate = copy_srcs.iter().any(|&(src, ty)| {
        total_uses[src] == 1 && (has_native_map_producer || contains_owned_container(table, ty, 8))
    });
    has_single_use_candidate.then_some(CrossBlockCopyUses {
        total_uses,
        bad_field_base,
    })
}

/// Elides cross-block single-use `OpKind::Copy(src)` -> `OpKind::Move(src)` for uniquely-owned
/// values (including canonical global `Vec`/`String` returns and disjoint fields of freshly owned
/// structs/options such as `NativeMap::Remove` payloads), when `src` has a single use and the copy
/// block is not in any CFG cycle excluding `src`'s root definition block.
fn elide_cross_block_fresh_copies(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &mut CfgCache,
    fresh_types: &mut FreshOwnedTypeCache,
) -> bool {
    let Some(CrossBlockCopyUses {
        total_uses,
        bad_field_base,
    }) = collect_cross_block_copy_uses(func.as_func(), table)
    else {
        return false;
    };
    let n_values = func.values.len();
    let n_blocks = func.blocks.len();

    let rewrites = {
        let f = func.as_func();
        let cfg_ref = cfg.get(f);
        let mut incoming_edges: IndexVec<RBlockId, Vec<(RBlockId, &[ValueId])>> =
            IndexVec::from_elem(Vec::new(), n_blocks);
        for &bb in &cfg_ref.doms.rpo {
            for (target, args) in f.blocks[bb].term.edges() {
                if !args.is_empty() {
                    incoming_edges[target].push((bb, args));
                }
            }
        }

        let mut fresh: BitSet<ValueId> = BitSet::with_capacity(n_values);
        let mut from_native_map: BitSet<ValueId> = BitSet::with_capacity(n_values);
        // Root block where the uniquely-owned JS value was created (tracked through `Move`/`Field`).
        let mut root_block: IndexVec<ValueId, Option<RBlockId>> =
            IndexVec::from_elem(None, n_values);

        // Seed private-continuation `Invoke` call results (matching `opt/copy_elide.rs`).
        for (b_id, block) in f.blocks.iter_enumerated() {
            if let RTerm::Invoke { op, normal, unwind } = &block.term {
                let n_blk = normal.block;
                let u_blk = unwind.block;
                if n_blk.0 != 0
                    && n_blk != b_id
                    && n_blk != u_blk
                    && cfg_ref.doms.preds.get(n_blk).map(Vec::as_slice) == Some(&[b_id])
                {
                    if let Some(res) = op.result {
                        let res_def = f.values[res];
                        if res_def.carrier == Carrier::Baseline
                            && (matches!(
                                &op.kind,
                                OpKind::Call { callee, semantic, .. }
                                    if is_fresh_owned_call(callee, semantic)
                            ) || matches!(
                                &op.kind,
                                OpKind::NativeVec(nv)
                                    if !matches!(
                                        nv.action,
                                        mires_jir_ssa::repr::NativeVecAction::FromRawParts { .. }
                                    )
                            ) || matches!(&op.kind, OpKind::SoaVec(_)))
                            && is_fresh_owned_value_ty(table, fresh_types, res_def.ty, 8)
                        {
                            fresh.insert(res);
                            root_block[res] = Some(n_blk);
                        }
                    }
                }
            }
        }

        let mut rewrites: Vec<(RBlockId, usize, ValueId)> = Vec::new();
        for &bb in &cfg_ref.doms.rpo {
            if bb.0 > 0 && !incoming_edges[bb].is_empty() {
                for (pos, &param) in f.blocks[bb].params.iter().enumerate() {
                    if f.values[param].carrier != Carrier::Baseline {
                        continue;
                    }
                    let all_fresh = incoming_edges[bb].iter().all(|&(pred_bb, args)| {
                        let Some(&arg) = args.get(pos) else {
                            return false;
                        };
                        arg != param
                            && fresh.contains(arg)
                            && total_uses[arg] == 1
                            && root_block[arg].is_some_and(|orig| {
                                cfg_ref.doms.dominates(orig, pred_bb)
                                    && single_exec_per_origin(cfg_ref, orig, pred_bb)
                            })
                    });
                    if all_fresh {
                        fresh.insert(param);
                        if incoming_edges[bb].iter().all(|&(_, args)| {
                            args.get(pos)
                                .is_some_and(|&arg| from_native_map.contains(arg))
                        }) {
                            from_native_map.insert(param);
                        }
                        root_block[param] = Some(bb);
                    }
                }
            }

            for (oi, op) in f.blocks[bb].plain_ops.iter().enumerate() {
                let Some(res) = op.result else {
                    continue;
                };
                let res_def = f.values[res];
                if res_def.carrier != Carrier::Baseline {
                    continue;
                }
                match &op.kind {
                    OpKind::Aggregate {
                        active_field: None, ..
                    }
                    | OpKind::Repeat { .. } => {
                        fresh.insert(res);
                        root_block[res] = Some(bb);
                    }
                    OpKind::Call {
                        callee, semantic, ..
                    } if is_fresh_owned_call(callee, semantic)
                        && is_fresh_owned_value_ty(table, fresh_types, res_def.ty, 8) =>
                    {
                        fresh.insert(res);
                        root_block[res] = Some(bb);
                    }
                    OpKind::NativeVec(nv)
                        if !matches!(
                            nv.action,
                            mires_jir_ssa::repr::NativeVecAction::FromRawParts { .. }
                        ) && is_fresh_owned_value_ty(table, fresh_types, res_def.ty, 8) =>
                    {
                        fresh.insert(res);
                        root_block[res] = Some(bb);
                    }
                    OpKind::SoaVec(_)
                        if is_fresh_owned_value_ty(table, fresh_types, res_def.ty, 8) =>
                    {
                        fresh.insert(res);
                        root_block[res] = Some(bb);
                    }
                    OpKind::NativeMap(m)
                        if matches!(
                            m.action,
                            NativeMapAction::New
                                | NativeMapAction::WithCapacity { .. }
                                | NativeMapAction::Insert { .. }
                                | NativeMapAction::Remove { .. }
                        ) && is_fresh_owned_value_ty(table, fresh_types, res_def.ty, 8) =>
                    {
                        fresh.insert(res);
                        from_native_map.insert(res);
                        root_block[res] = Some(bb);
                    }
                    OpKind::Move(src) => {
                        if fresh.contains(*src) && total_uses[*src] == 1 {
                            fresh.insert(res);
                            if from_native_map.contains(*src) {
                                from_native_map.insert(res);
                            }
                            root_block[res] = root_block[*src];
                        }
                    }
                    OpKind::Field { base, .. } => {
                        if fresh.contains(*base) && !bad_field_base.contains(*base) {
                            fresh.insert(res);
                            if from_native_map.contains(*base) {
                                from_native_map.insert(res);
                            }
                            root_block[res] = root_block[*base];
                        }
                    }
                    OpKind::Copy(src) => {
                        let src_def = f.values[*src];
                        if src_def.carrier == Carrier::Baseline
                            && src_def.ty == res_def.ty
                            && table.needs_clone(res_def.ty)
                            && fresh.contains(*src)
                            && total_uses[*src] == 1
                            && (from_native_map.contains(*src)
                                || contains_owned_container(table, res_def.ty, 8))
                            && root_block[*src].is_some_and(|orig| {
                                cfg_ref.doms.dominates(orig, bb)
                                    && single_exec_per_origin(cfg_ref, orig, bb)
                            })
                        {
                            rewrites.push((bb, oi, *src));
                            fresh.insert(res);
                            if from_native_map.contains(*src) {
                                from_native_map.insert(res);
                            }
                            root_block[res] = root_block[*src];
                        } else if table.needs_clone(res_def.ty) {
                            // A non-elided cloning `Copy` still yields a fresh owned value.
                            fresh.insert(res);
                            root_block[res] = Some(bb);
                        }
                    }
                    _ => {}
                }
            }
        }
        rewrites
    };

    if rewrites.is_empty() {
        return false;
    }
    for (bb, oi, src) in rewrites {
        func.plain_ops_mut(bb)[oi].kind = OpKind::Move(src);
    }
    true
}

fn path_uses_val(path: &[Proj], val: ValueId) -> bool {
    path.iter()
        .any(|p| matches!(p, Proj::Index(v) if *v == val))
}

fn is_narrowable_struct_or_tuple(table: &TypeTable, ty: TypeId) -> bool {
    if !table.needs_clone(ty) || table.crosses_transparent_union(ty) {
        return false;
    }
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if desc.js.transparent.is_some()
        || !desc.layout.is_sized()
        || desc.boundary() != PinnedBoundary::None
        || desc.candidate().is_special_repr()
    {
        return false;
    }
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => !fields.is_empty() && fields.iter().all(|f| table.get(f.ty).is_some()),
        TypeKind::Tuple(elems) => {
            !elems.is_empty() && elems.iter().all(|&ft| table.get(ft).is_some())
        }
        _ => false,
    }
}

fn narrowable_field_ty(table: &TypeTable, ty: TypeId, field: u32) -> Option<TypeId> {
    if !is_narrowable_struct_or_tuple(table, ty) {
        return None;
    }
    let desc = table.get(ty)?;
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.get(FieldIdx(field)).map(|f| f.ty),
        TypeKind::Tuple(elems) => elems.get(field as usize).copied(),
        _ => None,
    }
}

fn struct_or_tuple_field_tys(table: &TypeTable, ty: TypeId) -> Option<Vec<TypeId>> {
    if !is_narrowable_struct_or_tuple(table, ty) {
        return None;
    }
    let desc = table.get(ty)?;
    let field_tys: Vec<TypeId> = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.iter().map(|f| f.ty).collect(),
        TypeKind::Tuple(elems) => elems.clone(),
        _ => return None,
    };
    Some(field_tys)
}

#[derive(Clone)]
struct NarrowFieldUse {
    bb: RBlockId,
    op_idx: usize,
    res: ValueId,
}

#[derive(Clone)]
struct NarrowBorrowUse {
    bb: RBlockId,
    op_idx: usize,
    rest_path: Vec<Proj>,
}

struct NarrowFieldGroup {
    field: u32,
    field_ty: TypeId,
    needs_clone: bool,
    sole_moved_field: bool,
    field_uses: Vec<NarrowFieldUse>,
    borrow_uses: Vec<NarrowBorrowUse>,
}

struct NarrowCopyPlan {
    def_bb: RBlockId,
    def_idx: usize,
    origin: crate::jir::origin::OriginId,
    src: ValueId,
    fields: Vec<NarrowFieldGroup>,
    noop_drops: Vec<(RBlockId, usize)>,
}

/// Narrows cloning struct/tuple `Copy` ops (`%c = Copy(%src)`) whose every use only projects
/// individual fields (`OpKind::Field { base: %c, variant: None, field }`, immutable
/// `OpKind::BorrowView { root: Root::Value(%c), path: [Proj::Field { .. }, ..], mutable: false }`
/// on indirect fields, or no-op `Drop { glue: DropGlue::None }`) into per-used-field
/// `Field(%src, i)` + optional `Copy` emitted at `%c`'s exact definition site.
///
/// This eliminates dead clones of unused aggregate fields (e.g. `d.upper.slice()` when a copied
/// `AABB` only reads `.lower`) even across calls, stores, or control flow, and decouples small
/// structs (`<= 4` non-ZST fields) so subsequent `copy_elide` rounds can elide read-only fields
/// independently of escaping fields.
///
/// Leaves `%c = Copy(%src)` and substituted `Field` ops defined with zero uses so no `ValueDef`
/// is orphaned before `cleanup::remove_dead_ops` sweeps them in the same DCE round.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass scan, profitability/move validation, and atomic block rebuild share local candidate tables"
)]
fn narrow_field_only_struct_copies(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &mut CfgCache,
) -> bool {
    let mut copy_defs: Vec<(
        ValueId,
        ValueId,
        RBlockId,
        usize,
        crate::jir::origin::OriginId,
    )> = Vec::new();

    // Allocation-free pre-scan: functions without narrowable cloning struct/tuple `Copy` ops
    // return before allocating `BitSet`s or scanning uses.
    for (bb, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if let (Some(res), OpKind::Copy(src)) = (op.result, &op.kind) {
                let res_def = func.values[res];
                let src_def = func.values[*src];
                if res_def.carrier == Carrier::Baseline
                    && src_def.carrier == Carrier::Baseline
                    && res_def.ty == src_def.ty
                    && is_narrowable_struct_or_tuple(table, res_def.ty)
                {
                    copy_defs.push((res, *src, bb, op_idx, op.origin));
                }
            }
        }
    }
    if copy_defs.is_empty() {
        return false;
    }

    let n_values = func.values.len();
    let mut is_cand_copy: BitSet<ValueId> = BitSet::with_capacity(n_values);
    for &(res, ..) in &copy_defs {
        is_cand_copy.insert(res);
    }
    let mut moved: BitSet<ValueId> = BitSet::with_capacity(n_values);
    let mut bad_cand: BitSet<ValueId> = BitSet::with_capacity(n_values);
    let mut field_uses: BTreeMap<(ValueId, u32), Vec<NarrowFieldUse>> = BTreeMap::new();
    let mut borrow_uses: BTreeMap<(ValueId, u32), Vec<NarrowBorrowUse>> = BTreeMap::new();
    let mut noop_drops: BTreeMap<ValueId, Vec<(RBlockId, usize)>> = BTreeMap::new();
    let mut used_field_indices: BTreeMap<ValueId, BTreeSet<u32>> = BTreeMap::new();

    for (bb, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if let Some(m) = op.kind.moved() {
                moved.insert(m);
            }
            match &op.kind {
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if is_cand_copy.contains(*base) => {
                    if bad_cand.contains(*base) {
                        continue;
                    }
                    let Some(res) = op.result else {
                        bad_cand.insert(*base);
                        continue;
                    };
                    if func.values[res].carrier != Carrier::Baseline {
                        bad_cand.insert(*base);
                        continue;
                    }
                    field_uses
                        .entry((*base, *field))
                        .or_default()
                        .push(NarrowFieldUse { bb, op_idx, res });
                    used_field_indices.entry(*base).or_default().insert(*field);
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable: false,
                } if is_cand_copy.contains(*v) => {
                    if !bad_cand.contains(*v) {
                        if op.result.is_none() || path_uses_val(path, *v) {
                            bad_cand.insert(*v);
                        } else if let Some(Proj::Field { field, ty: proj_ty }) = path.first() {
                            let base_ty = func.values[*v].ty;
                            let matches_field = narrowable_field_ty(table, base_ty, *field)
                                == Some(*proj_ty)
                                && table.is_indirect(*proj_ty);
                            if matches_field {
                                borrow_uses.entry((*v, *field)).or_default().push(
                                    NarrowBorrowUse {
                                        bb,
                                        op_idx,
                                        rest_path: path[1..].to_vec(),
                                    },
                                );
                                used_field_indices.entry(*v).or_default().insert(*field);
                            } else {
                                bad_cand.insert(*v);
                            }
                        } else {
                            bad_cand.insert(*v);
                        }
                    }
                    for step in path {
                        if let Proj::Index(idx_v) = step {
                            if is_cand_copy.contains(*idx_v) {
                                bad_cand.insert(*idx_v);
                            }
                        }
                    }
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue: DropGlue::None,
                } if is_cand_copy.contains(*v) => {
                    if path_uses_val(path, *v) {
                        bad_cand.insert(*v);
                    } else {
                        noop_drops.entry(*v).or_default().push((bb, op_idx));
                    }
                    for step in path {
                        if let Proj::Index(idx_v) = step {
                            if is_cand_copy.contains(*idx_v) {
                                bad_cand.insert(*idx_v);
                            }
                        }
                    }
                }
                kind => {
                    kind.for_each_use(|v| {
                        if is_cand_copy.contains(v) {
                            bad_cand.insert(v);
                        }
                    });
                }
            }
        }
        if let Some(inv) = block.invoke_op() {
            if let Some(m) = inv.kind.moved() {
                moved.insert(m);
            }
            inv.kind.for_each_use(|v| {
                if is_cand_copy.contains(v) {
                    bad_cand.insert(v);
                }
            });
        }
        block.term.for_each_use(|v| {
            if is_cand_copy.contains(v) {
                bad_cand.insert(v);
            }
        });
    }

    let eligible_exist = copy_defs.iter().any(|&(c, ..)| {
        !bad_cand.contains(c)
            && used_field_indices
                .get(&c)
                .is_some_and(|set| !set.is_empty() && set.len() <= 8)
    });
    if !eligible_exist {
        return false;
    }

    let cfg_ref = cfg.get(func);
    let mut plans: Vec<NarrowCopyPlan> = Vec::new();
    let mut claimed_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut substituted_vals: BitSet<ValueId> = BitSet::with_capacity(n_values);

    'cand: for (c, src, def_bb, def_idx, origin) in copy_defs {
        if bad_cand.contains(c)
            || substituted_vals.contains(src)
            || claimed_ops.contains(&(def_bb, def_idx))
            || !cfg_ref.doms.dominates(RBlockId(0), def_bb)
        {
            continue;
        }
        let Some(fields_set) = used_field_indices.get(&c) else {
            continue;
        };
        if fields_set.is_empty() || fields_set.len() > 8 {
            continue;
        }
        let Some(field_tys) = struct_or_tuple_field_tys(table, func.values[c].ty) else {
            continue;
        };
        let total_non_zst = field_tys.iter().filter(|&&ft| !table.is_zst(ft)).count();
        let used_non_zst = fields_set
            .iter()
            .filter(|&&fi| {
                field_tys
                    .get(fi as usize)
                    .is_some_and(|&ft| !table.is_zst(ft))
            })
            .count();
        if !(used_non_zst < total_non_zst || total_non_zst <= 4) {
            continue;
        }

        let c_drops = noop_drops.get(&c).cloned().unwrap_or_default();
        for &(dbb, didx) in &c_drops {
            if claimed_ops.contains(&(dbb, didx)) {
                continue 'cand;
            }
        }

        let mut field_groups = Vec::with_capacity(fields_set.len());
        let mut local_claimed: Vec<(RBlockId, usize)> = Vec::new();
        let mut local_subst: Vec<ValueId> = Vec::new();
        for &field in fields_set {
            let Some(&field_ty) = field_tys.get(field as usize) else {
                continue 'cand;
            };
            let f_uses = field_uses.get(&(c, field)).cloned().unwrap_or_default();
            let b_uses = borrow_uses.get(&(c, field)).cloned().unwrap_or_default();
            for fu in &f_uses {
                if func.values[fu.res].ty != field_ty
                    || !cfg_ref.doms.dominates(def_bb, fu.bb)
                    || claimed_ops.contains(&(fu.bb, fu.op_idx))
                {
                    continue 'cand;
                }
                local_claimed.push((fu.bb, fu.op_idx));
            }
            for bu in &b_uses {
                if !cfg_ref.doms.dominates(def_bb, bu.bb)
                    || claimed_ops.contains(&(bu.bb, bu.op_idx))
                {
                    continue 'cand;
                }
                local_claimed.push((bu.bb, bu.op_idx));
            }
            let needs_clone = table.needs_clone(field_ty);
            let sole_moved_field = if needs_clone {
                let any_moved = f_uses.iter().any(|fu| moved.contains(fu.res));
                if any_moved {
                    if f_uses.len() == 1
                        && b_uses.is_empty()
                        && single_exec_per_origin(cfg_ref, def_bb, f_uses[0].bb)
                    {
                        true
                    } else {
                        continue 'cand;
                    }
                } else {
                    for fu in &f_uses {
                        local_subst.push(fu.res);
                    }
                    false
                }
            } else {
                false
            };
            field_groups.push(NarrowFieldGroup {
                field,
                field_ty,
                needs_clone,
                sole_moved_field,
                field_uses: f_uses,
                borrow_uses: b_uses,
            });
        }

        claimed_ops.insert((def_bb, def_idx));
        claimed_ops.extend(local_claimed);
        claimed_ops.extend(c_drops.iter().copied());
        for v in local_subst {
            substituted_vals.insert(v);
        }
        plans.push(NarrowCopyPlan {
            def_bb,
            def_idx,
            origin,
            src,
            fields: field_groups,
            noop_drops: c_drops,
        });
    }

    if plans.is_empty() {
        return false;
    }

    let f = func.raw_mut();
    let mut insert_before: BTreeMap<(RBlockId, usize), Vec<Op>> = BTreeMap::new();
    let mut drop_remove: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut subst_pairs: Vec<(ValueId, ValueId)> = Vec::new();
    let mut dirty_blocks: BTreeSet<RBlockId> = BTreeSet::new();

    for plan in plans {
        let mut emitted = Vec::new();
        for group in plan.fields {
            let raw_id = f.values.push(ValueDef {
                ty: group.field_ty,
                carrier: Carrier::Baseline,
                origin: plan.origin,
            });
            emitted.push(Op {
                result: Some(raw_id),
                origin: plan.origin,
                kind: OpKind::Field {
                    base: plan.src,
                    variant: None,
                    field: group.field,
                },
            });
            let val_id = if group.needs_clone {
                let copy_id = f.values.push(ValueDef {
                    ty: group.field_ty,
                    carrier: Carrier::Baseline,
                    origin: plan.origin,
                });
                emitted.push(Op {
                    result: Some(copy_id),
                    origin: plan.origin,
                    kind: OpKind::Copy(raw_id),
                });
                copy_id
            } else {
                raw_id
            };

            if !group.needs_clone {
                for fu in group.field_uses {
                    f.blocks[fu.bb].plain_ops[fu.op_idx].kind = OpKind::Copy(val_id);
                }
            } else if group.sole_moved_field {
                let fu = &group.field_uses[0];
                f.blocks[fu.bb].plain_ops[fu.op_idx].kind = OpKind::Move(val_id);
            } else {
                for fu in group.field_uses {
                    f.blocks[fu.bb].plain_ops[fu.op_idx].kind = OpKind::Copy(val_id);
                    subst_pairs.push((fu.res, val_id));
                }
            }

            for bu in group.borrow_uses {
                f.blocks[bu.bb].plain_ops[bu.op_idx].kind = OpKind::BorrowView {
                    root: Root::Value(val_id),
                    path: bu.rest_path,
                    mutable: false,
                };
            }
        }
        insert_before.insert((plan.def_bb, plan.def_idx), emitted);
        dirty_blocks.insert(plan.def_bb);
        for (dbb, didx) in plan.noop_drops {
            drop_remove.insert((dbb, didx));
            dirty_blocks.insert(dbb);
        }
    }

    if !subst_pairs.is_empty() {
        let mut repl: IndexVec<ValueId, Option<ValueId>> =
            IndexVec::from_elem(None, f.values.len());
        for (old, new) in subst_pairs {
            repl[old] = Some(new);
        }
        substitute(f, &repl);
    }

    for bb in dirty_blocks {
        let old_ops = std::mem::take(&mut f.blocks[bb].plain_ops);
        let mut new_ops = Vec::with_capacity(old_ops.len() + 4);
        for (idx, op) in old_ops.into_iter().enumerate() {
            if let Some(inserted) = insert_before.remove(&(bb, idx)) {
                new_ops.extend(inserted);
            }
            if !drop_remove.contains(&(bb, idx)) {
                new_ops.push(op);
            }
        }
        f.blocks[bb].plain_ops = new_ops;
    }

    true
}

/// Deduplicates dominated `UnaryOp::PtrMetadata` reads of the same fat-pointer SSA value.
///
/// Fat-pointer metadata (slice length) is an immutable field of the SSA value itself, never
/// mutable heap memory. Reusing a dominating `PtrMetadata(v)` eliminates redundant `.length` /
/// `.len` reloads after inlining (e.g. `FullSlice` byte-string helpers).
pub(super) fn cse_ptr_metadata(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &mut CfgCache,
    scratch: &mut DceScratch,
) -> bool {
    let n = func.values.len();
    reset_index_vec(&mut scratch.val_remap, n, None);
    reset_index_vec(&mut scratch.val_flags, n, 0);

    let copy_of = &mut scratch.val_remap;
    let moved = &mut scratch.val_flags;
    let mut raw_meta: Vec<(ValueId, TypeId, RBlockId, usize, ValueId)> = Vec::new();

    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.all_ops().enumerate() {
            if let Some(m) = op.kind.moved() {
                moved[m] = 1;
            }
            let Some(res) = op.result else {
                continue;
            };
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    let rdef = func.values[res];
                    let sdef = func.values[*src];
                    if rdef.carrier == Carrier::Baseline
                        && sdef.carrier == Carrier::Baseline
                        && rdef.ty == sdef.ty
                    {
                        copy_of[res] = Some(*src);
                    }
                }
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } => {
                    let rdef = func.values[res];
                    if rdef.carrier == Carrier::Baseline
                        && matches!(
                            peeled_desc(table, rdef.ty).map(|d| &d.kind),
                            Some(TypeKind::Integer { .. })
                        )
                    {
                        raw_meta.push((*v, rdef.ty, block_id, op_idx, res));
                    }
                }
                _ => {}
            }
        }
    }
    if raw_meta.len() <= 1 {
        return false;
    }

    let peel = |mut v: ValueId| -> ValueId {
        for _ in 0..16 {
            let Some(next) = copy_of.get(v).copied().flatten() else {
                break;
            };
            if next == v {
                break;
            }
            v = next;
        }
        v
    };

    for entry in &mut raw_meta {
        entry.0 = peel(entry.0);
    }
    raw_meta.sort_unstable_by_key(|&(base, ty, block_id, op_idx, _)| (base, ty, block_id, op_idx));

    let mut has_dup = false;
    for pair in raw_meta.windows(2) {
        if pair[0].0 == pair[1].0 && pair[0].1 == pair[1].1 {
            has_dup = true;
            break;
        }
    }
    if !has_dup {
        return false;
    }

    let single_block = func.blocks.len() == 1;
    let doms = if single_block {
        None
    } else {
        Some(cfg.doms(func))
    };

    let mut repl: IndexVec<ValueId, Option<ValueId>> = IndexVec::from_elem(None, n);
    let mut has_repl = false;
    let mut group_start = 0usize;
    while group_start < raw_meta.len() {
        let key = (raw_meta[group_start].0, raw_meta[group_start].1);
        let mut group_end = group_start + 1;
        while group_end < raw_meta.len() && (raw_meta[group_end].0, raw_meta[group_end].1) == key {
            group_end += 1;
        }
        let list = &raw_meta[group_start..group_end];
        group_start = group_end;
        if list.len() <= 1 {
            continue;
        }
        for &(_, _, b2, idx2, v2) in list {
            if moved[v2] != 0 || doms.is_some_and(|d| !d.dominates(RBlockId(0), b2)) {
                continue;
            }
            let mut best: Option<(RBlockId, usize, ValueId)> = None;
            for &(_, _, b1, idx1, v1) in list {
                if v1 == v2 || moved[v1] != 0 {
                    continue;
                }
                let dominates = if b1 == b2 {
                    idx1 < idx2
                } else {
                    doms.is_some_and(|d| d.dominates(b1, b2))
                };
                if !dominates {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((bb, bidx, _)) => {
                        if b1 == bb {
                            idx1 < bidx
                        } else {
                            doms.is_some_and(|d| d.dominates(b1, bb))
                        }
                    }
                };
                if better {
                    best = Some((b1, idx1, v1));
                }
            }
            if let Some((_, _, dom_v)) = best {
                repl[v2] = Some(dom_v);
                has_repl = true;
            }
        }
    }
    if !has_repl {
        return false;
    }
    // Flatten any transitive replacement chains so a single `substitute` pass settles every use.
    for v in func.values.indices() {
        if let Some(mut cur) = repl[v] {
            for _ in 0..32 {
                match repl.get(cur).copied().flatten() {
                    Some(next) if next != cur => cur = next,
                    _ => break,
                }
            }
            repl[v] = Some(cur);
        }
    }
    substitute(func.raw_mut(), &repl);
    true
}

/// Forwards `CellLoad(c)` to `Copy(v)` when `c` is a direct, non-cloned cell with zero
/// `BorrowView`/`RawView`/`Drop` references, a single `CellStore { cell: c, v }` that strictly
/// dominates every `CellLoad(c)`, and `v` is never moved. Subsequent `remove_dead_ops` sweeps the
/// now-unobserved `CellStore` and `CellAlloc`.
pub(super) fn forward_single_store_cells(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &mut CfgCache,
) -> bool {
    if func.cells.is_empty() || func.blocks.is_empty() {
        return false;
    }
    let n_cells = func.cells.len();
    let mut disqualified: BitSet<CellId> = BitSet::with_capacity(n_cells);
    let mut any_eligible = false;
    for (cell_id, cell) in func.cells.iter_enumerated() {
        if !is_direct_non_cloned(table, cell.ty) {
            disqualified.insert(cell_id);
        } else {
            any_eligible = true;
        }
    }
    if !any_eligible {
        return false;
    }

    let mut stores: IndexVec<CellId, Option<(RBlockId, usize, ValueId)>> =
        IndexVec::from_elem(None, n_cells);
    let mut load_head: IndexVec<CellId, u32> = IndexVec::from_elem(u32::MAX, n_cells);
    let mut load_nodes: Vec<(RBlockId, usize, Option<ValueId>, u32)> = Vec::new();
    let mut moved: BitSet<ValueId> = BitSet::with_capacity(func.values.len());

    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.all_ops().enumerate() {
            if let Some(m) = op.kind.moved() {
                moved.insert(m);
            }
            match &op.kind {
                OpKind::CellStore { cell, v } => {
                    if func.cells.get(*cell).is_some() && !disqualified.contains(*cell) {
                        if stores[*cell].is_some() {
                            disqualified.insert(*cell);
                        } else {
                            stores[*cell] = Some((block_id, op_idx, *v));
                        }
                    }
                }
                OpKind::CellLoad(cell) => {
                    if func.cells.get(*cell).is_some() && !disqualified.contains(*cell) {
                        let node_idx = load_nodes.len() as u32;
                        load_nodes.push((block_id, op_idx, op.result, load_head[*cell]));
                        load_head[*cell] = node_idx;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    if func.cells.get(*cell).is_some() {
                        disqualified.insert(*cell);
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(cell),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) && func.cells.get(*cell).is_some() => {
                    disqualified.insert(*cell);
                }
                _ => {}
            }
        }
    }

    let mut candidate_cells = Vec::new();
    for c in func.cells.indices() {
        if disqualified.contains(c) || load_head[c] == u32::MAX {
            continue;
        }
        let Some((sb, si, v)) = stores[c] else {
            continue;
        };
        let cell_ty = func.cells[c].ty;
        let v_def = func.values[v];
        if v_def.carrier != Carrier::Baseline || v_def.ty != cell_ty || moved.contains(v) {
            continue;
        }
        candidate_cells.push((c, sb, si, v));
    }
    if candidate_cells.is_empty() {
        return false;
    }

    let single_block = func.blocks.len() == 1;
    let doms = if single_block {
        None
    } else {
        Some(cfg.doms(func))
    };
    let mut rewrites: Vec<(RBlockId, usize, ValueId)> = Vec::new();
    for (c, sb, si, v) in candidate_cells {
        if doms.is_some_and(|d| !d.is_reachable(sb)) {
            continue;
        }
        let cell_ty = func.cells[c].ty;
        let mut all_valid = true;
        let mut cur = load_head[c];
        while cur != u32::MAX {
            let (lb, li, res, next) = load_nodes[cur as usize];
            let dom_ok = if lb == sb {
                si < li
            } else {
                doms.is_some_and(|d| d.is_reachable(lb) && d.dominates(sb, lb))
            };
            let ty_ok = res.is_none_or(|r| {
                let rdef = func.values[r];
                rdef.carrier == Carrier::Baseline && rdef.ty == cell_ty
            });
            if !dom_ok || !ty_ok {
                all_valid = false;
                break;
            }
            cur = next;
        }
        if all_valid {
            let mut cur = load_head[c];
            while cur != u32::MAX {
                let (lb, li, _, next) = load_nodes[cur as usize];
                rewrites.push((lb, li, v));
                cur = next;
            }
        }
    }
    if rewrites.is_empty() {
        return false;
    }
    for (lb, li, v) in rewrites {
        if let Some(op) = func.plain_ops_mut(lb).get_mut(li) {
            op.kind = OpKind::Copy(v);
        }
    }
    true
}

fn scalar_ty_width(table: &TypeTable, ty: TypeId) -> Option<IntWidth> {
    if let Some((_, bits)) = table.int_info(ty) {
        return IntWidth::from_bits(bits);
    }
    match peeled_desc(table, ty).map(|d| &d.kind) {
        Some(TypeKind::Bool) => Some(IntWidth::W8),
        Some(TypeKind::Char) => Some(IntWidth::W32),
        Some(TypeKind::Float(w)) => Some(match w {
            FloatWidth::F16 => IntWidth::W16,
            FloatWidth::F32 => IntWidth::W32,
            FloatWidth::F64 => IntWidth::W64,
            FloatWidth::F128 => IntWidth::W128,
        }),
        _ => None,
    }
}

fn project_const_struct_scalar(
    table: &TypeTable,
    mut tree: &ConstTree,
    mut ty: TypeId,
    fields: &[u32],
    expected_ty: TypeId,
    expected_width: IntWidth,
) -> Option<(u128, IntWidth)> {
    for &field in fields {
        let fdesc = table.field(ty, None, FieldIdx(field))?;
        if let Some(inner) = table.transparent_field(ty) {
            if field == inner.field.as_u32() && inner.ty == fdesc.ty {
                ty = inner.ty;
                continue;
            }
            return None;
        }
        let ConstTree::Aggregate(elems) = tree else {
            return None;
        };
        if !matches!(
            peeled_desc(table, ty).map(|d| &d.kind),
            Some(
                TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                } | TypeKind::Tuple(_)
            )
        ) {
            return None;
        }
        tree = elems.get(field as usize)?;
        ty = fdesc.ty;
    }
    let ConstTree::Scalar { bits, width } = *tree else {
        return None;
    };
    if width == expected_width && table.peeled(ty) == table.peeled(expected_ty) {
        Some((bits, width))
    } else {
        None
    }
}

struct BlockScalarForwardCtx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    plain_ops: &'a [Op],
    local_defs: &'a BTreeMap<ValueId, usize>,
    tainted_local: &'a BTreeSet<ValueId>,
    scalar_consts: &'a IndexVec<ValueId, Option<(u128, IntWidth)>>,
}

fn resolve_same_block_stored_scalar(
    ctx: &BlockScalarForwardCtx<'_>,
    root_val: ValueId,
    fields: &[u32],
    expected_ty: TypeId,
) -> Option<(u128, IntWidth)> {
    let BlockScalarForwardCtx {
        func,
        table,
        plain_ops,
        local_defs,
        tainted_local,
        scalar_consts,
    } = *ctx;
    let expected_width = scalar_ty_width(table, expected_ty)?;
    let mut cur_val = root_val;
    let mut field_pos = 0usize;
    for _ in 0..32 {
        if field_pos == fields.len() {
            if let Some((bits, width)) = scalar_consts.get(cur_val).copied().flatten() {
                if width == expected_width
                    && table.peeled(func.values[cur_val].ty) == table.peeled(expected_ty)
                {
                    return Some((bits, width));
                }
            }
        }
        if (field_pos > 0 || cur_val != root_val) && tainted_local.contains(&cur_val) {
            return None;
        }
        let &def_idx = local_defs.get(&cur_val)?;
        match &plain_ops[def_idx].kind {
            OpKind::Copy(src) | OpKind::Move(src) => {
                cur_val = *src;
            }
            OpKind::Aggregate {
                variant: 0,
                fields: agg_fields,
                active_field: None,
                ..
            } if field_pos < fields.len() => {
                let cur_ty = func.values[cur_val].ty;
                if !matches!(
                    peeled_desc(table, cur_ty).map(|d| &d.kind),
                    Some(
                        TypeKind::Adt {
                            kind: AdtKind::Struct { .. },
                            ..
                        } | TypeKind::Tuple(_)
                    )
                ) {
                    return None;
                }
                let f = fields[field_pos] as usize;
                cur_val = *agg_fields.get(f)?;
                field_pos += 1;
            }
            OpKind::Const(tree) => {
                return project_const_struct_scalar(
                    table,
                    tree,
                    func.values[cur_val].ty,
                    &fields[field_pos..],
                    expected_ty,
                    expected_width,
                );
            }
            _ => return None,
        }
    }
    None
}

fn taint_local_transitive(
    root: ValueId,
    plain_ops: &[Op],
    local_defs: &BTreeMap<ValueId, usize>,
    tainted: &mut BTreeSet<ValueId>,
) {
    let mut stack = vec![root];
    while let Some(v) = stack.pop() {
        if !tainted.insert(v) {
            continue;
        }
        let Some(&idx) = local_defs.get(&v) else {
            continue;
        };
        match &plain_ops[idx].kind {
            OpKind::Copy(src) | OpKind::Move(src) => stack.push(*src),
            OpKind::Aggregate { fields, .. } => stack.extend(fields.iter().copied()),
            _ => {}
        }
    }
}

fn forward_block_cell_field_loads(
    func: &Func,
    table: &TypeTable,
    block_id: RBlockId,
    scalar_consts: &mut IndexVec<ValueId, Option<(u128, IntWidth)>>,
    rewrites: &mut Vec<(RBlockId, usize, u128, IntWidth)>,
) {
    let plain_ops = &func.blocks[block_id].plain_ops;
    let mut local_defs: BTreeMap<ValueId, usize> = BTreeMap::new();
    let mut tainted_local: BTreeSet<ValueId> = BTreeSet::new();
    let mut stored_in_cell: BTreeSet<ValueId> = BTreeSet::new();
    let mut cell_store_val: BTreeMap<CellId, ValueId> = BTreeMap::new();
    let mut ref_proj: BTreeMap<ValueId, (CellId, Vec<u32>)> = BTreeMap::new();
    let mut val_proj: BTreeMap<ValueId, (CellId, Vec<u32>)> = BTreeMap::new();

    for (op_idx, op) in plain_ops.iter().enumerate() {
        if let Some(res) = op.result {
            local_defs.insert(res, op_idx);
        }
        match &op.kind {
            OpKind::CellStore { cell, v } => {
                ref_proj.retain(|_, (c, _)| *c != *cell);
                val_proj.retain(|_, (c, _)| *c != *cell);
                if !stored_in_cell.insert(*v) {
                    taint_local_transitive(*v, plain_ops, &local_defs, &mut tainted_local);
                }
                if !tainted_local.contains(v) {
                    cell_store_val.insert(*cell, *v);
                } else {
                    cell_store_val.remove(cell);
                }
            }
            OpKind::CellLoad(cell) => {
                if let Some(res) = op.result {
                    if let Some(&root_val) = cell_store_val.get(cell) {
                        let rdef = func.values[res];
                        if rdef.carrier == Carrier::Baseline {
                            let resolve_ctx = BlockScalarForwardCtx {
                                func,
                                table,
                                plain_ops,
                                local_defs: &local_defs,
                                tainted_local: &tainted_local,
                                scalar_consts,
                            };
                            if let Some((bits, bytes)) = resolve_same_block_stored_scalar(
                                &resolve_ctx,
                                root_val,
                                &[],
                                rdef.ty,
                            ) {
                                rewrites.push((block_id, op_idx, bits, bytes));
                                scalar_consts[res] = Some((bits, bytes));
                            } else {
                                val_proj.insert(res, (*cell, Vec::new()));
                            }
                        }
                    }
                }
            }
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path,
                mutable: false,
            } => {
                if let Some(res) = op.result {
                    if cell_store_val.contains_key(cell)
                        && path.iter().all(|p| matches!(p, Proj::Field { .. }))
                    {
                        let fields: Vec<u32> = path
                            .iter()
                            .filter_map(|p| match *p {
                                Proj::Field { field, .. } => Some(field),
                                _ => None,
                            })
                            .collect();
                        ref_proj.insert(res, (*cell, fields));
                    }
                }
            }
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                mutable: false,
            } => {
                if let Some(res) = op.result {
                    if matches!(path.first(), Some(Proj::Deref))
                        && path[1..].iter().all(|p| matches!(p, Proj::Field { .. }))
                    {
                        if let Some((cell, base_fields)) = ref_proj.get(src) {
                            let mut fields = base_fields.clone();
                            for p in &path[1..] {
                                if let Proj::Field { field, .. } = *p {
                                    fields.push(field);
                                }
                            }
                            ref_proj.insert(res, (*cell, fields));
                        }
                    }
                }
            }
            OpKind::Deref(src) => {
                if let Some(res) = op.result {
                    if let Some((cell, fields)) = ref_proj.get(src).cloned() {
                        if let Some(&root_val) = cell_store_val.get(&cell) {
                            let rdef = func.values[res];
                            if rdef.carrier == Carrier::Baseline {
                                let resolve_ctx = BlockScalarForwardCtx {
                                    func,
                                    table,
                                    plain_ops,
                                    local_defs: &local_defs,
                                    tainted_local: &tainted_local,
                                    scalar_consts,
                                };
                                if let Some((bits, bytes)) = resolve_same_block_stored_scalar(
                                    &resolve_ctx,
                                    root_val,
                                    &fields,
                                    rdef.ty,
                                ) {
                                    rewrites.push((block_id, op_idx, bits, bytes));
                                    scalar_consts[res] = Some((bits, bytes));
                                } else {
                                    val_proj.insert(res, (cell, fields));
                                }
                            }
                        }
                    }
                }
            }
            OpKind::Copy(src) | OpKind::Move(src) => {
                if let Some(res) = op.result {
                    if let Some(entry) = ref_proj.get(src).cloned() {
                        ref_proj.insert(res, entry);
                    }
                    if let Some(entry) = val_proj.get(src).cloned() {
                        val_proj.insert(res, entry);
                    }
                    if let Some(c) = scalar_consts[*src] {
                        scalar_consts[res] = Some(c);
                    }
                }
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                if let Some(res) = op.result {
                    if let Some((cell, mut fields)) = val_proj.get(base).cloned() {
                        fields.push(*field);
                        if let Some(&root_val) = cell_store_val.get(&cell) {
                            let rdef = func.values[res];
                            if rdef.carrier == Carrier::Baseline {
                                let resolve_ctx = BlockScalarForwardCtx {
                                    func,
                                    table,
                                    plain_ops,
                                    local_defs: &local_defs,
                                    tainted_local: &tainted_local,
                                    scalar_consts,
                                };
                                if let Some((bits, bytes)) = resolve_same_block_stored_scalar(
                                    &resolve_ctx,
                                    root_val,
                                    &fields,
                                    rdef.ty,
                                ) {
                                    rewrites.push((block_id, op_idx, bits, bytes));
                                    scalar_consts[res] = Some((bits, bytes));
                                } else {
                                    val_proj.insert(res, (cell, fields));
                                }
                            }
                        }
                    }
                }
            }
            OpKind::BorrowView {
                root: Root::Cell(cell),
                mutable: true,
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(cell),
                ..
            } => {
                if let Some(old_v) = cell_store_val.remove(cell) {
                    taint_local_transitive(old_v, plain_ops, &local_defs, &mut tainted_local);
                }
                ref_proj.retain(|_, (c, _)| *c != *cell);
                val_proj.retain(|_, (c, _)| *c != *cell);
            }
            OpKind::Drop {
                root: Root::Cell(cell),
                glue,
                ..
            } => {
                if !matches!(glue, DropGlue::None) {
                    if let Some(old_v) = cell_store_val.remove(cell) {
                        taint_local_transitive(old_v, plain_ops, &local_defs, &mut tainted_local);
                    }
                    ref_proj.retain(|_, (c, _)| *c != *cell);
                    val_proj.retain(|_, (c, _)| *c != *cell);
                }
            }
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::VtableEq { .. }
            | OpKind::Assert { .. }
            | OpKind::CellAlloc(_)
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. } => {}
            OpKind::Cast { kind, v, .. } => {
                if matches!(
                    kind,
                    CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion
                ) {
                    taint_local_transitive(*v, plain_ops, &local_defs, &mut tainted_local);
                }
            }
            other => {
                for old_v in cell_store_val.values().copied() {
                    taint_local_transitive(old_v, plain_ops, &local_defs, &mut tainted_local);
                }
                cell_store_val.clear();
                ref_proj.clear();
                val_proj.clear();
                other.for_each_use(|u| {
                    taint_local_transitive(u, plain_ops, &local_defs, &mut tainted_local);
                });
            }
        }
    }
}

/// Fast stack-only pre-filter matching `forward_block_cell_field_loads`'s exact barrier and
/// cell-liveness rules so blocks that store to a cell before a call barrier and later dereference
/// an unrelated pointer never allocate `scalar_consts` or per-block `BTreeMap`s.
fn block_may_forward_cell_field_load(block: &crate::jir::repr::RBlock) -> bool {
    let mut stored = [CellId(0); 8];
    let mut stored_len = 0usize;
    let mut stored_overflow = false;
    let mut has_imm_borrow = false;

    for op in &block.plain_ops {
        match &op.kind {
            OpKind::CellStore { cell, .. } => {
                if !stored_overflow && !stored[..stored_len].contains(cell) {
                    if stored_len < stored.len() {
                        stored[stored_len] = *cell;
                        stored_len += 1;
                    } else {
                        stored_overflow = true;
                    }
                }
            }
            OpKind::CellLoad(cell) => {
                if op.result.is_some() && (stored_overflow || stored[..stored_len].contains(cell)) {
                    return true;
                }
            }
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path,
                mutable: false,
            } => {
                if op.result.is_some()
                    && (stored_overflow || stored[..stored_len].contains(cell))
                    && path.iter().all(|p| matches!(p, Proj::Field { .. }))
                {
                    has_imm_borrow = true;
                }
            }
            OpKind::BorrowView {
                root: Root::Value(_),
                mutable: false,
                ..
            } => {}
            OpKind::Deref(_) => {
                if has_imm_borrow && op.result.is_some() {
                    return true;
                }
            }
            OpKind::BorrowView {
                root: Root::Cell(cell),
                mutable: true,
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(cell),
                ..
            } => {
                if !stored_overflow {
                    if let Some(pos) = stored[..stored_len].iter().position(|c| c == cell) {
                        stored_len -= 1;
                        stored[pos] = stored[stored_len];
                        if stored_len == 0 {
                            has_imm_borrow = false;
                        }
                    }
                }
            }
            OpKind::Drop {
                root: Root::Cell(cell),
                glue,
                ..
            } => {
                if !matches!(glue, DropGlue::None) && !stored_overflow {
                    if let Some(pos) = stored[..stored_len].iter().position(|c| c == cell) {
                        stored_len -= 1;
                        stored[pos] = stored[stored_len];
                        if stored_len == 0 {
                            has_imm_borrow = false;
                        }
                    }
                }
            }
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Field { .. }
            | OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Discriminant(_)
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::VtableEq { .. }
            | OpKind::Assert { .. }
            | OpKind::CellAlloc(_)
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::Cast { .. } => {}
            _ => {
                stored_len = 0;
                stored_overflow = false;
                has_imm_borrow = false;
            }
        }
    }
    false
}

/// Forwards same-block pre-mutation scalar reads of a cell (`CellLoad`/`Deref` + `Field*`)
/// directly to the constant scalar stored by a preceding `CellStore` in the same block.
///
/// Unlike [`forward_single_store_cells`], this handles indirect struct cells that are mutated
/// later in the function (for example a local `fmt::Formatter` whose `options.flags` is tested
/// before `&mut fmt` is passed to a formatter callee).
pub(super) fn forward_same_block_cell_field_loads(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
) -> bool {
    if func.cells.is_empty() || func.blocks.is_empty() {
        return false;
    }
    let mut candidate_blocks: Vec<RBlockId> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_may_forward_cell_field_load(block) {
            candidate_blocks.push(block_id);
        }
    }
    if candidate_blocks.is_empty() {
        return false;
    }

    let mut scalar_consts: IndexVec<ValueId, Option<(u128, IntWidth)>> =
        IndexVec::from_elem(None, func.values.len());
    for block in &func.blocks {
        for op in &block.plain_ops {
            if let (Some(res), OpKind::Const(ConstTree::Scalar { bits, width })) =
                (op.result, &op.kind)
            {
                if func.values[res].carrier == Carrier::Baseline {
                    scalar_consts[res] = Some((*bits, *width));
                }
            }
        }
    }

    let mut rewrites: Vec<(RBlockId, usize, u128, IntWidth)> = Vec::new();
    for block_id in candidate_blocks {
        forward_block_cell_field_loads(func, table, block_id, &mut scalar_consts, &mut rewrites);
    }

    if rewrites.is_empty() {
        return false;
    }
    for (block_id, op_idx, bits, width) in rewrites {
        if let Some(op) = func.plain_ops_mut(block_id).get_mut(op_idx) {
            op.kind = OpKind::Const(ConstTree::Scalar { bits, width });
        }
    }
    true
}

/// Eliminates pure `ref -> raw -> ref` round-trips over thin indirect aggregates, including through
/// unmutated single-field wrappers such as async coroutines' `core::future::ResumeTy(NonNull<Context>)`
/// across CFG merges and `Invoke` boundaries.
///
/// Rewriting the `raw -> ref` cast back to `Copy(src_ref)` / `Cast(Subtype, src_ref)` lets
/// `remove_dead_ops` and `remove_trivial_params` sweep the wrapper aggregate, its block parameters,
/// and the `ref -> raw` cast (`__rt.box(b)`), while leaving any escaping or address-observed raw
/// pointer untouched.
#[derive(Clone, Copy, Eq, PartialEq)]
enum PtrProv {
    RawOf {
        root_raw: ValueId,
        src_ref: ValueId,
        src_ty: TypeId,
        pointee: TypeId,
        /// Number of `Proj::Field { field: 0, .. }` steps taken by the originating `RawView`
        /// (0 when seeded from `Cast` or `RawView([Proj::Deref])`).
        peel_depth: u8,
    },
    Wrapped {
        root_raw: ValueId,
        src_ref: ValueId,
        src_ty: TypeId,
        pointee: TypeId,
        peel_depth: u8,
    },
}

impl PtrProv {
    fn root_raw(self) -> ValueId {
        match self {
            Self::RawOf { root_raw, .. } | Self::Wrapped { root_raw, .. } => root_raw,
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum RoundtripLat {
    Top,
    Known(PtrProv),
    Bottom,
}

impl RoundtripLat {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (Self::Known(x), Self::Known(y)) if x == y => Self::Known(x),
            _ => Self::Bottom,
        }
    }
}

enum RoundtripPropOp {
    CopyMove {
        res: ValueId,
        src: ValueId,
    },
    RawCast {
        res: ValueId,
        src: ValueId,
        to_peeled_pt: TypeId,
    },
    Wrap {
        res: ValueId,
        src: ValueId,
    },
    Unwrap {
        res: ValueId,
        src: ValueId,
        res_peeled_pt: TypeId,
    },
}

struct RoundtripSeed {
    state: IndexVec<ValueId, RoundtripLat>,
    defs: Defs,
    prop_ops: Vec<RoundtripPropOp>,
    seeded: bool,
}

pub(super) fn is_thin_indirect_pointee(table: &TypeTable, pt: TypeId) -> bool {
    let Some(desc) = table.get(pt) else {
        return false;
    };
    if !desc.js.is_indirect || desc.js.unsized_tail().is_some() {
        return false;
    }
    let peeled_desc = if desc.js.peeled == pt {
        Some(desc)
    } else {
        table.get(desc.js.peeled)
    };
    !matches!(
        peeled_desc.map(|d| &d.kind),
        Some(
            TypeKind::Array { .. } | TypeKind::Slice(_) | TypeKind::Str | TypeKind::Dynamic { .. }
        )
    )
}

fn is_single_field_wrapper(table: &TypeTable, ty: TypeId) -> bool {
    match peeled_desc(table, ty).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) => fields.len() == 1,
        Some(TypeKind::Tuple(elems)) => elems.len() == 1,
        _ => false,
    }
}

fn is_deref_zero_field_path(path: &[Proj]) -> bool {
    matches!(path.first(), Some(Proj::Deref))
        && path[1..]
            .iter()
            .all(|p| matches!(p, Proj::Field { field: 0, .. }))
}

pub(super) fn is_thin_indirect_ref_to_raw_op(func: &Func, table: &TypeTable, op: &Op) -> bool {
    let Some(res) = op.result else {
        return false;
    };
    let res_def = func.values[res];
    if res_def.carrier != Carrier::Baseline {
        return false;
    }
    match &op.kind {
        OpKind::Cast {
            kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion,
            v: src,
            from,
            to,
        } => {
            let src_def = func.values[*src];
            if src_def.carrier != Carrier::Baseline || src_def.ty != *from || res_def.ty != *to {
                return false;
            }
            let (Some((from_pt, _, false)), Some((to_pt, _, true))) =
                (ptr_info_fast(table, *from), ptr_info_fast(table, *to))
            else {
                return false;
            };
            table.peeled(from_pt) == table.peeled(to_pt) && is_thin_indirect_pointee(table, from_pt)
        }
        OpKind::RawView {
            root: Root::Value(src),
            path,
            mutable,
        } if is_deref_zero_field_path(path) => {
            let src_def = func.values[*src];
            if src_def.carrier != Carrier::Baseline {
                return false;
            }
            let (Some((from_pt, src_mut, false)), Some((to_pt, _, true))) = (
                ptr_info_fast(table, src_def.ty),
                ptr_info_fast(table, res_def.ty),
            ) else {
                return false;
            };
            if (*mutable && !src_mut)
                || table.peeled(from_pt) != table.peeled(to_pt)
                || !is_thin_indirect_pointee(table, from_pt)
            {
                return false;
            }
            u8::try_from(path.len().saturating_sub(1)).is_ok_and(|d| d <= 8)
        }
        _ => false,
    }
}

/// Fast O(Ops) check for whether `func` contains at least one thin-indirect `ref -> raw` seed
/// (`Cast` or `RawView`) that [`seed_roundtrip_lattice`] can seed, avoiding [`Cfg::of`] on
/// functions with unrelated casts or primitive raw views.
#[cfg(test)]
fn has_thin_indirect_ref_to_raw_seed(func: &Func, table: &TypeTable) -> bool {
    func.blocks.iter().any(|block| {
        block
            .all_ops()
            .any(|op| is_thin_indirect_ref_to_raw_op(func, table, op))
    })
}

fn seed_roundtrip_lattice(
    func: &Func,
    table: &TypeTable,
    doms: Option<&Dominators>,
) -> RoundtripSeed {
    let n_values = func.values.len();
    let mut moved: BitSet<ValueId> = BitSet::with_capacity(n_values);
    let defs = Defs::compute(func);
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(m) = op.kind.moved() {
                moved.insert(m);
            }
        }
    }

    let mut state: IndexVec<ValueId, RoundtripLat> =
        IndexVec::from_elem(RoundtripLat::Bottom, n_values);
    let mut prop_ops: Vec<RoundtripPropOp> = Vec::new();
    let mut seeded = false;
    for (block_id, block) in func.blocks.iter_enumerated() {
        if doms.is_some_and(|d| !d.is_reachable(block_id)) {
            continue;
        }
        if block_id.0 > 0 {
            for &p in &block.params {
                if func.values[p].carrier == Carrier::Baseline {
                    state[p] = RoundtripLat::Top;
                }
            }
        }
        for op in block.all_ops() {
            let Some(res) = op.result else {
                continue;
            };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline {
                continue;
            }
            match &op.kind {
                OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion,
                    v: src,
                    from,
                    to,
                } => {
                    let src_def = func.values[*src];
                    if src_def.carrier != Carrier::Baseline
                        || src_def.ty != *from
                        || res_def.ty != *to
                    {
                        continue;
                    }
                    let (Some((from_pt, _, from_raw)), Some((to_pt, _, to_raw))) =
                        (ptr_info_fast(table, *from), ptr_info_fast(table, *to))
                    else {
                        continue;
                    };
                    let peeled_pt = table.peeled(from_pt);
                    if peeled_pt != table.peeled(to_pt) {
                        continue;
                    }
                    if from_raw && to_raw {
                        if !moved.contains(*src) && is_thin_indirect_pointee(table, from_pt) {
                            state[res] = RoundtripLat::Top;
                        }
                        prop_ops.push(RoundtripPropOp::RawCast {
                            res,
                            src: *src,
                            to_peeled_pt: peeled_pt,
                        });
                        continue;
                    }
                    if moved.contains(*src)
                        || from_raw
                        || !to_raw
                        || !is_thin_indirect_pointee(table, from_pt)
                    {
                        continue;
                    }
                    state[res] = RoundtripLat::Known(PtrProv::RawOf {
                        root_raw: res,
                        src_ref: *src,
                        src_ty: *from,
                        pointee: peeled_pt,
                        peel_depth: 0,
                    });
                    seeded = true;
                }
                OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    mutable,
                } if is_deref_zero_field_path(path) => {
                    let src_def = func.values[*src];
                    if src_def.carrier != Carrier::Baseline || moved.contains(*src) {
                        continue;
                    }
                    let (Some((from_pt, src_mut, false)), Some((to_pt, _, true))) = (
                        ptr_info_fast(table, src_def.ty),
                        ptr_info_fast(table, res_def.ty),
                    ) else {
                        continue;
                    };
                    if *mutable && !src_mut {
                        continue;
                    }
                    let peeled_pt = table.peeled(from_pt);
                    if peeled_pt != table.peeled(to_pt) || !is_thin_indirect_pointee(table, from_pt)
                    {
                        continue;
                    }
                    let Ok(peel_depth) = u8::try_from(path.len().saturating_sub(1)) else {
                        continue;
                    };
                    if peel_depth > 8
                        || transparent_peel_path_steps(table, from_pt, peel_depth).as_deref()
                            != Some(path.as_slice())
                    {
                        continue;
                    }
                    state[res] = RoundtripLat::Known(PtrProv::RawOf {
                        root_raw: res,
                        src_ref: *src,
                        src_ty: src_def.ty,
                        pointee: peeled_pt,
                        peel_depth,
                    });
                    seeded = true;
                }
                OpKind::Copy(u) | OpKind::Move(u) => {
                    state[res] = RoundtripLat::Top;
                    prop_ops.push(RoundtripPropOp::CopyMove { res, src: *u });
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                } if fields.len() == 1 && is_single_field_wrapper(table, *ty) => {
                    state[res] = RoundtripLat::Top;
                    prop_ops.push(RoundtripPropOp::Wrap {
                        res,
                        src: fields[0],
                    });
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                } => {
                    if let Some((pt, _, true)) = ptr_info_fast(table, res_def.ty) {
                        state[res] = RoundtripLat::Top;
                        prop_ops.push(RoundtripPropOp::Unwrap {
                            res,
                            src: *base,
                            res_peeled_pt: table.peeled(pt),
                        });
                    }
                }
                _ => {}
            }
        }
    }

    RoundtripSeed {
        state,
        defs,
        prop_ops,
        seeded,
    }
}

/// Optimistic greatest-fixpoint propagation across `Copy`/`Move`, single-field `Aggregate`/`Field`,
/// and mutually-recursive block-parameter cycles (e.g. `while ... { fut.await }`).
fn solve_roundtrip_fixpoint(
    func: &Func,
    cfg: Option<&Cfg>,
    prop_ops: &[RoundtripPropOp],
    mut state: IndexVec<ValueId, RoundtripLat>,
) -> IndexVec<ValueId, Option<PtrProv>> {
    let incoming: Option<IndexVec<RBlockId, _>> =
        cfg.map(|c| c.reachable_incoming_args(func).into());
    loop {
        let mut progress = false;
        if let (Some(cfg_ref), Some(incoming)) = (cfg, incoming.as_ref()) {
            let doms = &cfg_ref.doms;
            for (block_id, block) in func.blocks.iter_enumerated().skip(1) {
                if !doms.is_reachable(block_id) || block.params.is_empty() {
                    continue;
                }
                let edges = &incoming[block_id];
                for (pos, &param) in block.params.iter().enumerate() {
                    if func.values[param].carrier != Carrier::Baseline {
                        continue;
                    }
                    let next = if edges.is_empty() {
                        RoundtripLat::Bottom
                    } else {
                        let mut acc = RoundtripLat::Top;
                        for args in edges {
                            acc = match args.get(pos) {
                                Some(&arg) if arg == param => acc,
                                Some(&arg) => acc.meet(state[arg]),
                                None => RoundtripLat::Bottom,
                            };
                        }
                        acc
                    };
                    if next != state[param] {
                        state[param] = next;
                        progress = true;
                    }
                }
            }
        }
        for prop in prop_ops {
            let (res, next) = match *prop {
                RoundtripPropOp::CopyMove { res, src } => (res, state[src]),
                RoundtripPropOp::RawCast {
                    res,
                    src,
                    to_peeled_pt,
                } => {
                    let next = match state[src] {
                        RoundtripLat::Top => RoundtripLat::Top,
                        RoundtripLat::Known(p @ PtrProv::RawOf { pointee, .. })
                            if to_peeled_pt == pointee =>
                        {
                            RoundtripLat::Known(p)
                        }
                        _ => RoundtripLat::Bottom,
                    };
                    (res, next)
                }
                RoundtripPropOp::Wrap { res, src } => {
                    let next = match state[src] {
                        RoundtripLat::Top => RoundtripLat::Top,
                        RoundtripLat::Known(PtrProv::RawOf {
                            root_raw,
                            src_ref,
                            src_ty,
                            pointee,
                            peel_depth,
                        }) => RoundtripLat::Known(PtrProv::Wrapped {
                            root_raw,
                            src_ref,
                            src_ty,
                            pointee,
                            peel_depth,
                        }),
                        _ => RoundtripLat::Bottom,
                    };
                    (res, next)
                }
                RoundtripPropOp::Unwrap {
                    res,
                    src,
                    res_peeled_pt,
                } => {
                    let next = match state[src] {
                        RoundtripLat::Top => RoundtripLat::Top,
                        RoundtripLat::Known(PtrProv::Wrapped {
                            root_raw,
                            src_ref,
                            src_ty,
                            pointee,
                            peel_depth,
                        }) if res_peeled_pt == pointee => RoundtripLat::Known(PtrProv::RawOf {
                            root_raw,
                            src_ref,
                            src_ty,
                            pointee,
                            peel_depth,
                        }),
                        _ => RoundtripLat::Bottom,
                    };
                    (res, next)
                }
            };
            if next != state[res] {
                state[res] = next;
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }

    state
        .into_iter()
        .map(|s| match s {
            RoundtripLat::Known(p) => Some(p),
            RoundtripLat::Top | RoundtripLat::Bottom => None,
        })
        .collect()
}

/// Reconstructs `[Proj::Deref, Proj::Field { field: 0, .. }, ...]` with exact `steps` field
/// projections along `js.transparent` from `from_pt`, matching the originating `RawView` path
/// depth so both the JIR interpreter and JS lowering preserve exact wrapper structure.
fn transparent_peel_path_steps(table: &TypeTable, from_pt: TypeId, steps: u8) -> Option<Vec<Proj>> {
    let mut path = Vec::with_capacity(usize::from(steps) + 1);
    path.push(Proj::Deref);
    let mut cur = from_pt;
    for _ in 0..steps {
        let tf = table.get(cur)?.js.transparent?;
        if tf.field != FieldIdx(0) {
            return None;
        }
        path.push(Proj::Field {
            field: tf.field.as_u32(),
            ty: tf.ty,
        });
        cur = tf.ty;
    }
    Some(path)
}

/// Rewrites a `raw -> ref` consumer (`Cast` or `BorrowView([Deref])`) back to a direct operation
/// on `src_ref`, preserving exact `peel_depth` field steps when seeded from a `RawView`.
fn rewrite_raw_to_ref_consumer(
    table: &TypeTable,
    src_ref: ValueId,
    src_ty: TypeId,
    pointee: TypeId,
    peel_depth: u8,
    res_ty: TypeId,
) -> Option<OpKind> {
    let (to_pt, to_mut, false) = ptr_info_fast(table, res_ty)? else {
        return None;
    };
    if table.peeled(to_pt) != pointee {
        return None;
    }
    if peel_depth == 0 {
        return Some(if src_ty == res_ty {
            OpKind::Copy(src_ref)
        } else {
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: src_ref,
                from: src_ty,
                to: res_ty,
            }
        });
    }
    let from_pt = ptr_info_fast(table, src_ty).map(|(pt, _, _)| pt)?;
    let path = transparent_peel_path_steps(table, from_pt, peel_depth)?;
    Some(OpKind::BorrowView {
        root: Root::Value(src_ref),
        path,
        mutable: to_mut,
    })
}

/// Verifies each `root_raw` family is completely non-escaping and never written/observed as a raw
/// pointer, returning the safe `(loc, replacement_kind)` rewrites for untainted roots.
fn collect_untainted_consumers(
    func: &Func,
    table: &TypeTable,
    doms: Option<&Dominators>,
    defs: &Defs,
    prov: &IndexVec<ValueId, Option<PtrProv>>,
) -> Vec<(OpLoc, OpKind)> {
    let dominates_op = |v: ValueId, use_loc: OpLoc| -> bool {
        let Some(def) = defs.get(v) else {
            return false;
        };
        match def {
            DefSite::Param { block, .. } => {
                block == use_loc.block || doms.is_some_and(|d| d.dominates(block, use_loc.block))
            }
            DefSite::Op(def_loc) => {
                if def_loc.block == use_loc.block {
                    def_loc.slot < use_loc.slot
                } else {
                    doms.is_some_and(|d| d.dominates(def_loc.block, use_loc.block))
                }
            }
        }
    };

    let mut tainted: BitSet<ValueId> = BitSet::with_capacity(func.values.len());
    let mut consumers: Vec<(OpLoc, ValueId, OpKind)> = Vec::new();
    for (b_id, block) in func.blocks.iter_enumerated() {
        for (op_loc, op_ref) in block.ops_with_loc(b_id) {
            let op = op_ref.as_op();
            op.kind.for_each_use(|used| {
                let Some(used_prov) = prov[used] else {
                    return;
                };
                let root = used_prov.root_raw();
                let res_prov = op.result.and_then(|r| prov[r]);
                let safe_use = match &op.kind {
                    OpKind::Copy(u) | OpKind::Move(u) if *u == used => res_prov == Some(used_prov),
                    OpKind::Aggregate {
                        variant: 0,
                        active_field: None,
                        fields,
                        ..
                    } if fields.len() == 1 && fields[0] == used => {
                        matches!(used_prov, PtrProv::RawOf { .. })
                            && matches!(res_prov, Some(PtrProv::Wrapped { root_raw, .. }) if root_raw == root)
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field: 0,
                    } if *base == used => {
                        matches!(used_prov, PtrProv::Wrapped { .. })
                            && matches!(res_prov, Some(PtrProv::RawOf { root_raw, .. }) if root_raw == root)
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion,
                        v: u,
                        to,
                        ..
                    } if *u == used => {
                        if res_prov == Some(used_prov) {
                            true
                        } else {
                            match (used_prov, op.result) {
                                (
                                    PtrProv::RawOf {
                                        src_ref,
                                        src_ty,
                                        pointee,
                                        peel_depth,
                                        ..
                                    },
                                    Some(res),
                                ) if func.values[res].carrier == Carrier::Baseline
                                    && dominates_op(src_ref, op_loc) =>
                                {
                                    if let Some(new_kind) = rewrite_raw_to_ref_consumer(
                                        table, src_ref, src_ty, pointee, peel_depth, *to,
                                    ) {
                                        consumers.push((op_loc, root, new_kind));
                                        true
                                    } else {
                                        false
                                    }
                                }
                                _ => false,
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(u),
                        path,
                        ..
                    } if *u == used && matches!(path.as_slice(), [Proj::Deref]) => {
                        match (used_prov, op.result) {
                            (
                                PtrProv::RawOf {
                                    src_ref,
                                    src_ty,
                                    pointee,
                                    peel_depth,
                                    ..
                                },
                                Some(res),
                            ) if func.values[res].carrier == Carrier::Baseline
                                && dominates_op(src_ref, op_loc) =>
                            {
                                let res_ty = func.values[res].ty;
                                if let Some(new_kind) = rewrite_raw_to_ref_consumer(
                                    table, src_ref, src_ty, pointee, peel_depth, res_ty,
                                ) {
                                    consumers.push((op_loc, root, new_kind));
                                    true
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        }
                    }
                    OpKind::Deref(u) if *u == used => match (used_prov, op.result) {
                        (
                            PtrProv::RawOf {
                                src_ref,
                                src_ty,
                                peel_depth: 0,
                                ..
                            },
                            Some(res),
                        ) if func.values[res].carrier == Carrier::Baseline
                            && ptr_info_fast(table, src_ty).map(|(pt, _, _)| pt)
                                == Some(func.values[res].ty)
                            && dominates_op(src_ref, op_loc) =>
                        {
                            consumers.push((op_loc, root, OpKind::Deref(src_ref)));
                            true
                        }
                        _ => false,
                    },
                    OpKind::StoreThrough { ptr, v } if *ptr == used && *v != used => {
                        match used_prov {
                            PtrProv::RawOf {
                                src_ref,
                                src_ty,
                                peel_depth: 0,
                                ..
                            } if ptr_info_fast(table, src_ty).is_some_and(|(pt, is_mut, is_raw)| {
                                !is_raw && is_mut && pt == func.values[*v].ty
                            }) && dominates_op(src_ref, op_loc) =>
                            {
                                consumers.push((
                                    op_loc,
                                    root,
                                    OpKind::StoreThrough {
                                        ptr: src_ref,
                                        v: *v,
                                    },
                                ));
                                true
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                };
                if !safe_use {
                    tainted.insert(root);
                }
            });
        }
        // Check terminator uses: only passing into a block parameter carrying the same provenance
        // is non-escaping.
        match &block.term {
            RTerm::Switch { scrut, .. } => {
                if let Some(p) = prov[*scrut] {
                    tainted.insert(p.root_raw());
                }
            }
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                if let Some(p) = prov[*v] {
                    tainted.insert(p.root_raw());
                }
            }
            _ => {}
        }
        block.term.for_each_target(|target| {
            let target_params = &func.blocks[target.block].params;
            for (pos, &arg) in target.args.iter().enumerate() {
                let Some(arg_prov) = prov[arg] else {
                    continue;
                };
                let dst_matches = target_params
                    .get(pos)
                    .is_some_and(|&dst| prov[dst] == Some(arg_prov));
                if !dst_matches {
                    tainted.insert(arg_prov.root_raw());
                }
            }
        });
    }

    consumers
        .into_iter()
        .filter(|(_, root, _)| !tainted.contains(*root))
        .map(|(loc, _, new_kind)| (loc, new_kind))
        .collect()
}

#[cfg(test)]
pub(super) fn elide_ref_raw_roundtrips(
    func: &mut Func,
    table: &TypeTable,
    cfg: &mut CfgCache,
) -> bool {
    if func.blocks.is_empty() || !has_thin_indirect_ref_to_raw_seed(func, table) {
        return false;
    }
    let (changed, _) = FuncMut::track(func, |fm| elide_ref_raw_roundtrips_seeded(fm, table, cfg));
    changed
}

pub(super) fn elide_ref_raw_roundtrips_seeded(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &mut CfgCache,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let single_block = func.blocks.len() == 1;
    let cfg_ref = if single_block {
        None
    } else {
        Some(cfg.get(func))
    };
    let doms = cfg_ref.map(|c| &c.doms);
    let seed = seed_roundtrip_lattice(func, table, doms);
    if !seed.seeded {
        return false;
    }
    let prov = solve_roundtrip_fixpoint(func, cfg_ref, &seed.prop_ops, seed.state);
    let consumers = collect_untainted_consumers(func, table, doms, &seed.defs, &prov);
    let changed = !consumers.is_empty();
    for (loc, new_kind) in consumers {
        if let Some(op_idx) = loc.plain_index() {
            if let Some(op) = func.plain_ops_mut(loc.block).get_mut(op_idx) {
                op.kind = new_kind;
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::{elide_redundant_copies, elide_ref_raw_roundtrips, CfgCache};
    use crate::jir::interns::StrId;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{
        Carrier, Func, Op, OpKind, Proj, RBlock, RBlockId, RTerm, Root, ValueDef, ValueId,
    };
    use crate::jir::semantic::{AbiSignature, CastKind, DefinitionId, ItemId, Signature};
    use crate::jir::types::{
        FieldDescriptor, FieldIdx, FieldKey, IntFacts, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, StructMeta, TransparentField, TypeDescriptor, TypeId, TypeKind,
    };
    use crate::jir::TypeTable;
    use mires_object::index_vec::IndexVec;

    fn mk_desc(id: TypeId, kind: TypeKind, size: u64, needs_clone: bool) -> TypeDescriptor {
        let shape = match kind {
            TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
            _ => JsShape::Plain,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
            js: JsFacts {
                is_indirect: needs_clone,
                needs_clone,
                shape,
                ..JsFacts::plain(id)
            },
        }
    }

    struct Track7aFixture {
        tbl: TypeTable,
        t_u32: TypeId,
        t_inner: TypeId,
        t_outer: TypeId,
        t_ref_cell: TypeId,
        t_raw_inner: TypeId,
        t_raw_mut_inner: TypeId,
        t_mut_ref_inner: TypeId,
        t_unit: TypeId,
    }

    fn build_track_7a_fixture() -> Track7aFixture {
        let mut tbl = TypeTable::new();
        let t_u32 = TypeId(1);
        let t_inner = TypeId(2);
        let t_outer = TypeId(3);
        let t_cell = TypeId(4);
        let t_ref_cell = TypeId(5);
        let t_raw_inner = TypeId(6);
        let t_raw_mut_inner = TypeId(7);
        let t_mut_ref_inner = TypeId(8);
        let t_unit = TypeId(9);

        tbl.insert(mk_desc(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        tbl.insert(mk_desc(
            t_inner,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(1),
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
        ));
        tbl.insert(mk_desc(
            t_outer,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(2),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_inner,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: t_u32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        ));
        let mut cell_desc = mk_desc(
            t_cell,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(3),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_inner,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        );
        cell_desc.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: t_inner,
        });
        cell_desc.js.peeled = t_inner;
        tbl.insert(cell_desc);
        tbl.insert(mk_desc(
            t_ref_cell,
            TypeKind::Reference {
                pointee: t_cell,
                mutable: false,
            },
            4,
            false,
        ));
        tbl.insert(mk_desc(
            t_raw_inner,
            TypeKind::RawPointer {
                pointee: t_inner,
                mutable: false,
            },
            4,
            false,
        ));
        tbl.insert(mk_desc(
            t_raw_mut_inner,
            TypeKind::RawPointer {
                pointee: t_inner,
                mutable: true,
            },
            4,
            false,
        ));
        tbl.insert(mk_desc(
            t_mut_ref_inner,
            TypeKind::Reference {
                pointee: t_inner,
                mutable: true,
            },
            4,
            false,
        ));
        tbl.insert(mk_desc(t_unit, TypeKind::Tuple(vec![]), 0, false));
        Track7aFixture {
            tbl,
            t_u32,
            t_inner,
            t_outer,
            t_ref_cell,
            t_raw_inner,
            t_raw_mut_inner,
            t_mut_ref_inner,
            t_unit,
        }
    }

    fn assert_track_7a_disjoint_field_cases(
        fx: &Track7aFixture,
        fresh_cache: &mut super::FreshOwnedTypeCache,
    ) {
        let mk_val = |ty| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        // 1. Positive: disjoint `OpKind::Field` of fresh-owned `Aggregate` turns `Copy(field)` -> `Move(field)`.
        let mut f_pos = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![fx.t_u32],
                result: fx.t_inner,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                mk_val(fx.t_u32),
                mk_val(fx.t_inner),
                mk_val(fx.t_outer),
                mk_val(fx.t_inner),
                mk_val(fx.t_inner),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: fx.t_inner,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(0)],
                        },
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: fx.t_outer,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(1), ValueId(0)],
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(2),
                            variant: None,
                            field: 0,
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Copy(ValueId(3)),
                    },
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        };
        let mut cfg = CfgCache::new();
        assert!(elide_redundant_copies(
            &mut f_pos,
            &fx.tbl,
            &mut cfg,
            fresh_cache
        ));
        assert!(matches!(
            f_pos.blocks[RBlockId(0)].plain_ops[3].kind,
            OpKind::Move(ValueId(3))
        ));

        // 2. Negative: projecting the same cloning field twice disqualifies `disjoint_field_ok`.
        let mut f_neg = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![fx.t_u32],
                result: fx.t_outer,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                mk_val(fx.t_u32),
                mk_val(fx.t_inner),
                mk_val(fx.t_outer),
                mk_val(fx.t_inner),
                mk_val(fx.t_inner),
                mk_val(fx.t_inner),
                mk_val(fx.t_inner),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: fx.t_inner,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(0)],
                        },
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: fx.t_outer,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(1), ValueId(0)],
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(2),
                            variant: None,
                            field: 0,
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(2),
                            variant: None,
                            field: 0,
                        },
                    },
                    Op {
                        result: Some(ValueId(5)),
                        origin: OriginId(0),
                        kind: OpKind::Copy(ValueId(3)),
                    },
                    Op {
                        result: Some(ValueId(6)),
                        origin: OriginId(0),
                        kind: OpKind::Copy(ValueId(4)),
                    },
                ],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };
        let mut cfg = CfgCache::new();
        assert!(!elide_redundant_copies(
            &mut f_neg,
            &fx.tbl,
            &mut cfg,
            fresh_cache
        ));
    }

    #[test]
    fn v7_track_7a_disjoint_field_fresh_owned_and_cell_raw_roundtrip() {
        let fx = build_track_7a_fixture();
        let mut fresh_cache = super::FreshOwnedTypeCache::default();
        assert_track_7a_disjoint_field_cases(&fx, &mut fresh_cache);

        let mk_val = |ty| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        // 3. `elide_ref_raw_roundtrips`: `&Cell<Struct>` (`RawView([Deref, Field(0)]) -> Cast(PtrToPtr) -> BorrowView([Deref]) -> StoreThrough`).
        let mut f_cell = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 102,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![fx.t_ref_cell, fx.t_inner],
                result: fx.t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                mk_val(fx.t_ref_cell),
                mk_val(fx.t_inner),
                mk_val(fx.t_raw_inner),
                mk_val(fx.t_raw_mut_inner),
                mk_val(fx.t_mut_ref_inner),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::RawView {
                            root: Root::Value(ValueId(0)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: fx.t_inner,
                                },
                            ],
                            mutable: false,
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: fx.t_raw_inner,
                            to: fx.t_raw_mut_inner,
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(3)),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::StoreThrough {
                            ptr: ValueId(4),
                            v: ValueId(1),
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };
        let mut cfg = CfgCache::new();
        assert!(elide_ref_raw_roundtrips(&mut f_cell, &fx.tbl, &mut cfg));
        assert!(
            matches!(
                &f_cell.blocks[RBlockId(0)].plain_ops[2].kind,
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path,
                    mutable: true,
                } if path.as_slice() == [Proj::Deref, Proj::Field { field: 0, ty: fx.t_inner }]
            ),
            "expected BorrowView(raw) to rewrite to transparent-peeled BorrowView(&Cell): {:?}",
            f_cell.blocks[RBlockId(0)].plain_ops[2].kind
        );
    }

    #[test]
    fn elide_ref_raw_roundtrips_skips_cfg_when_no_thin_indirect_seed() {
        let t_u32 = TypeId(1);
        let t_raw_const = TypeId(2);
        let t_raw_mut = TypeId(3);
        let mut tbl = TypeTable::new();
        tbl.insert(mk_desc(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        tbl.insert(mk_desc(
            t_raw_const,
            TypeKind::RawPointer {
                pointee: t_u32,
                mutable: false,
            },
            8,
            false,
        ));
        tbl.insert(mk_desc(
            t_raw_mut,
            TypeKind::RawPointer {
                pointee: t_u32,
                mutable: true,
            },
            8,
            false,
        ));
        let mut func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            sig: Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![t_raw_const],
                result: t_raw_mut,
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: t_raw_const,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_raw_mut,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_raw_const,
                        to: t_raw_mut,
                    },
                }],
                term: RTerm::Return(Some(ValueId(1))),
            }]),
        };
        let mut cfg = CfgCache::new();
        assert!(!elide_ref_raw_roundtrips(&mut func, &tbl, &mut cfg));
        assert!(
            cfg.get_cached().is_none(),
            "Cfg::of must not be constructed when no thin-indirect ref->raw seed exists"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies field-only copy narrowing across call barriers, mixed escaping/read-only fields, and fail-closed escapes"
    )]
    fn narrow_field_only_copy_eliminates_unused_upper_slice_across_call_barrier() {
        use mires_object::jir::semantic::{CallSemantic, DropGlue, ItemId};
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, FloatWidth, IntWidth, JsFacts, JsShape,
            LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor,
        };
        use std::num::NonZeroU64;

        let t_f64 = TypeId(1);
        let t_arr2 = TypeId(2);
        let t_aabb = TypeId(3);
        let t_unit = TypeId(4);
        let t_usize = TypeId(5);
        let t_ref_f64 = TypeId(6);

        let mut tbl = TypeTable::new();
        tbl.insert(mk_desc(t_f64, TypeKind::Float(FloatWidth::F64), 8, false));
        tbl.insert(mk_desc(
            t_arr2,
            TypeKind::Array {
                element: t_f64,
                length: 2,
            },
            16,
            true,
        ));
        let mut aabb_fields = IndexVec::new();
        aabb_fields.push(FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_arr2,
            offset: 0,
        });
        aabb_fields.push(FieldDescriptor {
            key: FieldKey::Index(1),
            ty: t_arr2,
            offset: 16,
        });
        tbl.insert(TypeDescriptor {
            id: t_aabb,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 500,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: aabb_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_aabb)
            },
        });
        tbl.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        tbl.insert(mk_desc(
            t_usize,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        tbl.insert(TypeDescriptor {
            id: t_ref_f64,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_f64,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(t_ref_f64)
            },
        });

        let mk_val = |ty| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let barrier_callee = crate::jir::repr::RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 999,
                },
                instantiation: 0,
            },
            link_name: mires_object::jir::StrId(1),
        };

        // 1. `%c = Copy(%d)` across a call barrier where only `.lower` (field 0) is returned and
        //    `.upper` (field 1) is unused: must eliminate `Copy(%d)` and NEVER clone `.upper`.
        let mut f1 = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 501,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_aabb],
                result: t_arr2,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![mk_val(t_aabb), mk_val(t_aabb), mk_val(t_arr2)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Copy(ValueId(0)),
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: barrier_callee,
                            args: Vec::new(),
                            track_caller: mires_object::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(1),
                            variant: None,
                            field: 0,
                        },
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Drop {
                            root: Root::Value(ValueId(1)),
                            path: Vec::new(),
                            glue: DropGlue::None,
                        },
                    },
                ],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };
        f1.verify(&tbl).expect("f1 valid before DCE");
        let mut witnesses = Vec::new();
        assert!(crate::opt::dce::run_with(
            &mut f1,
            &tbl,
            &crate::opt::dce::Options::default(),
            &mut witnesses,
        ));
        f1.verify(&tbl).expect("f1 valid after DCE");
        let ops1 = &f1.blocks[RBlockId(0)].plain_ops;
        assert!(
            !ops1
                .iter()
                .any(|op| matches!(op.kind, OpKind::Copy(s) if f1.values[s].ty == t_aabb)),
            "whole-AABB Copy must be eliminated: {ops1:?}"
        );
        assert!(
            !ops1
                .iter()
                .any(|op| matches!(op.kind, OpKind::Field { field: 1, .. })),
            "unused .upper (field 1) must never be read or cloned: {ops1:?}"
        );
        assert_eq!(
            ops1.iter()
                .filter(|op| matches!(op.kind, OpKind::Copy(s) if f1.values[s].ty == t_arr2))
                .count(),
            1,
            "only used .lower (field 0) should be cloned once: {ops1:?}"
        );

        // 2. Both `.lower` (returned/escaped) and `.upper` (read-only BorrowView -> Deref before
        //    any barrier): Round 1 narrows `Copy(%d)` into per-field copies, Round 2 elides
        //    `.upper`'s read-only Copy!
        let mut f2 = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 502,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_aabb, t_usize],
                result: t_arr2,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                mk_val(t_aabb),
                mk_val(t_usize),
                mk_val(t_aabb),
                mk_val(t_ref_f64),
                mk_val(t_f64),
                mk_val(t_arr2),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Copy(ValueId(0)),
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(2)),
                            path: vec![
                                Proj::Field {
                                    field: 1,
                                    ty: t_arr2,
                                },
                                Proj::Index(ValueId(1)),
                            ],
                            mutable: false,
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Deref(ValueId(3)),
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: barrier_callee,
                            args: vec![ValueId(4)],
                            track_caller: mires_object::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    },
                    Op {
                        result: Some(ValueId(5)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(2),
                            variant: None,
                            field: 0,
                        },
                    },
                ],
                term: RTerm::Return(Some(ValueId(5))),
            }]),
        };
        f2.verify(&tbl).expect("f2 valid before DCE");
        assert!(crate::opt::dce::run_with(
            &mut f2,
            &tbl,
            &crate::opt::dce::Options::default(),
            &mut witnesses,
        ));
        f2.verify(&tbl).expect("f2 valid after DCE");
        let ops2 = &f2.blocks[RBlockId(0)].plain_ops;
        assert!(
            !ops2
                .iter()
                .any(|op| matches!(op.kind, OpKind::Copy(s) if f2.values[s].ty == t_aabb)),
            "whole-AABB Copy must be eliminated in mixed escape/read-only case: {ops2:?}"
        );
        assert_eq!(
            ops2.iter()
                .filter(|op| matches!(op.kind, OpKind::Copy(s) if f2.values[s].ty == t_arr2))
                .count(),
            1,
            "read-only .upper copy must be elided on subsequent round, leaving only .lower's Copy: {ops2:?}"
        );

        // 3. Single moved `Field` (`Move(%x)`) across a non-cyclic edge: narrows via `Move(%copy_0)`.
        let mut f3 = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 503,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_aabb],
                result: t_arr2,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                mk_val(t_aabb),
                mk_val(t_aabb),
                mk_val(t_arr2),
                mk_val(t_arr2),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Copy(ValueId(0)),
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(1),
                            variant: None,
                            field: 0,
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Move(ValueId(2)),
                    },
                ],
                term: RTerm::Return(Some(ValueId(3))),
            }]),
        };
        f3.verify(&tbl).expect("f3 valid before DCE");
        assert!(crate::opt::dce::run_with(
            &mut f3,
            &tbl,
            &crate::opt::dce::Options::default(),
            &mut witnesses,
        ));
        f3.verify(&tbl).expect("f3 valid after DCE");
        let ops3 = &f3.blocks[RBlockId(0)].plain_ops;
        assert!(
            !ops3
                .iter()
                .any(|op| matches!(op.kind, OpKind::Copy(s) if f3.values[s].ty == t_aabb)),
            "sole moved field must narrow cleanly without whole-AABB Copy: {ops3:?}"
        );

        // 4. Negative fail-closed cases:
        //    (a) whole `%c` escapes to Return -> must NOT narrow
        let mut f_neg_escape = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 504,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_aabb],
                result: t_aabb,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![mk_val(t_aabb), mk_val(t_aabb)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Copy(ValueId(0)),
                }],
                term: RTerm::Return(Some(ValueId(1))),
            }]),
        };
        let mut cfg = CfgCache::new();
        let mut fresh = super::FreshOwnedTypeCache::default();
        assert!(!elide_redundant_copies(
            &mut f_neg_escape,
            &tbl,
            &mut cfg,
            &mut fresh
        ));

        //    (b) multi-read field where one `Field` result is moved -> must NOT narrow
        let mut f_neg_multi_move = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 505,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_aabb],
                result: t_arr2,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                mk_val(t_aabb),
                mk_val(t_aabb),
                mk_val(t_arr2),
                mk_val(t_arr2),
                mk_val(t_arr2),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Copy(ValueId(0)),
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: barrier_callee,
                            args: Vec::new(),
                            track_caller: mires_object::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(1),
                            variant: None,
                            field: 0,
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(1),
                            variant: None,
                            field: 0,
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Move(ValueId(2)),
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: barrier_callee,
                            args: vec![ValueId(3)],
                            track_caller: mires_object::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    },
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        };
        f_neg_multi_move
            .verify(&tbl)
            .expect("f_neg_multi_move valid");
        let mut cfg2 = CfgCache::new();
        assert!(
            !elide_redundant_copies(&mut f_neg_multi_move, &tbl, &mut cfg2, &mut fresh),
            "multi-read moved field must fail closed without narrowing"
        );
    }
}
