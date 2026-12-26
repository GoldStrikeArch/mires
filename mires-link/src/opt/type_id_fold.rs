//! Always-on compile-time `TypeId::of` constant folding and dead-branch pruning.
//!
//! Crates such as `nalgebra` (`SVD::use_special_always_ordered_svd2`, `blas_uninit`, `Dim::is`,
//! `Matrix::try_cast_ref`) use `if TypeId::of::<A>() == TypeId::of::<B>()` to guard type-specific
//! `transmute_copy` / pointer casts whose inactive branch is statically dead for the monomorphized
//! types. Neither rustc MIR const-prop (because `GlobalAlloc::TypeId` carries pointer provenance)
//! nor per-function dev lowering folds these comparisons, leaving dead transmutes and invalid
//! pointer casts live in the CFG.
//!
//! This Stage A pass runs unconditionally across `dev`, `release-size`, and `release-speed` right
//! after `build_funcs` (before `str_provenance`, `byte_views`, `heap`, and JS lowering):
//! 1. Summarizes strictly pure, effect-free 0-arg functions returning a constant `TypeId` (such as
//!    `core::any::TypeId::of::<T>()`) or constant `bool` (such as `Dim::is::<D>()` and
//!    `SVD::use_special_always_ordered_svd2()`).
//! 2. Folds `core::intrinsics::type_id_eq`, `<TypeId as PartialEq>::eq`/`ne`, `Transmute` from a
//!    constant `TypeId` to `u128`, and boolean/integer comparisons over folded constants (both in
//!    `plain_ops` and inside `RTerm::Invoke`).
//! 3. Runs `dce::prune_constant_cfg` whenever a function changes, deleting dead branches and their
//!    unreachable transmutes/callees while keeping every reachable invalid cast fail-closed.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{
    CellId, Func, FuncStage, Op, OpKind, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, ConstTree, GlobalReference, StandardOperation,
    UnaryOp,
};
use mires_object::jir::types::{IntWidth, TypeId, TypeKind, TypeTable};

use crate::item::{JsName, LinkItem};
use crate::opt::dce;

/// Maximum whole-program bottom-up fixpoint rounds for pure 0-arg `TypeId` / `bool` summaries.
const MAX_WHOLE_PROGRAM_ROUNDS: usize = 6;

/// Maximum per-function local constant propagation rounds.
const MAX_LOCAL_ROUNDS: usize = 8;

/// Extracts `(type_id, 128_bit_hash)` from a constant `TypeId` tree.
///
/// Matches `core::any::TypeId`'s representation as nested single-field aggregates around 4
/// pointer-sized words — either all 4 carrying `GlobalReference::Type(ty)` provenance (rustc
/// <= 1.99) or `GlobalReference::Type(ty)` on word 0 followed by raw `ConstTree::Address` hash
/// words on words 1..4 (rustc 1.102+) — as well as a direct single `GlobalReference::Type(ty)`
/// leaf.
pub(crate) fn extract_const_type_id(tree: &ConstTree) -> Option<(TypeId, u128)> {
    let mut cur = tree;
    loop {
        match cur {
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                ..
            } => return Some((*ty, ty.0)),
            ConstTree::Aggregate(fields) if fields.len() == 1 => {
                cur = &fields[0];
            }
            ConstTree::Variant { fields, .. } if fields.len() == 1 => {
                cur = &fields[0];
            }
            ConstTree::Aggregate(fields) if fields.len() == 4 => {
                let mut target_ty: Option<TypeId> = None;
                let mut bits = 0u128;
                for (i, field) in fields.iter().enumerate() {
                    let offset = match field {
                        ConstTree::Global {
                            target: GlobalReference::Type(ty),
                            offset,
                        } => {
                            if let Some(prev) = target_ty {
                                if prev != *ty {
                                    return None;
                                }
                            } else {
                                target_ty = Some(*ty);
                            }
                            *offset
                        }
                        ConstTree::Address(offset) if i > 0 && target_ty.is_some() => *offset,
                        _ => return None,
                    };
                    bits |= u128::from(offset as u32) << (i * 32);
                }
                return Some((target_ty?, bits));
            }
            _ => return None,
        }
    }
}

/// Extracts `(type_id, 128_bit_hash)` from a promoted constant reference `&TypeId`.
fn extract_const_type_id_ref(tree: &ConstTree) -> Option<(TypeId, u128)> {
    match tree {
        ConstTree::Reference(inner) => extract_const_type_id(inner),
        _ => None,
    }
}

/// Returns `true` if `tree` contains any `GlobalReference::Type(_)` chunk.
fn const_tree_has_type_id(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Global {
            target: GlobalReference::Type(_),
            ..
        } => true,
        ConstTree::Reference(inner) => const_tree_has_type_id(inner),
        ConstTree::Aggregate(fields) | ConstTree::Variant { fields, .. } => {
            fields.iter().any(const_tree_has_type_id)
        }
        _ => false,
    }
}

/// Fast-path scan: returns `true` only if `func` mentions a `TypeId` constant, intrinsic,
/// `core` `TypeId` comparison helper, or any summarized `TypeId`/`bool` helper.
fn func_mentions_type_id(
    func: &Func,
    table: &BTreeMap<JsName, LinkItem>,
    interns: &Interns,
    const_type_id_fns: &BTreeMap<JsName, (TypeId, u128)>,
    const_bool_fns: &BTreeMap<JsName, bool>,
) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(tree) if const_tree_has_type_id(tree) => return true,
                OpKind::Intrinsic { name, .. }
                    if matches!(interns.str(*name), Some("type_id" | "type_id_eq")) =>
                {
                    return true;
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic,
                    ..
                } => {
                    if let Some(callee_name) = interns.str(*link_name) {
                        if const_type_id_fns.contains_key(callee_name)
                            || const_bool_fns.contains_key(callee_name)
                            || classify_core_type_id_cmp(semantic, table, callee_name).is_some()
                        {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Fast-path scan: returns `true` only if at least one live function mentions a `TypeId` constant,
/// intrinsic, or `core` `TypeId` comparison helper.
fn program_uses_type_id<S>(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, crate::jir::decline::Decline>>,
) -> bool {
    let empty_tid = BTreeMap::new();
    let empty_bool = BTreeMap::new();
    for name in live {
        let Some(Ok(func)) = funcs.get(name) else {
            continue;
        };
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        if func_mentions_type_id(func, table, interns, &empty_tid, &empty_bool) {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CoreTypeIdCmp {
    /// `core::intrinsics::type_id_eq(a: TypeId, b: TypeId) -> bool`
    ValEq,
    /// `<core::any::TypeId as core::cmp::PartialEq>::eq(&a, &b) -> bool`
    RefEq,
    /// `<core::any::TypeId as core::cmp::PartialEq>::ne(&a, &b) -> bool`
    RefNe,
}

/// Identifies `core`'s `TypeId` equality helpers strictly from canonical rustc-emitted
/// [`StandardOperation`] tags on the call site or callee body (zero `debug_path` or crate-name
/// substring matching).
fn classify_core_type_id_cmp(
    semantic: &CallSemantic,
    table: &BTreeMap<JsName, LinkItem>,
    link_name: &str,
) -> Option<CoreTypeIdCmp> {
    let op = semantic
        .standard()
        .or_else(|| match table.get(link_name)?.jir.semantic()? {
            BodySemantic::Standard(op) => Some(op),
            _ => None,
        })?;
    match op {
        StandardOperation::TypeIdEq => Some(CoreTypeIdCmp::ValEq),
        StandardOperation::TypeIdPartialEq => Some(CoreTypeIdCmp::RefEq),
        StandardOperation::TypeIdPartialNe => Some(CoreTypeIdCmp::RefNe),
        _ => None,
    }
}

/// Identifies local cells that are written at most once and never mutably borrowed or raw-viewed.
fn collect_immutable_single_write_cells(func: &Func) -> BTreeSet<CellId> {
    let mut writes: BTreeMap<CellId, usize> = BTreeMap::new();
    let mut disqualified: BTreeSet<CellId> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell, .. } => {
                    *writes.entry(*cell).or_default() += 1;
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
                    disqualified.insert(*cell);
                }
                _ => {}
            }
        }
    }
    writes
        .into_iter()
        .filter_map(|(cell, count)| (count == 1 && !disqualified.contains(&cell)).then_some(cell))
        .collect()
}

struct LocalFacts {
    val_tid: BTreeMap<ValueId, (TypeId, u128)>,
    ref_tid: BTreeMap<ValueId, (TypeId, u128)>,
    val_int: BTreeMap<ValueId, (u128, IntWidth)>,
}

fn func_mentions_foldable(
    func: &Func,
    table: &BTreeMap<JsName, LinkItem>,
    interns: &Interns,
    const_type_id_fns: &BTreeMap<JsName, (TypeId, u128)>,
    const_bool_fns: &BTreeMap<JsName, bool>,
    const_int_fns: &BTreeMap<JsName, (u128, IntWidth)>,
) -> (bool, bool) {
    let mut mentions_tid = false;
    let mut has_switch = false;
    let mut calls_const_int = false;
    for block in &func.blocks {
        if matches!(block.term, RTerm::Switch { .. }) {
            has_switch = true;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(tree) if const_tree_has_type_id(tree) => {
                    mentions_tid = true;
                }
                OpKind::Intrinsic { name, .. }
                    if matches!(interns.str(*name), Some("type_id" | "type_id_eq")) =>
                {
                    mentions_tid = true;
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic,
                    args,
                    ..
                } => {
                    if let Some(callee_name) = interns.str(*link_name) {
                        if const_type_id_fns.contains_key(callee_name)
                            || const_bool_fns.contains_key(callee_name)
                            || classify_core_type_id_cmp(semantic, table, callee_name).is_some()
                        {
                            mentions_tid = true;
                        } else if args.is_empty() && const_int_fns.contains_key(callee_name) {
                            calls_const_int = true;
                        }
                    }
                }
                _ => {}
            }
            if mentions_tid {
                return (true, true);
            }
        }
    }
    (false, has_switch && calls_const_int)
}

fn collect_local_facts(
    func: &Func,
    interns: &Interns,
    const_type_id_fns: &BTreeMap<JsName, (TypeId, u128)>,
    const_bool_fns: &BTreeMap<JsName, bool>,
    const_int_fns: &BTreeMap<JsName, (u128, IntWidth)>,
) -> LocalFacts {
    let table = &interns.types;
    let immut_cells = collect_immutable_single_write_cells(func);
    let mut val_tid: BTreeMap<ValueId, (TypeId, u128)> = BTreeMap::new();
    let mut ref_tid: BTreeMap<ValueId, (TypeId, u128)> = BTreeMap::new();
    let mut val_int: BTreeMap<ValueId, (u128, IntWidth)> = BTreeMap::new();
    let mut cell_tid: BTreeMap<CellId, (TypeId, u128)> = BTreeMap::new();
    let mut cell_int: BTreeMap<CellId, (u128, IntWidth)> = BTreeMap::new();

    // Collect incoming edges for each block so constant-valued block parameters propagate.
    let mut incoming: BTreeMap<RBlockId, Vec<Vec<ValueId>>> = BTreeMap::new();
    for block in &func.blocks {
        for (target, args) in block.term.edges() {
            incoming.entry(target).or_default().push(args.to_vec());
        }
    }

    for _ in 0..MAX_LOCAL_ROUNDS {
        let before =
            val_tid.len() + ref_tid.len() + val_int.len() + cell_tid.len() + cell_int.len();

        // Propagate block parameters whose every incoming edge passes the same constant.
        for (block_id, block) in func.blocks.iter_enumerated() {
            if block.params.is_empty() {
                continue;
            }
            let Some(edges) = incoming.get(&block_id) else {
                continue;
            };
            if edges.is_empty() {
                continue;
            }
            for (idx, &param) in block.params.iter().enumerate() {
                if !val_int.contains_key(&param) {
                    let mut agreed: Option<(u128, IntWidth)> = None;
                    let mut all_match = true;
                    for edge in edges {
                        let Some(&arg) = edge.get(idx) else {
                            all_match = false;
                            break;
                        };
                        if arg == param {
                            continue;
                        }
                        let Some(&c) = val_int.get(&arg) else {
                            all_match = false;
                            break;
                        };
                        if let Some(prev) = agreed {
                            if prev != c {
                                all_match = false;
                                break;
                            }
                        } else {
                            agreed = Some(c);
                        }
                    }
                    if all_match {
                        if let Some(c) = agreed {
                            val_int.insert(param, c);
                        }
                    }
                }
                if !val_tid.contains_key(&param) {
                    let mut agreed: Option<(TypeId, u128)> = None;
                    let mut all_match = true;
                    for edge in edges {
                        let Some(&arg) = edge.get(idx) else {
                            all_match = false;
                            break;
                        };
                        if arg == param {
                            continue;
                        }
                        let Some(&t) = val_tid.get(&arg) else {
                            all_match = false;
                            break;
                        };
                        if let Some(prev) = agreed {
                            if prev != t {
                                all_match = false;
                                break;
                            }
                        } else {
                            agreed = Some(t);
                        }
                    }
                    if all_match {
                        if let Some(t) = agreed {
                            val_tid.insert(param, t);
                        }
                    }
                }
            }
        }

        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::CellStore { cell, v } = &op.kind {
                    if immut_cells.contains(cell) {
                        if let Some(&t) = val_tid.get(v) {
                            cell_tid.insert(*cell, t);
                        }
                        if let Some(&c) = val_int.get(v) {
                            cell_int.insert(*cell, c);
                        }
                    }
                    continue;
                }
                let Some(result) = op.result else {
                    continue;
                };
                match &op.kind {
                    OpKind::Const(tree) => {
                        if let ConstTree::Scalar { bits, width } = tree {
                            val_int.insert(result, (*bits, *width));
                        } else if let Some(tid) = extract_const_type_id(tree) {
                            val_tid.insert(result, tid);
                        } else if let Some(tid) = extract_const_type_id_ref(tree) {
                            ref_tid.insert(result, tid);
                        }
                    }
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if let Some(&t) = val_tid.get(src) {
                            val_tid.insert(result, t);
                        }
                        if let Some(&t) = ref_tid.get(src) {
                            ref_tid.insert(result, t);
                        }
                        if let Some(&c) = val_int.get(src) {
                            val_int.insert(result, c);
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        if let Some(&t) = cell_tid.get(cell) {
                            val_tid.insert(result, t);
                        }
                        if let Some(&c) = cell_int.get(cell) {
                            val_int.insert(result, c);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path,
                        mutable: false,
                    } if path.is_empty() => {
                        if let Some(&t) = cell_tid.get(cell) {
                            ref_tid.insert(result, t);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if path.is_empty() => {
                        if let Some(&t) = val_tid.get(src) {
                            ref_tid.insert(result, t);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if path.as_slice() == [mires_jir_ssa::repr::Proj::Deref] => {
                        if let Some(&t) = ref_tid.get(src) {
                            ref_tid.insert(result, t);
                        }
                    }
                    OpKind::Deref(ptr) => {
                        if let Some(&t) = ref_tid.get(ptr) {
                            val_tid.insert(result, t);
                        }
                    }
                    OpKind::Intrinsic {
                        name, types, args, ..
                    } => match interns.str(*name) {
                        Some("type_id") => {
                            if let Some(&ty) = types.first() {
                                val_tid.insert(result, (ty, ty.0));
                            }
                        }
                        Some("type_id_eq") if args.len() == 2 => {
                            if let (Some(&(_, a)), Some(&(_, b))) =
                                (val_tid.get(&args[0]), val_tid.get(&args[1]))
                            {
                                val_int.insert(result, (u128::from(a == b), IntWidth::W8));
                            }
                        }
                        _ => {}
                    },
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v,
                        to,
                        ..
                    } => {
                        if let Some(&(_, bits)) = val_tid.get(v) {
                            if table.int_info(*to).is_some_and(|(_, b)| b == 128) {
                                val_int.insert(result, (bits, IntWidth::W128));
                            }
                        }
                    }
                    OpKind::Unary {
                        op: UnaryOp::Not,
                        v,
                        ty,
                    } => {
                        if matches!(table.get(*ty).map(|d| &d.kind), Some(TypeKind::Bool)) {
                            if let Some(&(bits, _)) = val_int.get(v) {
                                val_int.insert(result, (u128::from(bits == 0), IntWidth::W8));
                            }
                        }
                    }
                    OpKind::Binary { op: bin, l, r, ty } => {
                        if let Some(folded) = eval_const_binary(table, *bin, *ty, &val_int, *l, *r)
                        {
                            val_int.insert(result, folded);
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } => {
                        if let Some(callee_name) = interns.str(*link_name) {
                            if args.is_empty() {
                                if let Some(&t) = const_type_id_fns.get(callee_name) {
                                    val_tid.insert(result, t);
                                } else if let Some(&b) = const_bool_fns.get(callee_name) {
                                    val_int.insert(result, (u128::from(b), IntWidth::W8));
                                } else if let Some(&c) = const_int_fns.get(callee_name) {
                                    val_int.insert(result, c);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let after = val_tid.len() + ref_tid.len() + val_int.len() + cell_tid.len() + cell_int.len();
        if after == before {
            break;
        }
    }

    LocalFacts {
        val_tid,
        ref_tid,
        val_int,
    }
}

fn eval_const_binary(
    table: &TypeTable,
    op: BinaryOp,
    ty: TypeId,
    val_int: &BTreeMap<ValueId, (u128, IntWidth)>,
    l: ValueId,
    r: ValueId,
) -> Option<(u128, IntWidth)> {
    let (&(lb, lwidth), &(rb, rwidth)) = (val_int.get(&l)?, val_int.get(&r)?);
    let is_bool = matches!(table.get(ty).map(|d| &d.kind), Some(TypeKind::Bool));
    let int_info = table.int_info(ty);
    if !is_bool && int_info.is_none() {
        return None;
    }
    let is_unsigned = int_info.is_some_and(|(signed, _)| !signed);
    let lv = lwidth.truncate(lb);
    let rv = rwidth.truncate(rb);
    match op {
        BinaryOp::Eq => Some((u128::from(lv == rv), IntWidth::W8)),
        BinaryOp::Ne => Some((u128::from(lv != rv), IntWidth::W8)),
        BinaryOp::Lt if is_unsigned => Some((u128::from(lv < rv), IntWidth::W8)),
        BinaryOp::Le if is_unsigned => Some((u128::from(lv <= rv), IntWidth::W8)),
        BinaryOp::Gt if is_unsigned => Some((u128::from(lv > rv), IntWidth::W8)),
        BinaryOp::Ge if is_unsigned => Some((u128::from(lv >= rv), IntWidth::W8)),
        BinaryOp::BitAnd if is_bool => Some((u128::from((lv != 0) && (rv != 0)), IntWidth::W8)),
        BinaryOp::BitOr if is_bool => Some((u128::from((lv != 0) || (rv != 0)), IntWidth::W8)),
        _ => None,
    }
}

/// Checks whether an op is strictly effect-free (cannot panic, throw, mutate external memory, or
/// invoke an arbitrary callee) so a 0-arg function containing only such ops can be safely
/// summarized to a compile-time `TypeId`, `bool`, or scalar integer.
fn is_pure_summary_op(
    op: &Op,
    interns: &Interns,
    const_type_id_fns: &BTreeMap<JsName, (TypeId, u128)>,
    const_bool_fns: &BTreeMap<JsName, bool>,
    const_int_fns: &BTreeMap<JsName, (u128, IntWidth)>,
) -> bool {
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { mutable: false, .. }
        | OpKind::Deref(_)
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. } => true,
        OpKind::Drop { glue, .. } => matches!(glue, mires_object::jir::semantic::DropGlue::None),
        OpKind::Intrinsic { name, .. } => {
            matches!(interns.str(*name), Some("type_id" | "type_id_eq"))
        }
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            ..
        } if args.is_empty() => interns.str(*link_name).is_some_and(|callee| {
            const_type_id_fns.contains_key(callee)
                || const_bool_fns.contains_key(callee)
                || const_int_fns.contains_key(callee)
        }),
        _ => false,
    }
}

/// Summarizes a strictly pure 0-arg function whose entry block reaches a `Return(Some(v))` along
/// an acyclic chain of unconditional `Goto`s to a constant `TypeId`, `bool`, or scalar integer.
fn summarize_pure_zero_arg(
    func: &Func,
    interns: &Interns,
    const_type_id_fns: &BTreeMap<JsName, (TypeId, u128)>,
    const_bool_fns: &BTreeMap<JsName, bool>,
    const_int_fns: &BTreeMap<JsName, (u128, IntWidth)>,
) -> Option<PureSummary> {
    if !func.params().is_empty() || func.blocks.is_empty() {
        return None;
    }
    let table = &interns.types;
    let mut visited = BTreeSet::new();
    let mut cur = RBlockId(0);
    let ret_val = loop {
        if !visited.insert(cur) {
            return None;
        }
        let block = func.blocks.get(cur)?;
        for op in &block.plain_ops {
            if !is_pure_summary_op(
                op,
                interns,
                const_type_id_fns,
                const_bool_fns,
                const_int_fns,
            ) {
                return None;
            }
        }
        match &block.term {
            RTerm::Goto(target) => cur = target.block,
            RTerm::Return(Some(v)) => break *v,
            _ => return None,
        }
    };
    let facts = collect_local_facts(
        func,
        interns,
        const_type_id_fns,
        const_bool_fns,
        const_int_fns,
    );
    if let Some(&tid) = facts.val_tid.get(&ret_val) {
        return Some(PureSummary::TypeId(tid));
    }
    if matches!(
        table.get(func.sig.result).map(|d| &d.kind),
        Some(TypeKind::Bool)
    ) {
        if let Some(&(bits, _)) = facts.val_int.get(&ret_val) {
            return Some(PureSummary::Bool(bits != 0));
        }
    }
    if table.int_info(func.sig.result).is_some() {
        if let Some(&(bits, width)) = facts.val_int.get(&ret_val) {
            return Some(PureSummary::Int(bits, width));
        }
    }
    None
}

enum PureSummary {
    TypeId((TypeId, u128)),
    Bool(bool),
    Int(u128, IntWidth),
}

/// Evaluates whether a single op can be folded to a `ConstTree::Scalar` using `facts` and pure
/// summaries.
fn try_fold_op(
    op: &Op,
    table: &BTreeMap<JsName, LinkItem>,
    interns: &Interns,
    facts: &LocalFacts,
    const_bool_fns: &BTreeMap<JsName, bool>,
) -> Option<ConstTree> {
    let _ = op.result?;
    let ty_table = &interns.types;
    match &op.kind {
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            semantic,
            args,
            ..
        } => {
            let callee_name = interns.str(*link_name)?;
            if args.is_empty() {
                if let Some(&b) = const_bool_fns.get(callee_name) {
                    return Some(ConstTree::Scalar {
                        bits: u128::from(b),
                        width: IntWidth::W8,
                    });
                }
            }
            if args.len() == 2 {
                match classify_core_type_id_cmp(semantic, table, callee_name)? {
                    CoreTypeIdCmp::ValEq => {
                        let (_, a) = *facts.val_tid.get(&args[0])?;
                        let (_, b) = *facts.val_tid.get(&args[1])?;
                        return Some(ConstTree::Scalar {
                            bits: u128::from(a == b),
                            width: IntWidth::W8,
                        });
                    }
                    CoreTypeIdCmp::RefEq => {
                        let (_, a) = *facts.ref_tid.get(&args[0])?;
                        let (_, b) = *facts.ref_tid.get(&args[1])?;
                        return Some(ConstTree::Scalar {
                            bits: u128::from(a == b),
                            width: IntWidth::W8,
                        });
                    }
                    CoreTypeIdCmp::RefNe => {
                        let (_, a) = *facts.ref_tid.get(&args[0])?;
                        let (_, b) = *facts.ref_tid.get(&args[1])?;
                        return Some(ConstTree::Scalar {
                            bits: u128::from(a != b),
                            width: IntWidth::W8,
                        });
                    }
                }
            }
            None
        }
        OpKind::Intrinsic { name, args, .. } => {
            if interns.str(*name) == Some("type_id_eq") && args.len() == 2 {
                let (_, a) = *facts.val_tid.get(&args[0])?;
                let (_, b) = *facts.val_tid.get(&args[1])?;
                return Some(ConstTree::Scalar {
                    bits: u128::from(a == b),
                    width: IntWidth::W8,
                });
            }
            None
        }
        OpKind::Cast {
            kind: CastKind::Transmute,
            v,
            to,
            ..
        } => {
            let (_, bits) = *facts.val_tid.get(v)?;
            if ty_table.int_info(*to).is_some_and(|(_, b)| b == 128) {
                return Some(ConstTree::Scalar {
                    bits,
                    width: IntWidth::W128,
                });
            }
            None
        }
        OpKind::Unary {
            op: UnaryOp::Not,
            v,
            ty,
        } => {
            if matches!(ty_table.get(*ty).map(|d| &d.kind), Some(TypeKind::Bool)) {
                let (bits, _) = *facts.val_int.get(v)?;
                return Some(ConstTree::Scalar {
                    bits: u128::from(bits == 0),
                    width: IntWidth::W8,
                });
            }
            None
        }
        OpKind::Binary { op: bin, l, r, ty } => {
            let (bits, width) = eval_const_binary(ty_table, *bin, *ty, &facts.val_int, *l, *r)?;
            Some(ConstTree::Scalar { bits, width })
        }
        _ => None,
    }
}

fn fold_function(
    func: &mut Func,
    table: &BTreeMap<JsName, LinkItem>,
    interns: &Interns,
    const_type_id_fns: &BTreeMap<JsName, (TypeId, u128)>,
    const_bool_fns: &BTreeMap<JsName, bool>,
    const_int_fns: &BTreeMap<JsName, (u128, IntWidth)>,
    mentions_tid: bool,
) -> bool {
    let mut any_changed = false;
    let mut pruned_cfg = false;
    for _ in 0..4 {
        let facts = collect_local_facts(
            func,
            interns,
            const_type_id_fns,
            const_bool_fns,
            const_int_fns,
        );
        let mut round_changed = false;
        for block in &mut func.blocks {
            for op in &mut block.plain_ops {
                if let Some(const_tree) = try_fold_op(op, table, interns, &facts, const_bool_fns) {
                    op.kind = OpKind::Const(const_tree);
                    round_changed = true;
                }
            }
            let invoke_action = if let RTerm::Invoke { op, .. } = &block.term {
                if let Some(const_tree) = try_fold_op(op, table, interns, &facts, const_bool_fns) {
                    Some(Some(const_tree))
                } else if is_pure_summary_op(
                    op,
                    interns,
                    const_type_id_fns,
                    const_bool_fns,
                    const_int_fns,
                ) {
                    Some(None)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(maybe_const) = invoke_action {
                let term = std::mem::replace(&mut block.term, RTerm::Unreachable);
                if let RTerm::Invoke { op, normal, .. } = term {
                    let mut op = op.into_op();
                    if let Some(const_tree) = maybe_const {
                        op.kind = OpKind::Const(const_tree);
                    }
                    block.plain_ops.push(op);
                    block.term = RTerm::Goto(normal);
                    round_changed = true;
                }
            }
        }
        if round_changed {
            pruned_cfg |= dce::prune_constant_cfg(func, &interns.types);
            any_changed = true;
        } else {
            break;
        }
    }
    if mentions_tid {
        any_changed
    } else {
        pruned_cfg
    }
}

/// Always-on Stage A pass folding compile-time `TypeId::of` and pure 0-arg scalar metadata
/// (`size_of`, `align_of`, etc.) comparisons and pruning dead branches.
pub(crate) fn fold_const_type_id_branches<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, crate::jir::decline::Decline>>,
) {
    let _ = fold_const_type_id_branches_tracking(table, live, funcs, false);
}

/// Same as [`fold_const_type_id_branches`], returning the exact set of functions modified so
/// incremental caches can track mutations precisely. When `force_run` is `true`, skips the
/// `program_uses_type_id` early-exit gate (used when dirty-closure Phase O runs on a subset of a
/// partition already known to mention `TypeId`).
pub(crate) fn fold_const_type_id_branches_tracking<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, crate::jir::decline::Decline>>,
    force_run: bool,
) -> BTreeSet<JsName> {
    if !force_run && !program_uses_type_id(table, live, funcs) {
        return BTreeSet::new();
    }
    let debug = crate::env::knob_enabled(crate::env::EnvKnob::TypeIdDebug);
    let mut const_type_id_fns: BTreeMap<JsName, (TypeId, u128)> = BTreeMap::new();
    let mut const_bool_fns: BTreeMap<JsName, bool> = BTreeMap::new();
    let mut const_int_fns: BTreeMap<JsName, (u128, IntWidth)> = BTreeMap::new();
    let mut touched_fns: BTreeSet<JsName> = BTreeSet::new();

    for round in 0..MAX_WHOLE_PROGRAM_ROUNDS {
        let prev_summaries = const_type_id_fns.len() + const_bool_fns.len() + const_int_fns.len();
        for name in live {
            if const_type_id_fns.contains_key(name)
                || const_bool_fns.contains_key(name)
                || const_int_fns.contains_key(name)
            {
                continue;
            }
            let Some(Ok(func)) = funcs.get(name) else {
                continue;
            };
            if !func.params().is_empty() {
                continue;
            }
            let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
                continue;
            };
            let allow_bool = touched_fns.contains(name)
                || func_mentions_type_id(func, table, interns, &const_type_id_fns, &const_bool_fns);
            if let Some(summary) = summarize_pure_zero_arg(
                func,
                interns,
                &const_type_id_fns,
                &const_bool_fns,
                &const_int_fns,
            ) {
                match summary {
                    PureSummary::TypeId(tid) => {
                        if debug {
                            let path = table.get(name).map_or("", |it| it.debug_path.as_str());
                            eprintln!("[type_id_fold] r{round} TypeId fn {path} => {:032x}", tid.1);
                        }
                        const_type_id_fns.insert(name.clone(), tid);
                    }
                    PureSummary::Bool(b) if allow_bool => {
                        if debug {
                            let path = table.get(name).map_or("", |it| it.debug_path.as_str());
                            eprintln!("[type_id_fold] r{round} Bool fn {path} => {b}");
                        }
                        const_bool_fns.insert(name.clone(), b);
                    }
                    PureSummary::Bool(_) => {}
                    PureSummary::Int(bits, width) => {
                        if debug {
                            let path = table.get(name).map_or("", |it| it.debug_path.as_str());
                            eprintln!(
                                "[type_id_fold] r{round} Int fn {path} => {bits} ({}B)",
                                width.bytes()
                            );
                        }
                        const_int_fns.insert(name.clone(), (bits, width));
                    }
                }
            }
        }

        let mut any_fn_changed = false;
        for name in live {
            let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
                continue;
            };
            let Some(Ok(cur)) = funcs.get(name) else {
                continue;
            };
            let (mentions_tid, foldable) = func_mentions_foldable(
                cur,
                table,
                interns,
                &const_type_id_fns,
                &const_bool_fns,
                &const_int_fns,
            );
            if !foldable {
                continue;
            }
            if let Ok((verified, ())) = cur.clone().try_apply_checked_with_interns(
                interns,
                (),
                |candidate, ()| {
                    if fold_function(
                        candidate,
                        table,
                        interns,
                        &const_type_id_fns,
                        &const_bool_fns,
                        &const_int_fns,
                        mentions_tid,
                    ) {
                        Ok(())
                    } else {
                        Err(())
                    }
                },
                |_| (),
            ) {
                if debug {
                    let path = table.get(name).map_or("", |it| it.debug_path.as_str());
                    eprintln!("[type_id_fold] r{round} folded {path}");
                }
                funcs.insert(name.clone(), Ok(verified));
                touched_fns.insert(name.clone());
                any_fn_changed = true;
            }
        }

        let cur_summaries = const_type_id_fns.len() + const_bool_fns.len() + const_int_fns.len();
        if !any_fn_changed && cur_summaries == prev_summaries {
            break;
        }
    }
    touched_fns
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jir_ssa::repr::{BlockTarget, CallLikeThrowingOpKind, FuncBuilder, SwitchCase};
    use mires_object::item::{AllocatorProvider, ItemKind, LinkJir, Linkage, OptimizationInfo};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, DefinitionId, ItemId, Signature,
    };
    use mires_object::jir::types::{
        IntFacts, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor,
    };
    use mires_object::object::ItemMap;

    const NO_ORIGIN: OriginId = OriginId(0);

    fn base_desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap()),
            js: JsFacts::plain(id),
        }
    }

    fn int_desc(id: TypeId, signed: bool, bits: u32) -> TypeDescriptor {
        let width = IntWidth::from_bits(bits).unwrap();
        let mut d = base_desc(
            id,
            TypeKind::Integer { signed, width },
            u64::from(width.bytes()),
        );
        d.js.shape = JsShape::Int(IntFacts { signed, width });
        d
    }

    fn ref_desc(id: TypeId, pointee: TypeId) -> TypeDescriptor {
        let mut d = base_desc(
            id,
            TypeKind::Reference {
                pointee,
                mutable: false,
            },
            4,
        );
        d.js.shape = JsShape::Pointer(PointerForm::Thin);
        d
    }

    fn type_id_const(ty: TypeId) -> ConstTree {
        let w = [
            (ty.0 & 0xFFFF_FFFF) as u64,
            ((ty.0 >> 32) & 0xFFFF_FFFF) as u64,
            ((ty.0 >> 64) & 0xFFFF_FFFF) as u64,
            ((ty.0 >> 96) & 0xFFFF_FFFF) as u64,
        ];
        ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                offset: w[0],
            },
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                offset: w[1],
            },
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                offset: w[2],
            },
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                offset: w[3],
            },
        ])])
    }

    fn mk_item(name: &str, crate_name: &str, debug_path: &str, interns: Interns) -> LinkItem {
        let jir = LinkJir::from_summary_with_interns(
            crate::jir::summary::ItemSummary::synthetic_available(JsName::from(name), None),
            std::sync::Arc::new(interns),
        );
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: crate_name.to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::default(),
            jir,
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs synthetic JIR-R program for dev TypeId folding"
    )]
    fn folds_dev_cell_ref_type_id_eq_and_short_circuit_helper() {
        const BOOL_TY: TypeId = TypeId(1);
        const TID_TY: TypeId = TypeId(2);
        const REF_TID_TY: TypeId = TypeId(3);
        const TY_A: TypeId = TypeId(0x1111_2222_3333_4444_5555_6666_7777_8888);
        const TY_B: TypeId = TypeId(0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000);
        const I32_TY: TypeId = TypeId(4);

        let make_interns = || {
            let mut interns = Interns::default();
            interns.intern_type(base_desc(BOOL_TY, TypeKind::Bool, 1));
            interns.intern_type(base_desc(TID_TY, TypeKind::Tuple(vec![]), 16));
            interns.intern_type(ref_desc(REF_TID_TY, TID_TY));
            interns.intern_type(int_desc(I32_TY, true, 32));
            interns
        };

        let item_id = |h| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let sig = |arguments, result| Signature {
            arguments,
            result,
            abi: AbiSignature::default(),
        };

        let of_a_name = JsName::new("tid_of_a".to_owned());
        let of_b_name = JsName::new("tid_of_b".to_owned());
        let eq_name = JsName::new("core_tid_eq".to_owned());
        let helper_name = JsName::new("use_special_svd2".to_owned());
        let caller_name = JsName::new("svd_try_new".to_owned());

        let mut of_a_b = FuncBuilder::new(item_id(1), sig(vec![], TID_TY));
        let va = of_a_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(type_id_const(TY_A)),
            TID_TY,
            NO_ORIGIN,
        );
        of_a_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(va)));

        let mut of_b_b = FuncBuilder::new(item_id(2), sig(vec![], TID_TY));
        let vb = of_b_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(type_id_const(TY_B)),
            TID_TY,
            NO_ORIGIN,
        );
        of_b_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(vb)));

        // helper(): TypeId::of::<A>() == TypeId::of::<B>() && true
        // Uses dev-style CellStore + BorrowView(&TypeId) + Invoke(<TypeId as PartialEq>::eq).
        let mut h_interns = make_interns();
        let s_of_a = h_interns.intern_str(of_a_name.as_str());
        let s_of_b = h_interns.intern_str(of_b_name.as_str());
        let s_eq = h_interns.intern_str(eq_name.as_str());

        let mut hb = FuncBuilder::new(item_id(3), sig(vec![], BOOL_TY));
        let e = FuncBuilder::ENTRY;
        let b_after_eq = hb.block();
        let b_second = hb.block();
        let b_merge = hb.block();
        let merge_param = hb.block_param(b_merge, BOOL_TY, NO_ORIGIN);
        let b_unwind = hb.block();
        hb.terminate(b_unwind, RTerm::Throw(None));

        let ca = hb.cell(TID_TY, true, NO_ORIGIN);
        let cb = hb.cell(TID_TY, true, NO_ORIGIN);
        hb.effect(e, OpKind::CellAlloc(ca), NO_ORIGIN);
        hb.effect(e, OpKind::CellAlloc(cb), NO_ORIGIN);
        let call_a = hb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(1),
                    link_name: s_of_a,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            TID_TY,
            NO_ORIGIN,
        );
        let call_b = hb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(2),
                    link_name: s_of_b,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            TID_TY,
            NO_ORIGIN,
        );
        hb.effect(
            e,
            OpKind::CellStore {
                cell: ca,
                v: call_a,
            },
            NO_ORIGIN,
        );
        hb.effect(
            e,
            OpKind::CellStore {
                cell: cb,
                v: call_b,
            },
            NO_ORIGIN,
        );
        let ra = hb.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(ca),
                path: vec![],
                mutable: false,
            },
            REF_TID_TY,
            NO_ORIGIN,
        );
        let rb = hb.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cb),
                path: vec![],
                mutable: false,
            },
            REF_TID_TY,
            NO_ORIGIN,
        );
        let eq_res = hb.invoke_op(
            e,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(99),
                    link_name: s_eq,
                },
                args: vec![ra, rb],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::TypeIdPartialEq),
            },
            BOOL_TY,
            NO_ORIGIN,
            BlockTarget::bare(b_after_eq),
            BlockTarget::bare(b_unwind),
        );
        let c_false = hb.op(
            b_after_eq,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            BOOL_TY,
            NO_ORIGIN,
        );
        hb.terminate(
            b_after_eq,
            RTerm::Switch {
                scrut: eq_res,
                scrut_ty: BOOL_TY,
                cases: vec![SwitchCase::new(0, BlockTarget::new(b_merge, vec![c_false]))],
                default: BlockTarget::bare(b_second),
            },
        );
        let c_true = hb.op(
            b_second,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            BOOL_TY,
            NO_ORIGIN,
        );
        hb.terminate(
            b_second,
            RTerm::Goto(BlockTarget::new(b_merge, vec![c_true])),
        );
        hb.terminate(b_merge, RTerm::Return(Some(merge_param)));

        // caller(): if use_special_svd2() { Assert(false) } else { return 7 }
        let mut c_interns = make_interns();
        let s_helper = c_interns.intern_str(helper_name.as_str());
        let mut cb_fn = FuncBuilder::new(item_id(4), sig(vec![], I32_TY));
        let ce = FuncBuilder::ENTRY;
        let b_dead = cb_fn.block();
        let b_live = cb_fn.block();
        let cond = cb_fn.op(
            ce,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(3),
                    link_name: s_helper,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            BOOL_TY,
            NO_ORIGIN,
        );
        cb_fn.terminate(
            ce,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL_TY,
                cases: vec![SwitchCase::bare(0, b_live)],
                default: BlockTarget::bare(b_dead),
            },
        );
        cb_fn.effect(
            b_dead,
            OpKind::Assert {
                cond,
                expected: false,
                msg: crate::jir::repr::RAssertMessage::NullPointer,
                track_caller: CallerLocation::None,
            },
            OriginId(1),
        );
        cb_fn.terminate(b_dead, RTerm::Unreachable);
        let seven = cb_fn.op(
            b_live,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            I32_TY,
            NO_ORIGIN,
        );
        cb_fn.terminate(b_live, RTerm::Return(Some(seven)));

        let mut table = BTreeMap::new();
        table.insert(
            of_a_name.clone(),
            mk_item(
                of_a_name.as_str(),
                "core",
                "core::any::TypeId::of",
                make_interns(),
            ),
        );
        table.insert(
            of_b_name.clone(),
            mk_item(
                of_b_name.as_str(),
                "core",
                "core::any::TypeId::of",
                make_interns(),
            ),
        );
        table.insert(
            eq_name.clone(),
            // Deliberately unrelated crate_name and debug_path: folding must rely solely on
            // canonical `StandardOperation::TypeIdPartialEq`, never string heuristics.
            mk_item(eq_name.as_str(), "app", "app::opaque_eq", make_interns()),
        );
        table.insert(
            helper_name.clone(),
            mk_item(
                helper_name.as_str(),
                "nalgebra",
                "nalgebra::svd::use_special",
                h_interns,
            ),
        );
        table.insert(
            caller_name.clone(),
            mk_item(
                caller_name.as_str(),
                "nalgebra",
                "nalgebra::svd::try_new",
                c_interns,
            ),
        );

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut funcs = BTreeMap::new();
        for (name, func) in [
            (of_a_name, of_a_b.finish()),
            (of_b_name, of_b_b.finish()),
            (helper_name, hb.finish()),
            (caller_name.clone(), cb_fn.finish()),
        ] {
            let interns = table[&name].jir.interns().expect("test interns");
            let verified = func
                .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(interns)
                .expect("test func verifies");
            funcs.insert(name, Ok(verified));
        }

        fold_const_type_id_branches(&table, &live, &mut funcs);

        let caller_fn = funcs.get(&caller_name).unwrap().as_ref().unwrap();
        let has_dead_assert = caller_fn
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .any(|op| matches!(op.kind, OpKind::Assert { .. }));
        assert!(
            !has_dead_assert,
            "dead TypeId branch should have been pruned from caller"
        );
    }

    #[test]
    fn extract_const_type_id_handles_first_word_provenance_and_trailing_addresses() {
        let ty = TypeId(0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00);
        let tree = ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                offset: 0xddee_ff00,
            },
            ConstTree::Address(0x99aa_bbcc),
            ConstTree::Address(0x5566_7788),
            ConstTree::Address(0x1122_3344),
        ])]);
        assert_eq!(extract_const_type_id(&tree), Some((ty, ty.0)));

        // Four bare addresses without provenance on word 0 must not be mistaken for a TypeId.
        let bare = ConstTree::Aggregate(vec![
            ConstTree::Address(1),
            ConstTree::Address(2),
            ConstTree::Address(3),
            ConstTree::Address(4),
        ]);
        assert_eq!(extract_const_type_id(&bare), None);
    }
}
