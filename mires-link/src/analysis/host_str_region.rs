//! Whole-program and partitioned `HostUtf16` string region solver.
//!
//! When `fat_str` is inactive and universal `NativeString` (`{ s, cap }`) is enabled without
//! observed `String::capacity`, functions that never observe UTF-8 byte lengths, byte offsets,
//! byte slices, or raw UTF-8 encodings can hold `&str` and `NativeString.s` directly as
//! well-formed JavaScript UTF-16 strings (`StrWireRepr::HostUtf16`).
//!
//! Cold UTF-8 byte-requiring items (such as `core::fmt`, panic formatting, or byte-slicing
//! helpers) remain in `StrWireRepr::Bytes`, with one-way `$h2b` boundary adapters bridging
//! direct `HostUtf16 -> Bytes` calls that pass bare `&str` / `String` / `&String`.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{
    Carrier, CellId, Func, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::item::JsName;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference,
    ItemId, StandardOperation, UnaryOp, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef};
use crate::item::LinkItem;
use crate::jir::decline::Decline;
use crate::lower::js::host::{DropGlueIndex, ItemIndex};
use crate::lower::js::unsize::VtableIndex;
use crate::lower::js::value;
use crate::plan::native_types::NativeBody;

/// How a direct `HostUtf16 -> Bytes` argument or return value is bridged by a `$h2b` adapter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HostBridgeKind {
    /// Non-string value: passed through unchanged.
    Pass,
    /// Shared `&str`: `HostUtf16 -> Bytes` via `__rt.bstr_in`, `Bytes -> HostUtf16` via `__rt.bstr_out`.
    StrRef,
    /// Owned `String` (`{ s, cap }`): converts `.s` into a fresh `{ s, cap: s.length }`.
    OwnedString,
    /// Shared `&String`: converts `.s` into a fresh `{ s, cap: s.length }` view for read-only callee.
    SharedStringRef,
}

/// Signature bridge specification for one direct `HostUtf16 -> Bytes` callee.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct HostToBytesAdapter {
    pub(crate) params: Vec<HostBridgeKind>,
    pub(crate) result: HostBridgeKind,
    pub(crate) caller_location: bool,
}

/// Partitioned `HostUtf16` plan: `host_items` lower with `StrWireRepr::HostUtf16`, while remaining
/// items lower with `StrWireRepr::Bytes` and direct `H -> B` edges route through `$h2b` adapters.
#[derive(Clone, Debug, Default)]
pub(crate) struct ActiveHostStrRegion {
    pub(crate) host_items: BTreeSet<JsName>,
    pub(crate) h2b_adapters: BTreeMap<JsName, HostToBytesAdapter>,
}

/// Result of whole-program / partitioned `HostUtf16` string representation planning.
#[derive(Clone, Debug, Default)]
pub(crate) enum HostStrRegion {
    #[default]
    Disabled,
    /// Every reachable item lowers with `StrWireRepr::HostUtf16` (no `$h2b` adapters needed).
    WholeProgram,
    /// `host_items` lower with `StrWireRepr::HostUtf16`; remaining items lower with `Bytes`.
    Partitioned(Box<ActiveHostStrRegion>),
}

/// Whether `HostUtf16` string region planning is enabled (`MIRES_HOST_STR` not explicitly off).
pub(crate) fn env_enabled() -> bool {
    !std::env::var("MIRES_HOST_STR").ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false"
        )
    })
}

fn host_str_debug_enabled() -> bool {
    std::env::var("MIRES_HOST_STR_DEBUG")
        .ok()
        .is_some_and(|v| !v.is_empty() && v != "0" && v != "false")
}

/// Whether `ty` is owned `alloc::string::String`.
fn is_owned_string(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    table
        .get(peeled)
        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
}

/// Whether `ty` is `&String` (shared reference to owned `String`).
fn is_shared_string_ref(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false
        }) if is_owned_string(table, *pointee)
    )
}

/// Whether `ty` is `core::str::iter::EncodeUtf16<'_>` (or a reference to it).
fn is_encode_utf16_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let mut cur = table.peeled(ty);
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        table.get(cur).map(|d| &d.kind)
    {
        cur = table.peeled(*pointee);
    }
    match table.get(cur).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { name, fields },
            ..
        }) => {
            interns.str(*name) == Some("EncodeUtf16")
                && fields
                    .iter()
                    .any(|f| value::key_name(interns, f.key).as_deref() == Some("chars"))
                && fields
                    .iter()
                    .any(|f| value::key_name(interns, f.key).as_deref() == Some("extra"))
        }
        _ => false,
    }
}

/// Whether `ty` is `core::str::iter::Chars<'_>` (or a reference to it).
fn is_str_chars_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let mut cur = ty;
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        table.get(table.peeled(cur)).map(|d| &d.kind)
    {
        cur = *pointee;
    }
    let check = |tid: TypeId| {
        matches!(
            table.get(tid).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { name, fields },
                ..
            }) if interns.str(*name) == Some("Chars")
                && fields.len() == 1
                && value::key_name(interns, fields[0].key).as_deref() == Some("iter")
        )
    };
    check(cur) || check(table.peeled(cur))
}

/// Whether `ty` is `&mut [&str]` or `&mut [String]` (direct string slice sorted by `slice_sort_str`).
fn is_direct_str_slice_arg(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(TypeKind::Reference { pointee, .. }) = table.get(peeled).map(|d| &d.kind) else {
        return false;
    };
    let Some(TypeKind::Slice(elem)) = table.get(table.peeled(*pointee)).map(|d| &d.kind) else {
        return false;
    };
    value::is_const_str_ptr(table, *elem) || is_owned_string(table, *elem)
}

/// Whether `ty` transitively carries `&str` or `String` (anything whose representation changes
/// between `StrWireRepr::Bytes` and `StrWireRepr::HostUtf16`).
pub(crate) fn ty_carries_js_str(table: &TypeTable, ty: TypeId) -> bool {
    fn walk(table: &TypeTable, ty: TypeId, seen: &mut BTreeSet<TypeId>) -> bool {
        let peeled = table.peeled(ty);
        if !seen.insert(peeled) {
            return false;
        }
        if value::is_const_str_ptr(table, peeled)
            || value::is_mut_str_ptr(table, peeled)
            || is_owned_string(table, peeled)
        {
            return true;
        }
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Dynamic { .. } | TypeKind::FnPtr { .. } => true,
            TypeKind::Str => true,
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                walk(table, *pointee, seen)
            }
            TypeKind::Tuple(elems) => elems.iter().any(|e| walk(table, *e, seen)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                walk(table, *element, seen)
            }
            TypeKind::Adt { args, kind, .. } => {
                args.iter().any(|a| walk(table, *a, seen))
                    || match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            fields.iter().any(|f| walk(table, f.ty, seen))
                        }
                        AdtKind::Enum { variants, .. } => variants
                            .iter()
                            .any(|v| v.fields.iter().any(|f| walk(table, f.ty, seen))),
                        AdtKind::Opaque => false,
                    }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().any(|u| walk(table, *u, seen))
            }
            TypeKind::Coroutine(coro) => coro
                .upvars
                .iter()
                .copied()
                .chain(coro.saved_locals.iter().map(|s| s.ty))
                .any(|u| walk(table, u, seen)),
            _ => false,
        }
    }
    walk(table, ty, &mut BTreeSet::new())
}

fn bridge_kind_for_ty(table: &TypeTable, ty: TypeId) -> Option<HostBridgeKind> {
    if !ty_carries_js_str(table, ty) {
        return Some(HostBridgeKind::Pass);
    }
    if value::is_const_str_ptr(table, ty) {
        return Some(HostBridgeKind::StrRef);
    }
    if is_owned_string(table, ty) {
        return Some(HostBridgeKind::OwnedString);
    }
    if is_shared_string_ref(table, ty) {
        return Some(HostBridgeKind::SharedStringRef);
    }
    None
}

/// Whether a direct call's signature can be bridged across a `HostUtf16 -> Bytes` boundary via a
/// `$h2b` adapter.
pub(crate) fn is_sig_h2b_bridgeable(
    sig: &mires_object::jir::semantic::Signature,
    types: &TypeTable,
) -> bool {
    sig.abi.spread.is_none()
        && sig
            .arguments
            .iter()
            .all(|&arg_ty| bridge_kind_for_ty(types, arg_ty).is_some())
        && bridge_kind_for_ty(types, sig.result).is_some()
}

/// Whether `func` directly benefits from `HostUtf16` (host/foreign string ops or host-accelerated
/// string transforms) or carries strings across a signature / native map that cannot be `$h2b`
/// bridged (so poisoning `func` to `Bytes` would propagate across its callers or shared containers).
pub(crate) fn func_has_host_win_or_non_bridgeable_str_sig(func: &Func, interns: &Interns) -> bool {
    let types = &interns.types;
    let non_bridgeable_sig = func
        .sig
        .arguments
        .iter()
        .chain(std::iter::once(&func.sig.result))
        .any(|&ty| ty_carries_js_str(types, ty) && bridge_kind_for_ty(types, ty).is_none());
    if non_bridgeable_sig {
        return true;
    }
    let op_carries_str = |args: &[ValueId], result: Option<ValueId>| {
        args.iter()
            .any(|&a| ty_carries_js_str(types, func.values[a].ty))
            || result.is_some_and(|r| ty_carries_js_str(types, func.values[r].ty))
    };
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Host { args, .. } if op_carries_str(args, op.result) => return true,
                OpKind::NativeMap(m)
                    if !m.meta.is_btree_str && ty_carries_js_str(types, m.meta.map_ty) =>
                {
                    return true;
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if matches!(semantic, CallSemantic::Host(_)) && op_carries_str(args, op.result)
                    {
                        return true;
                    }
                    if matches!(callee, RCallee::Foreign { .. }) && op_carries_str(args, op.result)
                    {
                        return true;
                    }
                    if let CallSemantic::Standard(std_op) = semantic {
                        if matches!(
                            std_op,
                            StandardOperation::StrToLowercase
                                | StandardOperation::StrToUppercase
                                | StandardOperation::StrFromUtf16
                                | StandardOperation::StrFromUtf16Lossy
                                | StandardOperation::VecFromEncodeUtf16
                                | StandardOperation::VecExtendEncodeUtf16
                                | StandardOperation::StrReplace
                                | StandardOperation::StrReplacen
                        ) {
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

fn static_item_ty(item: &LinkItem) -> Option<TypeId> {
    match item.jir.body()? {
        Body::Static(s) => Some(s.ty),
        _ => None,
    }
}

fn find_def_op(func: &Func, v: ValueId) -> Option<&mires_jir_ssa::repr::Op> {
    for block in func.blocks.iter() {
        for op in block.all_ops() {
            if op.result == Some(v) {
                return Some(op);
            }
        }
    }
    None
}

fn is_const_zero(func: &Func, v: ValueId) -> bool {
    let mut cur = v;
    for _ in 0..6 {
        let Some(op) = find_def_op(func, cur) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            OpKind::Const(ConstTree::Scalar { bits: 0, .. }) => return true,
            _ => return false,
        }
    }
    false
}

/// True when `len_val` (result of `StrLen`/`StringLen`/`NativeStrLen`/`PtrMetadata`) is ONLY ever
/// observed for emptiness (`== 0`, `!= 0`, `> 0`, `<= 0`, or single-arm `Switch` on `0`).
fn len_used_only_for_empty_check(func: &Func, len_val: ValueId) -> bool {
    let mut worklist = vec![len_val];
    let mut seen = BTreeSet::new();
    seen.insert(len_val);

    while let Some(v) = worklist.pop() {
        for block in func.blocks.iter() {
            for op in block.all_ops() {
                let mut uses_v = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if !uses_v {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        if let Some(res) = op.result {
                            if seen.insert(res) {
                                worklist.push(res);
                            }
                        }
                    }
                    OpKind::Binary {
                        op: bin_op, l, r, ..
                    } => {
                        let ok = match bin_op {
                            BinaryOp::Eq | BinaryOp::Ne => {
                                (*l == v && is_const_zero(func, *r))
                                    || (*r == v && is_const_zero(func, *l))
                            }
                            BinaryOp::Gt | BinaryOp::Le => *l == v && is_const_zero(func, *r),
                            BinaryOp::Lt | BinaryOp::Ge => *r == v && is_const_zero(func, *l),
                            _ => false,
                        };
                        if !ok {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            let mut term_uses_v = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_uses_v = true;
                }
            });
            if term_uses_v {
                match &block.term {
                    RTerm::Switch { scrut, cases, .. }
                        if *scrut == v && cases.len() == 1 && cases[0].value == 0 => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Hotness classification of a direct call site for `HostUtf16 -> Bytes` boundary placement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CallHotness {
    /// Outside any loop on a conditional or diverging path.
    Cold,
    /// Outside any loop, dominating every normal `Return` of the function (executes on 100% of
    /// non-panicking invocations, so calling this function unconditionally inside a loop runs its
    /// callees on every iteration).
    ColdUnconditional,
    /// Inside a loop, in a loop-varying conditional branch that does not dominate all backedge
    /// latches of any enclosing natural loop.
    ConditionalInLoop,
    /// Executes unconditionally on every iteration of an enclosing loop (including blocks guarded
    /// solely by loop-invariant conditions, or blocks in an irreducible cycle).
    UnconditionalInLoop,
}

/// Whether `v` is loop-invariant with respect to the natural loop `nat`: either defined outside
/// `nat`, or computed from loop-invariant operands via pure SSA ops, reads of cells not written
/// inside `nat`, or shared-reference (`&T`) derefs of loop-invariant pointers.
#[expect(
    clippy::too_many_arguments,
    reason = "recursively inspects SSA def tables and loop-mutated cell sets"
)]
fn is_value_loop_invariant(
    func: &Func,
    types: &TypeTable,
    nat: &BTreeSet<RBlockId>,
    mutated_cells: &BTreeSet<CellId>,
    def_block: &IndexVec<ValueId, Option<RBlockId>>,
    def_op: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    v: ValueId,
    depth: u8,
) -> bool {
    if depth > 12 {
        return false;
    }
    let Some(db) = def_block.get(v).copied().flatten() else {
        return false;
    };
    if !nat.contains(&db) {
        return true;
    }
    let Some((op_bb, op_idx)) = def_op.get(v).copied().flatten() else {
        return false;
    };
    let Some(op) = func.blocks[op_bb].op(op_idx) else {
        return false;
    };
    let rec = |u: ValueId| {
        is_value_loop_invariant(
            func,
            types,
            nat,
            mutated_cells,
            def_block,
            def_op,
            u,
            depth + 1,
        )
    };
    match &op.kind {
        OpKind::Const(_) => true,
        OpKind::Copy(src)
        | OpKind::Move(src)
        | OpKind::Unary { v: src, .. }
        | OpKind::Cast { v: src, .. }
        | OpKind::Field { base: src, .. }
        | OpKind::Discriminant(src) => rec(*src),
        OpKind::Binary { l, r, .. } => rec(*l) && rec(*r),
        OpKind::CellLoad(cell) => !mutated_cells.contains(cell),
        OpKind::BorrowView {
            root,
            mutable: false,
            path,
            ..
        } => {
            let root_ok = match root {
                Root::Value(base) => rec(*base),
                Root::Cell(cell) => !mutated_cells.contains(cell),
            };
            root_ok
                && path.iter().all(|proj| match proj {
                    Proj::Index(idx) => rec(*idx),
                    _ => true,
                })
        }
        OpKind::Deref(ptr) => {
            if !rec(*ptr) {
                return false;
            }
            let ptr_ty = types.peeled(func.values[*ptr].ty);
            if matches!(
                types.get(ptr_ty).map(|d| &d.kind),
                Some(TypeKind::Reference { mutable: false, .. })
            ) {
                return true;
            }
            def_op
                .get(*ptr)
                .copied()
                .flatten()
                .and_then(|(pb, pi)| func.blocks[pb].op(pi))
                .is_some_and(|pop| {
                    matches!(
                        &pop.kind,
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            ..
                        } if !mutated_cells.contains(cell)
                    )
                })
        }
        _ => false,
    }
}

/// Whether `target` is reachable from `start` inside `nat` (avoiding `div_blocks`) and every
/// non-diverging path in `nat` from `start` to any loop latch in `latches` passes through `target`.
fn post_dominates_within_loop(
    func: &Func,
    nat: &BTreeSet<RBlockId>,
    latches: &[RBlockId],
    div_blocks: &BTreeSet<RBlockId>,
    start: RBlockId,
    target: RBlockId,
) -> bool {
    if start == target || latches.contains(&start) {
        return false;
    }
    let mut visited = BTreeSet::new();
    let mut stack = vec![start];
    let mut saw_target = false;
    while let Some(bb) = stack.pop() {
        if !visited.insert(bb) {
            continue;
        }
        if latches.contains(&bb) {
            return false;
        }
        func.blocks[bb].term.for_each_target(|edge| {
            let succ = edge.block;
            if succ == target {
                saw_target = true;
                return;
            }
            if nat.contains(&succ) && !div_blocks.contains(&succ) && !visited.contains(&succ) {
                stack.push(succ);
            }
        });
    }
    saw_target
}

/// Computes `(in_loop, unconditional_in_loop, unconditional_return)` for blocks in `func`.
///
/// A block `b` is in `unconditional_in_loop` when it dominates every backedge latch of at least
/// one enclosing natural loop, when it is guarded within that loop solely by loop-invariant
/// branch conditions (executing on 100% of iterations whenever the invariant guard holds), or
/// when it belongs to an irreducible cycle. `unconditional_return` contains non-diverging blocks
/// that dominate every `RTerm::Return` block in `func`.
fn loop_block_hotness(
    func: &Func,
    types: &TypeTable,
    div_blocks: &BTreeSet<RBlockId>,
) -> (BTreeSet<RBlockId>, BTreeSet<RBlockId>, BTreeSet<RBlockId>) {
    let mut in_loop = BTreeSet::new();
    let mut unconditional = BTreeSet::new();
    let mut unconditional_return = BTreeSet::new();
    if func.blocks.is_empty() {
        return (in_loop, unconditional, unconditional_return);
    }
    let mut def_block: IndexVec<ValueId, Option<RBlockId>> =
        IndexVec::from_elem(None, func.values.len());
    let mut def_op: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, func.values.len());
    for (bid, block) in func.blocks.iter_enumerated() {
        for &p in &block.params {
            def_block[p] = Some(bid);
        }
        for (oi, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                def_block[res] = Some(bid);
                def_op[res] = Some((bid, oi));
            }
        }
    }

    let cfg = crate::opt::cfg::Cfg::of(func);
    for &header in &cfg.doms.rpo {
        let mut latches = Vec::new();
        for pred in cfg.reachable_preds(header) {
            if cfg.doms.dominates(header, pred) {
                latches.push(pred);
            }
        }
        if latches.is_empty() {
            continue;
        }
        let nat = cfg.natural_loop(header);
        in_loop.extend(nat.iter().copied());
        let mut nat_uncond = BTreeSet::new();
        let mut lca = latches[0];
        let mut ok = true;
        for &latch in &latches[1..] {
            if let Some(next) = cfg.dom_lca(lca, latch) {
                lca = next;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let mut cur = Some(lca);
            while let Some(b) = cur {
                if nat.contains(&b) {
                    nat_uncond.insert(b);
                }
                if b == header {
                    break;
                }
                cur = cfg.doms.idom[b];
            }
        } else {
            nat_uncond.insert(header);
        }

        // Promote blocks inside `nat` that are guarded only by loop-invariant conditions (or
        // post-dominate such a block within `nat`): when the loop-invariant guard holds, those
        // blocks run on 100% of iterations and must not be relaxed into per-iteration `$h2b`
        // bridges by Pass 2.
        if nat_uncond.len() < nat.len() {
            let mut mutated_cells = BTreeSet::new();
            for &bb in &nat {
                for op in func.blocks[bb].all_ops() {
                    match &op.kind {
                        OpKind::CellStore { cell, .. }
                        | OpKind::BorrowView {
                            root: Root::Cell(cell),
                            mutable: true,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(cell),
                            ..
                        } => {
                            mutated_cells.insert(*cell);
                        }
                        _ => {}
                    }
                }
            }
            loop {
                let mut changed = false;
                for &b in &nat {
                    if nat_uncond.contains(&b) || div_blocks.contains(&b) {
                        continue;
                    }
                    let Some(idom) = cfg.doms.idom[b] else {
                        continue;
                    };
                    if !nat_uncond.contains(&idom) {
                        continue;
                    }
                    let direct_invariant_edge = match &func.blocks[idom].term {
                        RTerm::Goto(t) => t.block == b,
                        RTerm::Invoke { normal, .. } => normal.block == b,
                        RTerm::Switch {
                            scrut,
                            cases,
                            default,
                            ..
                        } => {
                            let reaches_b =
                                default.block == b || cases.iter().any(|c| c.target.block == b);
                            reaches_b
                                && is_value_loop_invariant(
                                    func,
                                    types,
                                    &nat,
                                    &mutated_cells,
                                    &def_block,
                                    &def_op,
                                    *scrut,
                                    0,
                                )
                        }
                        _ => false,
                    };
                    if direct_invariant_edge
                        || post_dominates_within_loop(func, &nat, &latches, div_blocks, idom, b)
                    {
                        nat_uncond.insert(b);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        unconditional.extend(nat_uncond);
    }
    for (idx, &cyclic) in cfg.looping_blocks().iter().enumerate() {
        if cyclic {
            let bid = RBlockId::new(idx);
            if in_loop.insert(bid) {
                unconditional.insert(bid);
            }
        }
    }
    let ret_blocks: Vec<RBlockId> = cfg
        .doms
        .rpo
        .iter()
        .copied()
        .filter(|&bid| matches!(func.blocks[bid].term, RTerm::Return(_)))
        .collect();
    if let Some(&first_ret) = ret_blocks.first() {
        let mut lca = first_ret;
        let mut ok = true;
        for &ret_bb in &ret_blocks[1..] {
            if let Some(next) = cfg.dom_lca(lca, ret_bb) {
                lca = next;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let mut cur = Some(lca);
            while let Some(b) = cur {
                if !div_blocks.contains(&b) {
                    unconditional_return.insert(b);
                }
                cur = cfg.doms.idom[b];
            }
        }
    }
    (in_loop, unconditional, unconditional_return)
}

/// Computes blocks that unconditionally diverge (`Throw` / `Unreachable` / all successors diverge).
fn diverging_blocks(func: &Func) -> BTreeSet<RBlockId> {
    let mut div = BTreeSet::new();
    for (idx, block) in func.blocks.iter().enumerate() {
        if matches!(block.term, RTerm::Throw(_) | RTerm::Unreachable) {
            div.insert(RBlockId::new(idx));
        }
    }
    loop {
        let mut changed = false;
        for (idx, block) in func.blocks.iter().enumerate() {
            let bid = RBlockId::new(idx);
            if div.contains(&bid) {
                continue;
            }
            let mut has_succ = false;
            let mut all_div = true;
            block.term.for_each_target(|t| {
                has_succ = true;
                if !div.contains(&t.block) {
                    all_div = false;
                }
            });
            if has_succ && all_div && !matches!(block.term, RTerm::Return(_)) {
                div.insert(bid);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    div
}

/// Whether `std_op` unconditionally requires `StrWireRepr::Bytes`.
fn std_op_requires_bytes(
    op: StandardOperation,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
    table: &TypeTable,
) -> bool {
    use StandardOperation as S;
    match op {
        S::StrByteAt
        | S::StrSliceUnchecked
        | S::StrIndex
        | S::StrGet
        | S::StrFind
        | S::StrRFind
        | S::BstrFindChar
        | S::BstrRfindChar
        | S::BstrFindStr
        | S::BstrRfindStr
        | S::NativeStrTruncate
        | S::NativeStrExtendWithin
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::NativeStrCapacity
        | S::NativeStrRepeat
        | S::StringCapacity => true,

        S::StrIsCharBoundary => !args.get(1).is_some_and(|&idx| is_const_zero(func, idx)),

        S::NativeStrReplaceSlice => {
            !(args.len() >= 3 && is_const_zero(func, args[1]) && is_const_zero(func, args[2]))
        }

        S::StrLen | S::StringLen | S::NativeStrLen => {
            !result.is_some_and(|res| len_used_only_for_empty_check(func, res))
        }

        // `slice::sort` on direct `&str`/`String` slices uses `slice_sort_str` (UTF-8 `<`).
        // Sorting structs that merely contain a string field (e.g. `Vec<Hit>::sort_by(...)`) uses
        // the Rust comparator directly and does not require `Bytes` unless that comparator does.
        S::SliceSort => args
            .first()
            .is_some_and(|&a| is_direct_str_slice_arg(table, func.values[a].ty)),

        // `BTreeMap` ordered operations on `&str`/`String` rely on UTF-8 code-unit `<`.
        S::BTreeMapNew
        | S::BTreeMapLen
        | S::BTreeMapIsEmpty
        | S::BTreeMapClear
        | S::BTreeMapContainsKey
        | S::BTreeMapGet
        | S::BTreeMapGetMut
        | S::BTreeMapInsert
        | S::BTreeMapRemove
        | S::BTreeMapDrop
        | S::BTreeMapIter
        | S::BTreeMapKeys
        | S::BTreeMapValues
        | S::BTreeMapIntoIter
        | S::BTreeMapClone
        | S::BTreeMapIterNext
        | S::BTreeMapIterNextBack
        | S::BTreeMapIterSizeHint
        | S::BTreeMapIterLen
        | S::BTreeMapIterClone
        | S::BTreeMapIterDefault
        | S::BTreeMapKeysNext
        | S::BTreeMapKeysNextBack
        | S::BTreeMapKeysSizeHint
        | S::BTreeMapKeysLen
        | S::BTreeMapKeysClone
        | S::BTreeMapKeysDefault
        | S::BTreeMapValuesNext
        | S::BTreeMapValuesNextBack
        | S::BTreeMapValuesSizeHint
        | S::BTreeMapValuesLen
        | S::BTreeMapValuesClone
        | S::BTreeMapValuesDefault
        | S::BTreeMapIntoIterNext
        | S::BTreeMapIntoIterNextBack
        | S::BTreeMapIntoIterSizeHint
        | S::BTreeMapIntoIterLen
        | S::BTreeMapIntoIterDrop
        | S::BTreeMapIntoIterDefault => {
            args.iter()
                .any(|&a| ty_carries_js_str(table, func.values[a].ty))
                || result.is_some_and(|r| ty_carries_js_str(table, func.values[r].ty))
        }

        // `core::fmt` ops not claimed by `Carrier::FmtKernel` execute byte-oriented formatting.
        S::FormatArgsNew
        | S::FormatArgsToString
        | S::StringFmtWriteFmt
        | S::StringFmtWriteStr
        | S::StringFmtWriteChar => {
            let is_fmt_kernel = result
                .is_some_and(|r| func.values[r].carrier == Carrier::FmtKernel)
                || args
                    .iter()
                    .any(|&a| func.values[a].carrier == Carrier::FmtKernel);
            !is_fmt_kernel
        }

        _ => false,
    }
}

/// Standard operations intercepted completely at the call site in `HostUtf16` mode (their Rust
/// fallback bodies are never entered when lowered in `HostUtf16`).
fn is_host_native_intercepted_op(
    op: StandardOperation,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
    types: &TypeTable,
    native_vec_enabled: bool,
) -> bool {
    use StandardOperation as S;
    match op {
        S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromStr
        | S::NativeStrAsStr
        | S::NativeStrLen
        | S::NativeStrPushStr
        | S::NativeStrPush
        | S::NativeStrPop
        | S::NativeStrClear
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrCloneFrom
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::StringAsStr
        | S::StrToLowercase
        | S::StrToUppercase
        | S::StrFromUtf16
        | S::StrFromUtf16Lossy
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16
        | S::StrEqIgnoreAsciiCase
        | S::StrTrimAscii
        | S::StrTrimAsciiStart
        | S::StrTrimAsciiEnd
        | S::StrReplace
        | S::StrReplacen
        | S::StrSplitOnce
        | S::StrRsplitOnce
        | S::StrChars
        | S::CharsNext
        | S::CharsNextBack
        | S::CharsCount
        | S::CharsAsStr
        | S::CharsSizeHint
        | S::SliceContainsU8
        | S::SliceStartsWithU8
        | S::SliceEndsWithU8
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::StrEq
        | S::StrCmp
        | S::StrPartialCmp
        | S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrIsAscii
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrContains
        | S::StrStripPrefix
        | S::StrStripSuffix
        | S::StrLen => true,
        S::StrIsCharBoundary => args.get(1).is_some_and(|&idx| is_const_zero(func, idx)),
        S::NativeStrReplaceSlice => {
            args.len() >= 3 && is_const_zero(func, args[1]) && is_const_zero(func, args[2])
        }
        S::FormatArgsNew | S::FormatArgsToString => {
            result.is_some_and(|r| func.values[r].carrier == Carrier::FmtKernel)
                || args
                    .iter()
                    .any(|&a| func.values[a].carrier == Carrier::FmtKernel)
        }
        _ if native_vec_enabled && op.is_native_vec() => {
            if matches!(op, S::NativeVecFromElemZeroed | S::NativeVecFromRawParts) {
                return false;
            }
            let vec_ty = match op {
                S::NativeVecNew | S::NativeVecWithCapacity | S::NativeVecFromArray => {
                    result.map(|r| func.values[r].ty)
                }
                S::NativeVecIntoBoxedSlice => args.first().map(|&a| func.values[a].ty),
                _ => args
                    .first()
                    .and_then(|&a| value::pointee_of(types, func.values[a].ty)),
            };
            vec_ty.is_some_and(|vt| crate::analysis::heap::global_vec_elem_ty(types, vt).is_some())
        }
        _ => false,
    }
}

fn is_encode_utf16_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::StrEncodeUtf16
            | StandardOperation::EncodeUtf16Next
            | StandardOperation::EncodeUtf16SizeHint
            | StandardOperation::EncodeUtf16Count
            | StandardOperation::VecFromEncodeUtf16
            | StandardOperation::VecExtendEncodeUtf16
    )
}

fn is_str_chars_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::StrChars
            | StandardOperation::CharsNext
            | StandardOperation::CharsNextBack
            | StandardOperation::CharsCount
            | StandardOperation::CharsAsStr
            | StandardOperation::CharsSizeHint
    )
}

fn cast_requires_bytes(types: &TypeTable, kind: CastKind, from: TypeId, to: TypeId) -> bool {
    if matches!(kind, CastKind::Subtype) {
        return false;
    }
    // `PointerCoercion` (`Unsize`, `ReifyFnPointer`, `ClosureFnPointer`, `MutToConstPointer`,
    // `ArrayToPointer`) only observes `StrWireRepr` when the source type itself carries
    // `str`/`String` (or `dyn`/`fn`). Coercing a string-free concrete type to `dyn Trait` or
    // reifying a `FnDef`/non-capturing `Closure` to `fn(...)` emits `{ $p, $m }` or a function
    // reference independent of `StrWireRepr`; string-carrying vtable methods, fn pointers,
    // virtual/indirect calls, and dynamic drops are tracked separately by `vtable_str_fns` and
    // `scan_func`.
    if matches!(kind, CastKind::PointerCoercion) && !ty_carries_js_str(types, from) {
        return false;
    }
    let touches = ty_carries_js_str(types, from) || ty_carries_js_str(types, to);
    if !touches {
        return false;
    }
    let same_str_kind = (value::is_const_str_ptr(types, from)
        && value::is_const_str_ptr(types, to))
        || (is_owned_string(types, from) && is_owned_string(types, to));
    !same_str_kind
}

/// Fast local check for whether `func` unconditionally requires `StrWireRepr::Bytes`, used by
/// post-repr inlining so `Bytes`-only parsers do not keep `HostUtf16`-only `str::chars`/`replace`
/// callees outlined when their fallback bodies will run directly.
pub(crate) fn func_locally_requires_bytes(func: &Func, interns: &Interns) -> bool {
    let types = &interns.types;
    if is_encode_utf16_ty(types, interns, func.sig.result)
        || is_str_chars_ty(types, interns, func.sig.result)
        || func
            .sig
            .arguments
            .iter()
            .any(|&t| is_encode_utf16_ty(types, interns, t) || is_str_chars_ty(types, interns, t))
    {
        return true;
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } => {
                    let ty = func.values[*v].ty;
                    if value::is_const_str_ptr(types, ty) || value::is_mut_str_ptr(types, ty) {
                        let empty_only = op
                            .result
                            .is_some_and(|r| len_used_only_for_empty_check(func, r));
                        if !empty_only {
                            return true;
                        }
                    }
                }
                OpKind::Cast { kind, from, to, .. } => {
                    if cast_requires_bytes(types, *kind, *from, *to) {
                        return true;
                    }
                }
                OpKind::Field { base, .. } | OpKind::SetField { base, .. } => {
                    let base_ty = func.values[*base].ty;
                    if is_owned_string(types, base_ty)
                        || is_encode_utf16_ty(types, interns, base_ty)
                        || is_str_chars_ty(types, interns, base_ty)
                    {
                        return true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(base),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(base),
                    path,
                    ..
                } if !path.is_empty() => {
                    let base_ty = func.values[*base].ty;
                    if is_owned_string(types, base_ty)
                        || is_encode_utf16_ty(types, interns, base_ty)
                        || is_str_chars_ty(types, interns, base_ty)
                    {
                        return true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    path,
                    ..
                } if !path.is_empty() => {
                    let cell_ty = func.cells[*cell].ty;
                    if is_owned_string(types, cell_ty)
                        || is_encode_utf16_ty(types, interns, cell_ty)
                        || is_str_chars_ty(types, interns, cell_ty)
                    {
                        return true;
                    }
                }
                OpKind::NativeMap(m) if m.meta.is_btree_str => return true,
                OpKind::Call {
                    args,
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } if std_op_requires_bytes(*std_op, args, op.result, func, types) => {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

struct FuncScan {
    requires_bytes: bool,
    has_host_win: bool,
    touches_str: bool,
    /// Direct calls `(callee_name, hotness)`.
    direct_calls: Vec<(JsName, CallHotness)>,
    /// Functions invoked indirectly through `HostPayload::helpers()`, `OpKind::Host` closures /
    /// coroutines (`try_catch`, `JsFn`, `future_to_promise`, `host_spawn`), or non-direct
    /// `item.refs` that share closure/coroutine representations and cannot be bridged by `$h2b`.
    coupled_items: BTreeSet<JsName>,
    /// String-carrying `repr_bodies` (`NativeBody`) callees called by this function.
    str_repr_callees: BTreeSet<JsName>,
    /// String-carrying nominal ADT `TypeId`s appearing in `repr_bodies` signatures (e.g.
    /// `HashMap<String, V>`), so callers of different methods on the same native collection share
    /// one consistent string wire representation.
    str_repr_types: BTreeSet<TypeId>,
    /// Function-pointer targets with string-carrying signatures referenced in constants/casts.
    str_fn_ptrs: BTreeSet<JsName>,
    /// Referenced statics that carry `str`/`String`.
    str_statics: BTreeSet<JsName>,
}

fn sig_carries_js_str(item: &LinkItem) -> bool {
    item.jir
        .fn_signature()
        .zip(item.jir.interns())
        .is_some_and(|(sig, ci)| {
            ty_carries_js_str(&ci.types, sig.result)
                || sig
                    .arguments
                    .iter()
                    .any(|&a| ty_carries_js_str(&ci.types, a))
        })
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass scan over all SSA op kinds for HostUtf16 region safety and boundary calls"
)]
fn scan_func(
    item: &LinkItem,
    func: &Func,
    table_map: &BTreeMap<JsName, LinkItem>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    item_index: &ItemIndex,
    drop_glue: &DropGlueIndex,
    native_vec_enabled: bool,
) -> FuncScan {
    let mut scan = FuncScan {
        requires_bytes: false,
        has_host_win: false,
        touches_str: false,
        direct_calls: Vec::new(),
        coupled_items: BTreeSet::new(),
        str_repr_callees: BTreeSet::new(),
        str_repr_types: BTreeSet::new(),
        str_fn_ptrs: BTreeSet::new(),
        str_statics: BTreeSet::new(),
    };
    let Some(interns) = item.jir.interns() else {
        scan.requires_bytes = true;
        return scan;
    };
    let types = &interns.types;

    // Exported JS functions with string params/returns directly benefit from HostUtf16.
    if item.linkage.is_exported() {
        let sig_has_str = ty_carries_js_str(types, func.sig.result)
            || func
                .sig
                .arguments
                .iter()
                .any(|&t| ty_carries_js_str(types, t));
        if sig_has_str {
            scan.touches_str = true;
            scan.has_host_win = true;
        }
    }
    // Functions taking or returning `EncodeUtf16` or `Chars` cannot use HostUtf16's custom
    // iterator layout across arbitrary boundaries.
    if is_encode_utf16_ty(types, interns, func.sig.result)
        || is_str_chars_ty(types, interns, func.sig.result)
        || func
            .sig
            .arguments
            .iter()
            .any(|&t| is_encode_utf16_ty(types, interns, t) || is_str_chars_ty(types, interns, t))
    {
        scan.requires_bytes = true;
    }

    if func.sig.abi.caller_location {
        scan.touches_str = true;
    }
    for v in func.values.iter() {
        if ty_carries_js_str(types, v.ty) {
            scan.touches_str = true;
            break;
        }
    }

    let div_blocks = diverging_blocks(func);
    let (in_loop, unconditional_in_loop, unconditional_return) =
        loop_block_hotness(func, types, &div_blocks);

    for (b_idx, block) in func.blocks.iter().enumerate() {
        let bid = RBlockId::new(b_idx);
        let call_hotness = if div_blocks.contains(&bid) {
            CallHotness::Cold
        } else if !in_loop.contains(&bid) {
            if unconditional_return.contains(&bid) {
                CallHotness::ColdUnconditional
            } else {
                CallHotness::Cold
            }
        } else if unconditional_in_loop.contains(&bid) {
            CallHotness::UnconditionalInLoop
        } else {
            CallHotness::ConditionalInLoop
        };

        for op in block.all_ops() {
            match &op.kind {
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } => {
                    let ty = func.values[*v].ty;
                    if value::is_const_str_ptr(types, ty) || value::is_mut_str_ptr(types, ty) {
                        let empty_only = op
                            .result
                            .is_some_and(|r| len_used_only_for_empty_check(func, r));
                        if !empty_only {
                            scan.requires_bytes = true;
                        }
                    }
                }
                OpKind::Cast {
                    kind, v, from, to, ..
                } => {
                    if cast_requires_bytes(types, *kind, *from, *to) {
                        scan.requires_bytes = true;
                    }
                    if matches!(kind, CastKind::PointerCoercion) {
                        let peeled_src = types.peeled(func.values[*v].ty);
                        let shim = match types.get(peeled_src).map(|d| &d.kind) {
                            Some(TypeKind::FnDef { instance, .. }) => *instance,
                            Some(TypeKind::Closure {
                                fn_pointer_shim, ..
                            }) => *fn_pointer_shim,
                            _ => None,
                        };
                        if let Some(d) = shim {
                            if let Some(fname) = interns.str(d.link_name) {
                                let jn = JsName::new(fname.to_owned());
                                if table_map.get(&jn).is_some_and(sig_carries_js_str) {
                                    scan.str_fn_ptrs.insert(jn);
                                }
                            }
                        }
                    }
                }
                OpKind::Field { base, .. } | OpKind::SetField { base, .. } => {
                    let base_ty = func.values[*base].ty;
                    if is_owned_string(types, base_ty)
                        || is_encode_utf16_ty(types, interns, base_ty)
                        || is_str_chars_ty(types, interns, base_ty)
                    {
                        scan.requires_bytes = true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(base),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(base),
                    path,
                    ..
                } => {
                    let base_ty = func.values[*base].ty;
                    if (is_owned_string(types, base_ty)
                        || is_encode_utf16_ty(types, interns, base_ty)
                        || is_str_chars_ty(types, interns, base_ty))
                        && !path.is_empty()
                    {
                        scan.requires_bytes = true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    path,
                    ..
                } => {
                    let cell_ty = func.cells[*cell].ty;
                    if (is_owned_string(types, cell_ty)
                        || is_encode_utf16_ty(types, interns, cell_ty)
                        || is_str_chars_ty(types, interns, cell_ty))
                        && !path.is_empty()
                    {
                        scan.requires_bytes = true;
                    }
                }
                OpKind::Const(tree) => {
                    let _ = visit_const_tree_refs(tree, &mut |r| {
                        match r {
                            ConstTreeRef::Global(GlobalReference::Static(stat))
                            | ConstTreeRef::StaticAccess(stat) => {
                                if let Some(s) = interns.str(stat.link_name) {
                                    let sname = JsName::new(s.to_owned());
                                    if table_map
                                        .get(&sname)
                                        .and_then(|si| static_item_ty(si).zip(si.jir.interns()))
                                        .is_some_and(|(sty, si)| ty_carries_js_str(&si.types, sty))
                                    {
                                        scan.str_statics.insert(sname);
                                    }
                                }
                            }
                            ConstTreeRef::Global(GlobalReference::Function(target)) => {
                                if let Some(f) = interns.str(target.link_name) {
                                    let fname = JsName::new(f.to_owned());
                                    if table_map.get(&fname).is_some_and(sig_carries_js_str) {
                                        scan.str_fn_ptrs.insert(fname);
                                    }
                                }
                            }
                            _ => {}
                        }
                        ControlFlow::<()>::Continue(())
                    });
                }
                OpKind::Host { payload, args, .. } => {
                    for (_, helper) in payload.helpers() {
                        if let Some(hname) = interns.str(helper.link_name) {
                            scan.coupled_items.insert(JsName::new(hname.to_owned()));
                        }
                    }
                    for &a in args {
                        let raw_ty = func.values[a].ty;
                        let peeled = types.peeled(raw_ty);
                        let def = match value::kind(types, peeled) {
                            Some(TypeKind::Closure { def, .. } | TypeKind::FnDef { def, .. }) => {
                                Some(*def)
                            }
                            _ => None,
                        };
                        if let Some(definition) = def {
                            let cid = ItemId {
                                definition,
                                instantiation: peeled.0,
                            };
                            if let Some(entry) = item_index.get(&cid) {
                                scan.coupled_items.insert(JsName::new(entry.name.clone()));
                            }
                        }
                        if let Some(dg) = drop_glue.get(&raw_ty).or_else(|| drop_glue.get(&peeled))
                        {
                            scan.coupled_items.insert(JsName::new(dg.clone()));
                        }
                    }
                    if args
                        .iter()
                        .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                        || op
                            .result
                            .is_some_and(|r| ty_carries_js_str(types, func.values[r].ty))
                    {
                        scan.touches_str = true;
                        scan.has_host_win = true;
                    }
                }
                OpKind::NativeMap(m) => {
                    if m.meta.is_btree_str {
                        scan.requires_bytes = true;
                    } else if ty_carries_js_str(types, m.meta.map_ty) {
                        scan.touches_str = true;
                        scan.str_repr_types.insert(m.meta.map_ty);
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    let touches_encode_u16 = args
                        .iter()
                        .any(|&a| is_encode_utf16_ty(types, interns, func.values[a].ty))
                        || op
                            .result
                            .is_some_and(|r| is_encode_utf16_ty(types, interns, func.values[r].ty));
                    let is_known_encode_op = matches!(
                        semantic,
                        CallSemantic::Standard(std_op) if is_encode_utf16_op(*std_op)
                    );
                    let touches_chars = args
                        .iter()
                        .any(|&a| is_str_chars_ty(types, interns, func.values[a].ty))
                        || op
                            .result
                            .is_some_and(|r| is_str_chars_ty(types, interns, func.values[r].ty));
                    let is_known_chars_op = matches!(
                        semantic,
                        CallSemantic::Standard(std_op) if is_str_chars_op(*std_op)
                    );
                    if (touches_encode_u16 && !is_known_encode_op)
                        || (touches_chars && !is_known_chars_op)
                    {
                        scan.requires_bytes = true;
                    }

                    match callee {
                        RCallee::Direct {
                            item: cid,
                            link_name,
                        } => {
                            let cname = item_index
                                .get(cid)
                                .map(|e| JsName::new(e.name.clone()))
                                .or_else(|| {
                                    interns.str(*link_name).map(|s| JsName::new(s.to_owned()))
                                });
                            let Some(cname) = cname else {
                                scan.requires_bytes = true;
                                continue;
                            };
                            if let CallSemantic::Standard(std_op) = semantic {
                                if std_op_requires_bytes(*std_op, args, op.result, func, types) {
                                    scan.requires_bytes = true;
                                    continue;
                                }
                                if matches!(
                                    std_op,
                                    StandardOperation::StrToLowercase
                                        | StandardOperation::StrToUppercase
                                        | StandardOperation::StrFromUtf16
                                        | StandardOperation::StrFromUtf16Lossy
                                        | StandardOperation::VecFromEncodeUtf16
                                        | StandardOperation::VecExtendEncodeUtf16
                                        | StandardOperation::StrReplace
                                        | StandardOperation::StrReplacen
                                ) {
                                    scan.has_host_win = true;
                                    scan.touches_str = true;
                                }
                                if is_host_native_intercepted_op(
                                    *std_op,
                                    args,
                                    op.result,
                                    func,
                                    types,
                                    native_vec_enabled,
                                ) {
                                    continue;
                                }
                            }
                            if let CallSemantic::Host(payload) = semantic {
                                for (_, helper) in payload.helpers() {
                                    if let Some(hname) = interns.str(helper.link_name) {
                                        scan.coupled_items.insert(JsName::new(hname.to_owned()));
                                    }
                                }
                                for &a in args {
                                    let raw_ty = func.values[a].ty;
                                    let peeled = types.peeled(raw_ty);
                                    let def = match value::kind(types, peeled) {
                                        Some(
                                            TypeKind::Closure { def, .. }
                                            | TypeKind::FnDef { def, .. },
                                        ) => Some(*def),
                                        _ => None,
                                    };
                                    if let Some(definition) = def {
                                        let cid = ItemId {
                                            definition,
                                            instantiation: peeled.0,
                                        };
                                        if let Some(entry) = item_index.get(&cid) {
                                            scan.coupled_items
                                                .insert(JsName::new(entry.name.clone()));
                                        }
                                    }
                                    if let Some(dg) =
                                        drop_glue.get(&raw_ty).or_else(|| drop_glue.get(&peeled))
                                    {
                                        scan.coupled_items.insert(JsName::new(dg.clone()));
                                    }
                                }
                                if args
                                    .iter()
                                    .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                                    || op.result.is_some_and(|r| {
                                        ty_carries_js_str(types, func.values[r].ty)
                                    })
                                {
                                    scan.has_host_win = true;
                                    scan.touches_str = true;
                                }
                                continue;
                            }
                            if let Some(target_item) = table_map.get(&cname) {
                                if matches!(
                                    target_item.jir.semantic(),
                                    Some(
                                        BodySemantic::JsExportOut
                                            | BodySemantic::JsMarshalToJs
                                            | BodySemantic::JsMarshalFromJs
                                            | BodySemantic::JsCodecToJs
                                            | BodySemantic::JsCodecFromJs
                                    )
                                ) && (args
                                    .iter()
                                    .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                                    || op.result.is_some_and(|r| {
                                        ty_carries_js_str(types, func.values[r].ty)
                                    }))
                                {
                                    scan.has_host_win = true;
                                    scan.touches_str = true;
                                }
                                if repr_bodies.contains_key(&cname) {
                                    let deref_peel =
                                        |ci: &crate::jir::interns::Interns, t: TypeId| {
                                            let p = ci.types.peeled(t);
                                            match ci.types.get(p).map(|d| &d.kind) {
                                                Some(
                                                    TypeKind::Reference { pointee, .. }
                                                    | TypeKind::RawPointer { pointee, .. },
                                                ) => ci.types.peeled(*pointee),
                                                _ => p,
                                            }
                                        };
                                    let mut is_btree_str = false;
                                    let mut repr_str_adts = Vec::new();
                                    if let Some((sig, ci)) = target_item
                                        .jir
                                        .fn_signature()
                                        .zip(target_item.jir.interns())
                                    {
                                        for &t in
                                            sig.arguments.iter().chain(std::iter::once(&sig.result))
                                        {
                                            let p = deref_peel(ci, t);
                                            if !ty_carries_js_str(&ci.types, p) {
                                                continue;
                                            }
                                            if let Some(d) = ci.types.get(p) {
                                                if d.candidate()
                                                    == RepresentationCandidate::BTreeMap
                                                    || matches!(
                                                        d.boundary_kind(),
                                                        BoundaryKind::BTreeMap
                                                            | BoundaryKind::BTreeSet
                                                    )
                                                {
                                                    is_btree_str = true;
                                                }
                                                if matches!(d.kind, TypeKind::Adt { .. }) {
                                                    repr_str_adts.push(p);
                                                }
                                            }
                                        }
                                    }
                                    if is_btree_str {
                                        scan.requires_bytes = true;
                                    } else if sig_carries_js_str(target_item) {
                                        scan.str_repr_callees.insert(cname.clone());
                                        scan.str_repr_types.extend(repr_str_adts);
                                    }
                                    continue;
                                }
                            }
                            scan.direct_calls.push((cname, call_hotness));
                        }
                        RCallee::Virtual { .. } | RCallee::Indirect { .. } => {
                            if args
                                .iter()
                                .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                                || op
                                    .result
                                    .is_some_and(|r| ty_carries_js_str(types, func.values[r].ty))
                            {
                                scan.requires_bytes = true;
                            }
                        }
                        RCallee::Foreign { .. } => {
                            if args
                                .iter()
                                .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                                || op
                                    .result
                                    .is_some_and(|r| ty_carries_js_str(types, func.values[r].ty))
                            {
                                scan.has_host_win = true;
                                scan.touches_str = true;
                            }
                        }
                        RCallee::Runtime { .. } => {
                            if args
                                .iter()
                                .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                                || op
                                    .result
                                    .is_some_and(|r| ty_carries_js_str(types, func.values[r].ty))
                            {
                                scan.requires_bytes = true;
                            }
                        }
                        RCallee::Nop => {}
                    }
                }
                OpKind::Intrinsic {
                    name: sym,
                    args,
                    fallback,
                    ..
                } => {
                    let iname = interns.str(*sym).unwrap_or("");
                    if let Some(fb) = fallback {
                        if !crate::analysis::byte_views::intrinsic_never_uses_fallback(iname) {
                            if let Some(fname) = interns.str(fb.link_name) {
                                scan.coupled_items.insert(JsName::new(fname.to_owned()));
                            }
                        }
                    }
                    let harmless = matches!(
                        iname,
                        "needs_drop" | "size_of" | "align_of" | "min_align_of"
                    );
                    if !harmless
                        && (args
                            .iter()
                            .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                            || op
                                .result
                                .is_some_and(|r| ty_carries_js_str(types, func.values[r].ty)))
                    {
                        scan.requires_bytes = true;
                    }
                }
                OpKind::Drop { glue, .. } => match glue {
                    DropGlue::Direct(target) => {
                        if let Some(dn) = interns.str(target.link_name) {
                            let dname = JsName::new(dn.to_owned());
                            if !repr_bodies.contains_key(&dname) {
                                scan.direct_calls.push((dname, call_hotness));
                            }
                        }
                    }
                    DropGlue::Dynamic => {
                        scan.requires_bytes = true;
                    }
                    DropGlue::None => {}
                },
                _ => {}
            }
        }
    }

    scan
}

/// Computes whether the program (or a cleanly partitioned region of it) can lower `&str` and
/// `NativeString.s` as well-formed JS UTF-16 strings (`StrWireRepr::HostUtf16`).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "matches compute_fat_region signature and runs whole-program HostUtf16 fixpoint"
)]
pub(crate) fn compute_host_str_region<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    item_index: &ItemIndex,
    drop_glue: &DropGlueIndex,
    _vtables: &VtableIndex,
    _extra_roots: &[String],
    native_string_enabled: bool,
    native_vec_enabled: bool,
    string_capacity_observed: bool,
) -> HostStrRegion {
    if !native_string_enabled || string_capacity_observed || !env_enabled() {
        return HostStrRegion::Disabled;
    }

    let mut scans: BTreeMap<JsName, FuncScan> = BTreeMap::new();
    let mut bytes_items: BTreeSet<JsName> = BTreeSet::new();

    for (name, res) in funcs {
        let Some(item) = table.get(name) else {
            continue;
        };
        if repr_bodies.contains_key(name) {
            continue;
        }
        match res {
            Ok(f) => {
                let scan = scan_func(
                    item,
                    f.borrow(),
                    table,
                    repr_bodies,
                    item_index,
                    drop_glue,
                    native_vec_enabled,
                );
                if scan.requires_bytes {
                    bytes_items.insert(name.clone());
                }
                scans.insert(name.clone(), scan);
            }
            Err(_) => {
                if sig_carries_js_str(item) {
                    bytes_items.insert(name.clone());
                }
            }
        }
    }

    // If a `#[track_caller]` item is called by any string-free function (which stays `Bytes`),
    // keep that `#[track_caller]` item in `bytes_items` so `$loc.file` matches at every call site.
    let string_free_callers: BTreeSet<JsName> = scans
        .iter()
        .filter(|(_, s)| !s.touches_str)
        .map(|(n, _)| n.clone())
        .collect();
    for caller in &string_free_callers {
        if let Some(scan) = scans.get(caller) {
            for (callee, _) in &scan.direct_calls {
                if table
                    .get(callee)
                    .and_then(|i| i.jir.fn_signature())
                    .is_some_and(|sig| sig.abi.caller_location)
                {
                    bytes_items.insert(callee.clone());
                }
            }
        }
    }

    // Collect string-carrying statics and vtable methods.
    let mut static_str_items: BTreeSet<JsName> = BTreeSet::new();
    let mut vtable_str_fns: BTreeSet<JsName> = BTreeSet::new();
    for (name, item) in table {
        if let Some(sty) = static_item_ty(item) {
            if item
                .jir
                .interns()
                .is_some_and(|si| ty_carries_js_str(&si.types, sty))
            {
                static_str_items.insert(name.clone());
                bytes_items.insert(name.clone());
            }
        }
        if let Some(Body::Vtable(vt)) = item.jir.body() {
            if let Some(interns) = item.jir.interns() {
                let concrete_has_str = ty_carries_js_str(&interns.types, vt.concrete);
                if let Some(dg) = &vt.drop_in_place {
                    if let Some(mname) = interns.str(dg.link_name) {
                        let jn = JsName::new(mname.to_owned());
                        if concrete_has_str || table.get(&jn).is_some_and(sig_carries_js_str) {
                            vtable_str_fns.insert(jn);
                        }
                    }
                }
                for m in &vt.methods {
                    if let VtableMethod::Method(target) = m {
                        if let Some(mname) = interns.str(target.link_name) {
                            let jn = JsName::new(mname.to_owned());
                            if concrete_has_str || table.get(&jn).is_some_and(sig_carries_js_str) {
                                vtable_str_fns.insert(jn);
                            }
                        }
                    }
                }
            }
        }
    }

    for scan in scans.values() {
        vtable_str_fns.extend(scan.str_fn_ptrs.iter().cloned());
    }

    let bridge_spec = |callee: &JsName| -> Option<HostToBytesAdapter> {
        let item = table.get(callee)?;
        let sig = item.jir.fn_signature()?;
        let interns = item.jir.interns()?;
        let types = &interns.types;
        if sig.abi.spread.is_some() {
            return None;
        }
        let mut params = Vec::with_capacity(sig.arguments.len());
        for &arg_ty in &sig.arguments {
            params.push(bridge_kind_for_ty(types, arg_ty)?);
        }
        let result = bridge_kind_for_ty(types, sig.result)?;
        Some(HostToBytesAdapter {
            params,
            result,
            caller_location: sig.abi.caller_location,
        })
    };

    let callee_carries_str = |callee: &JsName| -> bool {
        table
            .get(callee)
            .and_then(|item| item.jir.fn_signature().zip(item.jir.interns()))
            .is_some_and(|(sig, ci)| {
                sig.abi.caller_location
                    || ty_carries_js_str(&ci.types, sig.result)
                    || sig
                        .arguments
                        .iter()
                        .any(|&a| ty_carries_js_str(&ci.types, a))
            })
    };

    // Keep all `#[js_export]` and marshal/codec items in one uniform `StrWireRepr` so
    // `MarshalRecorder` (which keys hoisted helpers on `(TypeId, ConvertMode)`) never mixes
    // `Bytes` and `HostUtf16` helpers across the same module.
    let is_marshal_or_export = |name: &JsName| {
        table.get(name).is_some_and(|i| {
            matches!(
                i.jir.semantic(),
                Some(
                    BodySemantic::JsExport
                        | BodySemantic::JsExportUnchecked
                        | BodySemantic::JsExportOut
                        | BodySemantic::JsMarshalToJs
                        | BodySemantic::JsMarshalFromJs
                        | BodySemantic::JsCodecToJs
                        | BodySemantic::JsCodecFromJs
                )
            )
        })
    };

    struct FixpointOutcome {
        bytes_items: BTreeSet<JsName>,
        host_items: BTreeSet<JsName>,
        has_any_win: bool,
        any_bytes_marshal: bool,
        host_wins_preserved: usize,
    }

    let run_fixpoint = |seed: &BTreeSet<JsName>,
                        taint_conditional_in_loop: bool|
     -> FixpointOutcome {
        let mut cur_bytes = seed.clone();
        // Fixpoint closure enforcing one-way `H -> B`, uniform `JsExport`, static/repr sharing,
        // and non-hot bridgeability.
        loop {
            let mut changed = false;

            if !cur_bytes.is_empty() {
                for vn in &vtable_str_fns {
                    if cur_bytes.insert(vn.clone()) {
                        changed = true;
                    }
                }
            }

            let mut bytes_statics: BTreeSet<JsName> = static_str_items.clone();
            let mut bytes_repr_callees: BTreeSet<JsName> = BTreeSet::new();
            let mut bytes_repr_types: BTreeSet<TypeId> = BTreeSet::new();
            for b in &cur_bytes {
                if let Some(s) = scans.get(b) {
                    bytes_statics.extend(s.str_statics.iter().cloned());
                    bytes_repr_callees.extend(s.str_repr_callees.iter().cloned());
                    bytes_repr_types.extend(s.str_repr_types.iter().copied());
                }
            }

            for (caller, scan) in &scans {
                if !cur_bytes.contains(caller) {
                    if scan.str_statics.iter().any(|st| bytes_statics.contains(st))
                        || scan
                            .str_repr_callees
                            .iter()
                            .any(|rc| bytes_repr_callees.contains(rc))
                        || scan
                            .str_repr_types
                            .iter()
                            .any(|rt| bytes_repr_types.contains(rt))
                        || scan.coupled_items.iter().any(|ci| cur_bytes.contains(ci))
                    {
                        if std::env::var("MIRES_HOST_STR_DEBUG").ok().as_deref() == Some("2") {
                            eprintln!(
                                    "[host-str]   taint(pass={}) {} via static={} repr_callee={} repr_ty={} coupled={}",
                                    if taint_conditional_in_loop { 1 } else { 2 },
                                    caller.as_str(),
                                    scan.str_statics.iter().any(|st| bytes_statics.contains(st)),
                                    scan.str_repr_callees.iter().any(|rc| bytes_repr_callees.contains(rc)),
                                    scan.str_repr_types.iter().any(|rt| bytes_repr_types.contains(rt)),
                                    scan.coupled_items.iter().any(|ci| cur_bytes.contains(ci)),
                                );
                        }
                        cur_bytes.insert(caller.clone());
                        changed = true;
                        continue;
                    }
                    for (callee, hotness) in &scan.direct_calls {
                        if !cur_bytes.contains(callee) || !callee_carries_str(callee) {
                            continue;
                        }
                        let hot_taint = match hotness {
                            CallHotness::Cold | CallHotness::ColdUnconditional => false,
                            CallHotness::ConditionalInLoop => taint_conditional_in_loop,
                            CallHotness::UnconditionalInLoop => true,
                        };
                        if hot_taint || bridge_spec(callee).is_none() {
                            if std::env::var("MIRES_HOST_STR_DEBUG").ok().as_deref() == Some("2") {
                                eprintln!(
                                        "[host-str]   taint(pass={}) {} via callee {} (hot={:?}, bridge={})",
                                        if taint_conditional_in_loop { 1 } else { 2 },
                                        caller.as_str(),
                                        callee.as_str(),
                                        hotness,
                                        bridge_spec(callee).is_some(),
                                    );
                            }
                            cur_bytes.insert(caller.clone());
                            changed = true;
                            break;
                        }
                    }
                } else {
                    for coupled in &scan.coupled_items {
                        if !cur_bytes.contains(coupled) && scans.contains_key(coupled) {
                            cur_bytes.insert(coupled.clone());
                            changed = true;
                        }
                    }
                    for (callee, _) in &scan.direct_calls {
                        if !cur_bytes.contains(callee)
                            && scans.contains_key(callee)
                            && callee_carries_str(callee)
                        {
                            cur_bytes.insert(callee.clone());
                            changed = true;
                        }
                    }
                }
            }

            // Propagate hotness across thin HostUtf16 wrappers: if a `HostUtf16` helper `mid`
            // unconditionally executes a string-converting `$h2b` call on every invocation, and a
            // `HostUtf16` loop calls `mid` unconditionally (or under a loop-invariant guard),
            // keeping `mid` in `HostUtf16` still pays the `$h2b` crossing on every loop iteration.
            let mut uncond_h2b_helpers: BTreeSet<JsName> = BTreeSet::new();
            let mut helper_changed = true;
            while helper_changed {
                helper_changed = false;
                for (name, scan) in &scans {
                    if cur_bytes.contains(name) || uncond_h2b_helpers.contains(name) {
                        continue;
                    }
                    let hits_h2b = scan.direct_calls.iter().any(|(callee, hotness)| {
                        matches!(
                            hotness,
                            CallHotness::ColdUnconditional | CallHotness::UnconditionalInLoop
                        ) && ((cur_bytes.contains(callee)
                            && callee_carries_str(callee)
                            && bridge_spec(callee).is_none_or(|spec| {
                                spec.result != HostBridgeKind::Pass
                                    || spec.params.iter().any(|&p| p != HostBridgeKind::Pass)
                            }))
                            || uncond_h2b_helpers.contains(callee))
                    });
                    if hits_h2b {
                        uncond_h2b_helpers.insert(name.clone());
                        helper_changed = true;
                    }
                }
            }
            if !uncond_h2b_helpers.is_empty() {
                for (caller, scan) in &scans {
                    if cur_bytes.contains(caller) {
                        continue;
                    }
                    for (callee, hotness) in &scan.direct_calls {
                        if *hotness == CallHotness::UnconditionalInLoop
                            && uncond_h2b_helpers.contains(callee)
                        {
                            cur_bytes.insert(caller.clone());
                            cur_bytes.insert(callee.clone());
                            changed = true;
                            break;
                        }
                    }
                }
            }

            let any_bytes_marshal = cur_bytes.iter().any(&is_marshal_or_export);
            if any_bytes_marshal {
                for name in scans.keys() {
                    if !cur_bytes.contains(name) && is_marshal_or_export(name) {
                        cur_bytes.insert(name.clone());
                        changed = true;
                    }
                }
            }

            if !changed {
                break;
            }
        }

        let mut host_items: BTreeSet<JsName> = BTreeSet::new();
        let mut has_any_win = false;
        let mut host_wins_preserved = 0usize;
        for (name, scan) in &scans {
            // Only assign `HostUtf16` to items that actually touch strings. String-free `&[u8]`
            // parsers must remain `Bytes` so `bstr_abi` / `byte_view_analysis` keep firing on them.
            if scan.touches_str && !cur_bytes.contains(name) {
                host_items.insert(name.clone());
                if scan.has_host_win {
                    has_any_win = true;
                    host_wins_preserved += 1;
                }
            }
        }
        let any_bytes_marshal = cur_bytes.iter().any(&is_marshal_or_export);
        FixpointOutcome {
            bytes_items: cur_bytes,
            host_items,
            has_any_win,
            any_bytes_marshal,
            host_wins_preserved,
        }
    };

    // Pass 1: strict non-hot `$h2b` bridging (taints both unconditional and conditional loop
    // calls). If strict taint collapses the host region or poisons `JsExport`/host-win items,
    // retry Pass 2 allowing bridgeable `$h2b` calls inside conditional loop branches.
    let pass1 = run_fixpoint(&bytes_items, true);
    let pass1_poisoned_win = scans
        .iter()
        .any(|(n, s)| s.has_host_win && !s.requires_bytes && pass1.bytes_items.contains(n));
    let outcome = if !pass1.has_any_win
        || pass1.host_items.is_empty()
        || pass1.any_bytes_marshal
        || pass1_poisoned_win
    {
        let pass2 = run_fixpoint(&bytes_items, false);
        let pass2_improves = pass2.has_any_win
            && !pass2.host_items.is_empty()
            && ((!pass1.has_any_win || pass1.host_items.is_empty())
                || (pass1.any_bytes_marshal && !pass2.any_bytes_marshal)
                || pass2.host_wins_preserved > pass1.host_wins_preserved);
        if pass2_improves {
            pass2
        } else {
            pass1
        }
    } else {
        pass1
    };
    let FixpointOutcome {
        bytes_items,
        host_items,
        has_any_win,
        ..
    } = outcome;

    if !has_any_win || host_items.is_empty() {
        if host_str_debug_enabled() {
            eprintln!(
                "[host-str] disabled: host_items={} bytes_items={} has_win={has_any_win}",
                host_items.len(),
                bytes_items.len()
            );
        }
        return HostStrRegion::Disabled;
    }

    let mut h2b_adapters: BTreeMap<JsName, HostToBytesAdapter> = BTreeMap::new();
    for name in &host_items {
        if let Some(scan) = scans.get(name) {
            for (callee, _) in &scan.direct_calls {
                if bytes_items.contains(callee) && callee_carries_str(callee) {
                    if let Some(spec) = bridge_spec(callee) {
                        let needs_conv = spec.caller_location
                            || spec.result != HostBridgeKind::Pass
                            || spec.params.iter().any(|&p| p != HostBridgeKind::Pass);
                        if needs_conv {
                            h2b_adapters.insert(callee.clone(), spec);
                        }
                    } else {
                        return HostStrRegion::Disabled;
                    }
                }
            }
        }
    }

    let any_bytes_str_item = bytes_items.iter().any(|b| {
        scans.get(b).is_some_and(|s| s.touches_str)
            || table
                .get(b)
                .and_then(|i| static_item_ty(i).zip(i.jir.interns()))
                .is_some_and(|(sty, si)| ty_carries_js_str(&si.types, sty))
    });

    if !any_bytes_str_item && h2b_adapters.is_empty() && host_items.len() == scans.len() {
        if host_str_debug_enabled() {
            eprintln!(
                "[host-str] whole-program HostUtf16 ({} funcs)",
                host_items.len()
            );
        }
        return HostStrRegion::WholeProgram;
    }

    if host_str_debug_enabled() {
        eprintln!(
            "[host-str] partitioned HostUtf16: host_items={} bytes_items={} adapters={}",
            host_items.len(),
            bytes_items.len(),
            h2b_adapters.len()
        );
        if std::env::var("MIRES_HOST_STR_DEBUG").ok().as_deref() == Some("2") {
            for name in &host_items {
                eprintln!("[host-str]   HOST: {}", name.as_str());
            }
            for (name, scan) in &scans {
                if scan.touches_str && bytes_items.contains(name) {
                    eprintln!(
                        "[host-str]   BYTES: {} (req={} coupled={:?} calls={})",
                        name.as_str(),
                        scan.requires_bytes,
                        scan.coupled_items
                            .iter()
                            .map(JsName::as_str)
                            .collect::<Vec<_>>(),
                        scan.direct_calls.len()
                    );
                }
            }
        }
    }

    HostStrRegion::Partitioned(Box::new(ActiveHostStrRegion {
        host_items,
        h2b_adapters,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::{ItemKind, ItemMap, Linkage};
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{BlockTarget, FuncBuilder, SwitchCase};
    use crate::jir::semantic::{AbiSignature, DefinitionId, FnBody, InlineHint, Signature};
    use crate::jir::summary::ItemSummary;
    use crate::jir::types::{
        AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
        TypeDescriptor,
    };
    use mires_object::index_vec::IndexVec;
    use std::sync::Arc;

    fn mk_str_interns() -> (Interns, TypeId, TypeId, TypeId, TypeId, TypeId, TypeId) {
        let mut interns = Interns::new();
        let s_string = interns.intern_str("String");
        let s_len = interns.intern_str("len");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_bool = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_string = TypeId(6);
        let t_ref_mut_string = TypeId(7);

        let mk = |id: TypeId, kind: TypeKind, size: u64, indirect: bool| {
            let int = matches!(kind, TypeKind::Integer { .. }).then_some(IntFacts {
                signed: false,
                width: IntWidth::W32,
            });
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
                js: JsFacts {
                    int,
                    is_indirect: indirect,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };

        interns
            .types
            .insert(mk(t_unit, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk(t_bool, TypeKind::Bool, 1, false));
        let mut str_d = mk(t_str, TypeKind::Str, 0, true);
        str_d.layout = LayoutFacts::unknown(false);
        interns.types.insert(str_d);
        interns.types.insert(mk(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            8,
            false,
        ));
        let mut string_d = mk(
            t_string,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_string,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(s_len),
                        ty: t_u32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
        );
        string_d.adt_meta_mut().unwrap().candidate = RepresentationCandidate::String;
        interns.types.insert(string_d);
        interns.types.insert(mk(
            t_ref_mut_string,
            TypeKind::Reference {
                pointee: t_string,
                mutable: true,
            },
            4,
            false,
        ));
        (
            interns,
            t_unit,
            t_u32,
            t_bool,
            t_ref_str,
            t_string,
            t_ref_mut_string,
        )
    }

    #[test]
    fn native_str_pop_and_const_zero_ops_stay_host_utf16_while_nonzero_requires_bytes() {
        let (mut interns, t_unit, t_u32, t_bool, t_ref_str, _t_string, t_ref_mut_string) =
            mk_str_interns();
        let sym = interns.intern_str("std_op");
        let callee_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 50,
            },
            instantiation: 0,
        };

        // 1. `NativeStrPop` stays HostUtf16.
        let mut pb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_mut_string],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let ps = pb.param(t_ref_mut_string, OriginId(0));
        pb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_id,
                    link_name: sym,
                },
                args: vec![ps],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrPop),
            },
            OriginId(0),
        );
        pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let pop_fn = pb.finish();
        assert!(!func_locally_requires_bytes(&pop_fn, &interns));
        assert!(is_host_native_intercepted_op(
            StandardOperation::NativeStrPop,
            &[ps],
            None,
            &pop_fn,
            &interns.types,
            true,
        ));

        // 2. `StrIsCharBoundary(s, 0)` stays HostUtf16; `StrIsCharBoundary(s, 1)` requires Bytes.
        for (idx_bits, expect_bytes) in [(0u128, false), (1u128, true)] {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 2 + idx_bits as u64,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_bool,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let s = b.param(t_ref_str, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: idx_bits,
                    bytes: 4,
                }),
                t_u32,
                OriginId(0),
            );
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_id,
                        link_name: sym,
                    },
                    args: vec![s, c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrIsCharBoundary),
                },
                t_bool,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            let f = b.finish();
            assert_eq!(func_locally_requires_bytes(&f, &interns), expect_bytes);
            assert_eq!(
                is_host_native_intercepted_op(
                    StandardOperation::StrIsCharBoundary,
                    &[s, c],
                    Some(res),
                    &f,
                    &interns.types,
                    true,
                ),
                !expect_bytes
            );
        }

        // 3. `NativeStrReplaceSlice(s, 0, 0, rep)` stays HostUtf16; `(0, 1)` requires Bytes.
        for (end_bits, expect_bytes) in [(0u128, false), (1u128, true)] {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 10 + end_bits as u64,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_mut_string, t_ref_str],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let s = b.param(t_ref_mut_string, OriginId(0));
            let rep = b.param(t_ref_str, OriginId(0));
            let c0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                t_u32,
                OriginId(0),
            );
            let c1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: end_bits,
                    bytes: 4,
                }),
                t_u32,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_id,
                        link_name: sym,
                    },
                    args: vec![s, c0, c1, rep],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrReplaceSlice),
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let f = b.finish();
            assert_eq!(func_locally_requires_bytes(&f, &interns), expect_bytes);
            assert_eq!(
                is_host_native_intercepted_op(
                    StandardOperation::NativeStrReplaceSlice,
                    &[s, c0, c1, rep],
                    None,
                    &f,
                    &interns.types,
                    true,
                ),
                !expect_bytes
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises loop-varying, loop-invariant, and unconditional loop-call cases over a shared synthetic IR builder"
    )]
    fn conditional_loop_h2b_fallback_preserves_host_region_while_unconditional_taints() {
        let (mut interns, _t_unit, t_u32, _t_bool, t_ref_str, t_string, _t_ref_mut_string) =
            mk_str_interns();
        let sym_helper = interns.intern_str("bytes_helper");
        let sym_byte_at = interns.intern_str("str_byte_at");

        let helper_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 100,
            },
            instantiation: 0,
        };
        let export_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 101,
            },
            instantiation: 0,
        };
        let byte_at_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 102,
            },
            instantiation: 0,
        };

        // Bridgeable `bytes_helper(&str) -> &str` that internally calls `StrByteAt`.
        let helper_sig = Signature {
            arguments: vec![t_ref_str],
            result: t_ref_str,
            abi: AbiSignature {
                parameters: 1,
                inline: InlineHint::None,
                ..AbiSignature::default()
            },
        };
        let mut hb = FuncBuilder::new(helper_id, helper_sig.clone());
        let hs = hb.param(t_ref_str, OriginId(0));
        let idx = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            t_u32,
            OriginId(0),
        );
        let _b = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: byte_at_id,
                    link_name: sym_byte_at,
                },
                args: vec![hs, idx],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
            },
            t_u32,
            OriginId(0),
        );
        hb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hs)));
        let helper_func = hb.finish();
        assert!(is_sig_h2b_bridgeable(&helper_sig, &interns.types));

        enum CallerBranchMode {
            LoopVaryingConditional,
            LoopInvariantConditional,
            Unconditional,
        }

        let build_caller = |mode: CallerBranchMode| -> Func {
            let sig = Signature {
                arguments: vec![t_u32, t_ref_str],
                result: t_ref_str,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut cb = FuncBuilder::new(export_id, sig);
            let n = cb.param(t_u32, OriginId(0));
            let s = cb.param(t_ref_str, OriginId(0));
            let hdr = cb.block();
            let iter_v = cb.block_param(hdr, t_u32, OriginId(0));
            let body = cb.block();
            let cold = cb.block();
            let latch = cb.block();
            let exit = cb.block();
            cb.terminate(
                FuncBuilder::ENTRY,
                RTerm::Goto(BlockTarget::new(hdr, vec![n])),
            );
            cb.terminate(
                hdr,
                RTerm::Switch {
                    scrut: iter_v,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let (call_block, guard_scrut) = match mode {
                CallerBranchMode::LoopVaryingConditional => (cold, iter_v),
                CallerBranchMode::LoopInvariantConditional => (cold, n),
                CallerBranchMode::Unconditional => (body, iter_v),
            };
            let _res = cb.op(
                call_block,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: helper_id,
                        link_name: sym_helper,
                    },
                    args: vec![s],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_ref_str,
                OriginId(0),
            );
            cb.terminate(
                body,
                RTerm::Switch {
                    scrut: guard_scrut,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(1, cold)],
                    default: BlockTarget::bare(latch),
                },
            );
            cb.terminate(cold, RTerm::Goto(BlockTarget::bare(latch)));
            let one = cb.op(
                latch,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                t_u32,
                OriginId(0),
            );
            let next_v = cb.op(
                latch,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: iter_v,
                    r: one,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            cb.terminate(latch, RTerm::Goto(BlockTarget::new(hdr, vec![next_v])));
            cb.terminate(exit, RTerm::Return(Some(s)));
            cb.finish()
        };

        let shared = Arc::new(interns);
        let mk_link_item = |name: &str, id: ItemId, sig: Signature, exported: bool| {
            let mut it = LinkItem {
                name: JsName::new(name.to_owned()),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: if exported {
                    Linkage::exported(JsName::new(name.to_owned()))
                } else {
                    Linkage::internal()
                },
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: Default::default(),
            };
            let body = Body::Function(FnBody {
                item: id,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: if exported {
                    BodySemantic::JsExport
                } else {
                    BodySemantic::Ordinary
                },
                signature: sig,
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id));
            it.jir = crate::item::LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                shared.clone(),
            );
            it
        };

        let export_name = JsName::new("export_entry".to_owned());
        let helper_name = JsName::new("bytes_helper".to_owned());
        let _ = t_string;

        // 1. Loop-varying conditional in-loop call to bridgeable `bytes_helper`: Pass 2 keeps
        //    `export_entry` in `HostUtf16` with an `$h2b` adapter on `bytes_helper`!
        let cond_caller = build_caller(CallerBranchMode::LoopVaryingConditional);
        let table = BTreeMap::from([
            (
                export_name.clone(),
                mk_link_item("export_entry", export_id, cond_caller.sig.clone(), true),
            ),
            (
                helper_name.clone(),
                mk_link_item("bytes_helper", helper_id, helper_func.sig.clone(), false),
            ),
        ]);
        let funcs = BTreeMap::from([
            (export_name.clone(), Ok(&cond_caller)),
            (helper_name.clone(), Ok(&helper_func)),
        ]);
        let region_cond = compute_host_str_region(
            &table,
            &funcs,
            &BTreeMap::new(),
            &ItemIndex::new(),
            &DropGlueIndex::new(),
            &VtableIndex::new(),
            &[],
            true,
            true,
            false,
        );
        match region_cond {
            HostStrRegion::Partitioned(active) => {
                assert!(active.host_items.contains(&export_name));
                assert!(!active.host_items.contains(&helper_name));
                assert!(active.h2b_adapters.contains_key(&helper_name));
            }
            other => panic!("expected Partitioned HostUtf16 via Pass 2 fallback, got {other:?}"),
        }

        // 2. Loop-invariant conditional in-loop call (`if n == 1` where `n` is defined outside the
        //    loop): executes on 100% of iterations when taken, so Pass 2 must NOT relax it into a
        //    per-iteration `$h2b` roundtrip -> taints caller back to `Bytes` (Disabled)!
        let inv_caller = build_caller(CallerBranchMode::LoopInvariantConditional);
        let funcs_inv = BTreeMap::from([
            (export_name.clone(), Ok(&inv_caller)),
            (helper_name.clone(), Ok(&helper_func)),
        ]);
        let region_inv = compute_host_str_region(
            &table,
            &funcs_inv,
            &BTreeMap::new(),
            &ItemIndex::new(),
            &DropGlueIndex::new(),
            &VtableIndex::new(),
            &[],
            true,
            true,
            false,
        );
        assert!(
            matches!(region_inv, HostStrRegion::Disabled),
            "loop-invariant guarded in-loop Bytes call must taint caller even in Pass 2, got {region_inv:?}"
        );

        // 3. Unconditional in-loop call to `bytes_helper`: still taints `export_entry` -> Disabled!
        let uncond_caller = build_caller(CallerBranchMode::Unconditional);
        let funcs_uncond = BTreeMap::from([
            (export_name, Ok(&uncond_caller)),
            (helper_name, Ok(&helper_func)),
        ]);
        let region_uncond = compute_host_str_region(
            &table,
            &funcs_uncond,
            &BTreeMap::new(),
            &ItemIndex::new(),
            &DropGlueIndex::new(),
            &VtableIndex::new(),
            &[],
            true,
            true,
            false,
        );
        assert!(
            matches!(region_uncond, HostStrRegion::Disabled),
            "unconditional in-loop Bytes call must still taint caller, got {region_uncond:?}"
        );
    }

    #[test]
    fn pointer_coercion_from_string_free_closure_or_fndef_does_not_require_bytes() {
        let (mut interns, _t_unit, t_u32, _t_bool, _t_str, _t_ref_str, t_string) = mk_str_interns();
        let mk_desc = |id: TypeId, kind: TypeKind, size: u64| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        };

        let def_clos_u32 = DefinitionId {
            crate_id: 9,
            local_hash: 1,
        };
        let def_clos_str = DefinitionId {
            crate_id: 9,
            local_hash: 2,
        };
        let def_fndef = DefinitionId {
            crate_id: 9,
            local_hash: 3,
        };
        let t_clos_u32 = TypeId(40);
        let t_clos_str = TypeId(41);
        let t_dyn_fn = TypeId(42);
        let t_box_clos_u32 = TypeId(43);
        let t_box_clos_str = TypeId(44);
        let t_box_dyn_fn = TypeId(45);
        let t_fndef = TypeId(46);
        let t_fnptr = TypeId(47);

        let sig_id = mires_object::jir::interns::SigId(0);
        interns.types.insert(mk_desc(
            t_clos_u32,
            TypeKind::Closure {
                def: def_clos_u32,
                upvars: vec![t_u32],
                fn_pointer_shim: None,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            t_clos_str,
            TypeKind::Closure {
                def: def_clos_str,
                upvars: vec![t_string],
                fn_pointer_shim: None,
            },
            12,
        ));
        interns.types.insert(mk_desc(
            t_dyn_fn,
            TypeKind::Dynamic {
                principal: None,
                auto: Vec::new(),
            },
            0,
        ));
        interns.types.insert(mk_desc(
            t_box_clos_u32,
            TypeKind::RawPointer {
                pointee: t_clos_u32,
                mutable: true,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            t_box_clos_str,
            TypeKind::RawPointer {
                pointee: t_clos_str,
                mutable: true,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            t_box_dyn_fn,
            TypeKind::RawPointer {
                pointee: t_dyn_fn,
                mutable: true,
            },
            8,
        ));
        interns.types.insert(mk_desc(
            t_fndef,
            TypeKind::FnDef {
                def: def_fndef,
                sig: sig_id,
                instance: None,
            },
            0,
        ));
        interns
            .types
            .insert(mk_desc(t_fnptr, TypeKind::FnPtr { sig: sig_id }, 4));

        let mk_cast_fn = |kind: CastKind, from: TypeId, to: TypeId| {
            let item = ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 99,
                },
                instantiation: 0,
            };
            let sig = Signature {
                arguments: vec![from],
                result: to,
                abi: AbiSignature {
                    parameters: 1,
                    ..Default::default()
                },
            };
            let mut b = FuncBuilder::new(item, sig);
            let p = b.param(from, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind,
                    v: p,
                    from,
                    to,
                },
                to,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            b.finish()
        };

        // 1. Unsizing a string-free closure `Box<Closure([u32])> -> Box<dyn Fn>` must NOT require Bytes.
        let f_u32_dyn = mk_cast_fn(CastKind::PointerCoercion, t_box_clos_u32, t_box_dyn_fn);
        assert!(
            !func_locally_requires_bytes(&f_u32_dyn, &interns),
            "string-free closure unsizing to dyn Fn must not require Bytes"
        );

        // 2. Reifying a string-free `FnDef -> fn(...)` must NOT require Bytes.
        let f_fndef = mk_cast_fn(CastKind::PointerCoercion, t_fndef, t_fnptr);
        assert!(
            !func_locally_requires_bytes(&f_fndef, &interns),
            "FnDef -> FnPtr coercion must not require Bytes"
        );

        // 3. Unsizing a String-capturing closure MUST still require Bytes.
        let f_str_dyn = mk_cast_fn(CastKind::PointerCoercion, t_box_clos_str, t_box_dyn_fn);
        assert!(
            func_locally_requires_bytes(&f_str_dyn, &interns),
            "String-capturing closure unsizing to dyn Fn must still require Bytes"
        );

        // 4. Transmuting into `dyn Fn` MUST still require Bytes.
        let f_transmute = mk_cast_fn(CastKind::Transmute, t_box_clos_u32, t_box_dyn_fn);
        assert!(
            func_locally_requires_bytes(&f_transmute, &interns),
            "Transmute to dyn Fn must remain fail-closed (requires Bytes)"
        );
    }
}
