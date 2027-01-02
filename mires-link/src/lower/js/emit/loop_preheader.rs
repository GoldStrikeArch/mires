//! Typed Phase-C loop-preheader hoisting driven by JIR-R SSA dominance and `Region::Loop`.
//!
//! Replaces untyped JS-AST loop-invariant property/window hoisting with five sound, typed
//! preheader bindings emitted directly before `while` / `for (;;)` loops in `Emitter::loop_into`:
//!
//! - **T2 (`resolved_fn_addrs`)**: loop-invariant `__rt.resolve_fn_addr(fn_ptr)` for indirect
//!   calls when `has_int_to_ptr()`.
//! - **T4a (`slice_lanes`)**: loop-invariant fat-slice scalar lane caching (`buf = s.$b`,
//!   `off = s.$o`, `len = s.$l`) hoisting only the lanes actually read in the loop while keeping
//!   `expr_of(s)` intact for whole-slice escapes.
//! - **T5 (`zero_off_slices`)**: zero-offset read-only `subarray`/`slice` view for loop-invariant
//!   shared `&[FreezeScalar]` / fat `&str` slices with non-zero offset and profitable inner/hot
//!   indexed reads, consumed exclusively by pure value reads (`WalkPurpose::ReadValue` and
//!   deref-only `slice_get_unchecked`) so pointer identity (`ptr::eq`) is preserved.
//! - **T6 (`soa_cols` / `soa_vec_bufs`)**: loop-invariant Structure-of-Arrays column caching for
//!   SoA slices, SoA arrays, and non-reallocating SoA `Vec<T, Global>`s with zero loop cloning.
//! - **T8b (`unwindowed_ptrs` / `array_refs`)**: loop-invariant `__rt.unwindow` (including T8a
//!   proven-window and proven-non-window fast paths) and `raw_array_to_ref` preheader bindings,
//!   guarded against 0-trip nullable/dangling raw pointers and whole-array slot overwrites.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{
    Dominators, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, SoaVecAction, ValueId,
};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::semantic::{
    CallSemantic, CastKind, ConstTree, DropGlue, StandardOperation, UnaryOp,
};
use mires_object::jir::types::{AdtKind, PointerForm, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;
use structurizer::Region;

use crate::lower::plan::{BlockPayload, CopyOperand, RScrut};
use crate::plan::soa_vec::{SoaAggregate, SoaChildKind, SoaColIdx, SoaLayout};

use super::super::ast_util::{is_pure_atom, is_zero_num};
use super::super::ptr::{parse_slice_literal, parse_slot_literal, SlotLiteralKind, WindowSlotExpr};
use super::super::{rvalue, shim_call, value, JsCx, Res};

/// Hoisted scalar lane bindings for a loop-invariant fat slice `s`.
#[derive(Clone, Debug, Default)]
pub(in crate::lower::js) struct SliceLaneBinding {
    pub(in crate::lower::js) buf: Option<Expr>,
    pub(in crate::lower::js) off: Option<Expr>,
    pub(in crate::lower::js) len: Option<Expr>,
}

/// Hoisted unwindowed `(buf, off)` scalar bindings for a loop-invariant `[E; N]` slot pointer.
#[derive(Clone, Debug)]
pub(in crate::lower::js) struct UnwindowedSlotBinding {
    pub(in crate::lower::js) buf: Expr,
    pub(in crate::lower::js) off: Expr,
}

/// Canonical lookup key for a hoisted SoA column container expression.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(in crate::lower::js) enum SoaColsKey {
    /// Direct JS identifier holding `SoaCols` (e.g. `s$buf`, hoisted `$tN`, or SoA array `a`).
    Ident(String),
    /// `v.buf` for a loop-invariant non-reallocating SoA `Vec` identifier `v`.
    VecBuf(String),
    /// `s.$b` for a loop-invariant SoA slice identifier `s`.
    SliceBuf(String),
}

impl SoaColsKey {
    pub(in crate::lower::js) fn from_expr(expr: &Expr) -> Option<Self> {
        match expr {
            Expr::Ident(name) => Some(Self::Ident(name.clone())),
            Expr::Member(obj, prop) => {
                let Expr::Ident(base) = obj.as_ref() else {
                    return None;
                };
                if prop == "buf" {
                    Some(Self::VecBuf(base.clone()))
                } else if prop == ptr::BUF {
                    Some(Self::SliceBuf(base.clone()))
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

/// Active scoped loop-preheader bindings on [`super::super::EmitState`].
#[derive(Default)]
pub(in crate::lower::js) struct LoopHoistState {
    /// T2: loop-invariant indirect callee `ValueId` -> hoisted `__rt.resolve_fn_addr` temp ident.
    pub(in crate::lower::js) resolved_fn_addrs: BTreeMap<ValueId, String>,
    /// T4a: loop-invariant fat slice `ValueId` -> hoisted `(buf, off, len)` scalar lane exprs.
    pub(in crate::lower::js) slice_lanes: BTreeMap<ValueId, SliceLaneBinding>,
    /// T5: loop-invariant shared read-only slice `ValueId` -> hoisted zero-offset view temp ident.
    pub(in crate::lower::js) zero_off_slices: BTreeMap<ValueId, String>,
    /// T6: `(SoaColsKey, col_name)` -> hoisted TypedArray/Array column temp ident.
    pub(in crate::lower::js) soa_cols: BTreeMap<(SoaColsKey, String), String>,
    /// T6: loop-invariant non-reallocating SoA `Vec` ident -> hoisted `SoaCols` (`v.buf`) temp ident.
    pub(in crate::lower::js) soa_vec_bufs: BTreeMap<String, String>,
    /// T8b: `(ptr_val, array_len)` -> hoisted unwindowed `(buf, off)` scalar expressions.
    pub(in crate::lower::js) unwindowed_ptrs: BTreeMap<(ValueId, u64), UnwindowedSlotBinding>,
    /// T8b: `(ptr_ident, peeled_pointee, array_len)` -> hoisted `raw_array_to_ref` temp ident.
    pub(in crate::lower::js) array_refs: BTreeMap<(String, TypeId, u64), String>,
}

impl LoopHoistState {
    /// Returns the hoisted `$l` length expression for fat slice `v`, if active.
    #[inline]
    pub(in crate::lower::js) fn slice_len(&self, v: ValueId) -> Option<&Expr> {
        self.slice_lanes.get(&v)?.len.as_ref()
    }

    /// Returns the hoisted `($b, $o)` expressions for fat slice `v`, if both are active.
    #[inline]
    pub(in crate::lower::js) fn slice_buf_off(&self, v: ValueId) -> Option<(Expr, Expr)> {
        let binding = self.slice_lanes.get(&v)?;
        Some((binding.buf.clone()?, binding.off.clone()?))
    }

    /// Looks up a preheader-hoisted SoA column temp identifier for `(buf_expr, col_name)`.
    #[inline]
    pub(in crate::lower::js) fn lookup_soa_col(
        &self,
        buf_expr: &Expr,
        col_name: &str,
    ) -> Option<&str> {
        if self.soa_cols.is_empty() {
            return None;
        }
        let key = SoaColsKey::from_expr(buf_expr)?;
        self.soa_cols
            .get(&(key, col_name.to_owned()))
            .map(String::as_str)
    }

    /// Looks up a preheader-hoisted `SoaCols` temp identifier for `v.buf` (when `expr` is `v.buf`
    /// for an active non-reallocating loop-invariant SoA `Vec`).
    #[inline]
    pub(in crate::lower::js) fn lookup_soa_vec_buf(&self, expr: &Expr) -> Option<&str> {
        if self.soa_vec_bufs.is_empty() {
            return None;
        }
        let Expr::Member(obj, prop) = expr else {
            return None;
        };
        if prop != "buf" {
            return None;
        }
        let Expr::Ident(base) = obj.as_ref() else {
            return None;
        };
        self.soa_vec_bufs.get(base).map(String::as_str)
    }

    /// Resolves `buf.<col_name>` to a preheader-hoisted column temp when active, else
    /// `jsast::member(buf, col_name)`.
    #[inline]
    pub(in crate::lower::js) fn soa_col_expr(&self, buf: Expr, col_name: &str) -> Expr {
        if let Some(hoisted) = self.lookup_soa_col(&buf, col_name) {
            jsast::id(hoisted.to_owned())
        } else {
            jsast::member(buf, col_name.to_owned())
        }
    }

    /// True iff `name` is an immutable preheader-hoisted `SoaCols` buffer identifier (either
    /// from `soa_vec_bufs` or a hoisted SoA slice `$b` temp in `soa_cols`), safe to reread
    /// across loop iterations without re-pinning into a fresh per-iteration temp.
    #[inline]
    pub(in crate::lower::js) fn is_hoisted_soa_buf_ident(&self, name: &str) -> bool {
        self.soa_vec_bufs.values().any(|v| v == name)
            || self
                .soa_cols
                .keys()
                .any(|(k, _)| matches!(k, SoaColsKey::Ident(id) if id == name))
    }
}

/// Undo token returned by [`enter_loop`] and consumed by [`exit_loop`] to restore outer loop
/// preheader state cleanly (even across early error returns).
#[derive(Default)]
pub(super) struct LoopHoistGuard {
    resolved_fn_addrs: Vec<(ValueId, Option<String>)>,
    slice_lanes: Vec<(ValueId, Option<SliceLaneBinding>)>,
    zero_off_slices: Vec<(ValueId, Option<String>)>,
    soa_cols: Vec<((SoaColsKey, String), Option<String>)>,
    soa_vec_bufs: Vec<(String, Option<String>)>,
    unwindowed_ptrs: Vec<((ValueId, u64), Option<UnwindowedSlotBinding>)>,
    array_refs: Vec<((String, TypeId, u64), Option<String>)>,
}

/// Structural and dataflow summary of one `Region::Loop` body.
struct LoopSummary {
    loop_blocks: BTreeSet<RBlockId>,
    has_nested_loop: bool,
    nested_loops: Vec<BTreeSet<RBlockId>>,
    entry_block: Option<RBlockId>,
    uncond_body_blocks: BTreeSet<RBlockId>,
    loop_has_calls: bool,
    loop_written_vals: BTreeSet<ValueId>,
    loop_written_names: BTreeSet<String>,
    entry_params_mutated: BTreeSet<ValueId>,
}

/// Analyzes `body` of a `Region::Loop`, emits all sound loop-invariant preheader bindings into
/// `out` before the loop, activates them on `cx.state.loop_hoist`, and returns a restore token.
pub(super) fn enter_loop(
    cx: &mut JsCx<'_>,
    body: &Region<BlockPayload, RScrut>,
    out: &mut Vec<Stmt>,
) -> Res<LoopHoistGuard> {
    let mut guard = LoopHoistGuard::default();
    if !cx.opts.is_optimized() {
        return Ok(guard);
    }

    let summary = summarize_loop(cx, body);
    if summary.loop_blocks.is_empty() {
        return Ok(guard);
    }

    // Lazily compute function dominators once per optimized function with a loop.
    let func = cx.env.func;
    if cx.state.dominators.is_none() {
        cx.state.dominators = Some(Dominators::of(func));
    }

    // 1. T2: loop-invariant `__rt.resolve_fn_addr`.
    if cx.has_int_to_ptr() {
        hoist_resolve_fn_addrs(cx, &summary, out, &mut guard);
    }

    // 2. T4a: loop-invariant fat-slice cached scalar lanes (`$b`, `$o`, `$l`).
    hoist_slice_lanes(cx, &summary, out, &mut guard);

    // 3. T5: typed zero-offset read-only slice view (`subarray` / `slice`).
    hoist_zero_off_slices(cx, &summary, out, &mut guard);

    // 4. T6: typed SoA column preheader caching (slices, arrays, non-reallocating Vecs).
    if cx.plans.soa.is_some_and(|s| !s.is_empty()) {
        hoist_soa_cols(cx, &summary, out, &mut guard);
    }

    // 5. T8b: loop-invariant `__rt.unwindow` (with T8a fast paths) and `raw_array_to_ref`.
    hoist_unwindow_and_array_refs(cx, &summary, out, &mut guard);

    Ok(guard)
}

/// Restores `cx.state.loop_hoist` to its exact pre-loop state.
pub(super) fn exit_loop(cx: &mut JsCx<'_>, guard: LoopHoistGuard) {
    fn restore<K: Ord, V>(map: &mut BTreeMap<K, V>, undo: Vec<(K, Option<V>)>) {
        for (k, prev) in undo.into_iter().rev() {
            match prev {
                Some(v) => {
                    map.insert(k, v);
                }
                None => {
                    map.remove(&k);
                }
            }
        }
    }
    let st = &mut cx.state.loop_hoist;
    restore(&mut st.resolved_fn_addrs, guard.resolved_fn_addrs);
    restore(&mut st.slice_lanes, guard.slice_lanes);
    restore(&mut st.zero_off_slices, guard.zero_off_slices);
    restore(&mut st.soa_cols, guard.soa_cols);
    restore(&mut st.soa_vec_bufs, guard.soa_vec_bufs);
    restore(&mut st.unwindowed_ptrs, guard.unwindowed_ptrs);
    restore(&mut st.array_refs, guard.array_refs);
}

// =================================================================================================
// Loop Structure & Invariance Analysis
// =================================================================================================

fn collect_region_blocks(region: &Region<BlockPayload, RScrut>, out: &mut BTreeSet<RBlockId>) {
    let mut stack = vec![region];
    while let Some(cur) = stack.pop() {
        match cur {
            Region::Seq(items) => {
                for item in items.iter().rev() {
                    stack.push(item);
                }
            }
            Region::Block(BlockPayload::Block { id, .. }) => {
                out.insert(*id);
            }
            Region::Block(BlockPayload::EdgeSplit(_))
            | Region::LetTmp { .. }
            | Region::SetSel { .. }
            | Region::Break(_)
            | Region::Continue(_)
            | Region::Return
            | Region::Unreachable
            | Region::Throw => {}
            Region::Labeled { body, .. } | Region::Loop { body, .. } => stack.push(body),
            Region::If { then_, else_, .. } => {
                stack.push(else_);
                stack.push(then_);
            }
            Region::Switch { arms, default, .. } => {
                stack.push(default);
                for arm in arms.iter().rev() {
                    stack.push(&arm.body);
                }
            }
            Region::Dispatch { cases, .. } => {
                for (_, case_body) in cases.iter().rev() {
                    stack.push(case_body);
                }
            }
        }
    }
}

/// Finds the first unconditional `BlockPayload::Block` executed upon entering `body`, if any.
fn find_entry_block(mut region: &Region<BlockPayload, RScrut>) -> Option<RBlockId> {
    loop {
        match region {
            Region::Block(BlockPayload::Block { id, .. }) => return Some(*id),
            Region::Labeled { body, .. } => region = body,
            Region::Seq(items) => {
                let mut found = None;
                for item in items {
                    if matches!(item, Region::Block(BlockPayload::EdgeSplit(_))) {
                        continue;
                    }
                    found = find_entry_block(item);
                    break;
                }
                return found;
            }
            _ => return None,
        }
    }
}

/// Collects blocks that run unconditionally on every non-exiting iteration of `body` (top-level
/// sequence blocks and the direct `then_` body of a `while`-shaped header `If { else_: Break }`,
/// excluding nested conditionals and nested loops).
fn collect_uncond_body_blocks(body: &Region<BlockPayload, RScrut>, out: &mut BTreeSet<RBlockId>) {
    let mut stack: Vec<(&Region<BlockPayload, RScrut>, bool)> = vec![(body, true)];
    while let Some((cur, allow_while_header)) = stack.pop() {
        match cur {
            Region::Block(BlockPayload::Block { id, .. }) => {
                out.insert(*id);
            }
            Region::Labeled { body, .. } => {
                stack.push((body, allow_while_header));
            }
            Region::Seq(items) => {
                for item in items.iter().rev() {
                    stack.push((item, allow_while_header));
                }
            }
            Region::If { then_, else_, .. }
                if allow_while_header && region_always_exits_loop(else_) =>
            {
                stack.push((then_, false));
            }
            Region::If { then_, else_, .. }
                if allow_while_header && region_always_exits_loop(then_) =>
            {
                stack.push((else_, false));
            }
            _ => {}
        }
    }
}

/// True iff every control-flow path through `region` immediately exits the enclosing loop
/// (`Break`, `Return`, `Throw`, or `Unreachable`) without continuing to another iteration.
fn region_always_exits_loop(region: &Region<BlockPayload, RScrut>) -> bool {
    let mut stack = vec![region];
    while let Some(cur) = stack.pop() {
        match cur {
            Region::Break(_) | Region::Return | Region::Throw | Region::Unreachable => {}
            Region::Labeled { body, .. } => stack.push(body),
            Region::Seq(items) => {
                let Some(last) = items.last() else {
                    return false;
                };
                stack.push(last);
            }
            Region::If { then_, else_, .. } => {
                stack.push(then_);
                stack.push(else_);
            }
            _ => return false,
        }
    }
    true
}

fn record_written_val_names(cx: &JsCx<'_>, v: ValueId, out: &mut BTreeSet<String>) {
    if let Some(name) = cx.name_of(v) {
        out.insert(name.to_owned());
        if cx.plan.physical_slices.contains(&v) {
            out.insert(format!("{name}$buf"));
            out.insert(format!("{name}$off"));
            out.insert(format!("{name}$len"));
        } else if cx.plan.physical_slots.contains(&v) {
            out.insert(format!("{name}$buf"));
            out.insert(format!("{name}$off"));
        }
        if cx.is_i64_pair_value(v) {
            let (lo, hi) = super::super::i64_pair::pair_names(name);
            out.insert(lo);
            out.insert(hi);
        }
    }
}

fn summarize_loop(cx: &JsCx<'_>, body: &Region<BlockPayload, RScrut>) -> LoopSummary {
    let mut loop_blocks = BTreeSet::new();
    let mut loop_edges = BTreeSet::new();
    let mut has_nested_loop = false;
    let mut nested_loops = Vec::new();

    let mut stack = vec![body];
    while let Some(cur) = stack.pop() {
        match cur {
            Region::Seq(items) => {
                for item in items.iter().rev() {
                    stack.push(item);
                }
            }
            Region::Block(payload) => {
                if let BlockPayload::Block { id, .. } = *payload {
                    loop_blocks.insert(id);
                }
                if let Some(edge) = payload.edge() {
                    loop_edges.insert(edge);
                }
            }
            Region::Labeled { body, .. } => stack.push(body),
            Region::Loop { body: inner, .. } => {
                has_nested_loop = true;
                let mut inner_blocks = BTreeSet::new();
                collect_region_blocks(inner, &mut inner_blocks);
                if !inner_blocks.is_empty() {
                    nested_loops.push(inner_blocks);
                }
                stack.push(inner);
            }
            Region::Dispatch { cases, .. } => {
                has_nested_loop = true;
                for (_, case_body) in cases.iter().rev() {
                    stack.push(case_body);
                }
            }
            Region::If { then_, else_, .. } => {
                stack.push(else_);
                stack.push(then_);
            }
            Region::Switch { arms, default, .. } => {
                stack.push(default);
                for arm in arms.iter().rev() {
                    stack.push(&arm.body);
                }
            }
            Region::LetTmp { .. }
            | Region::SetSel { .. }
            | Region::Break(_)
            | Region::Continue(_)
            | Region::Return
            | Region::Unreachable
            | Region::Throw => {}
        }
    }

    let entry_block = find_entry_block(body);
    let mut uncond_body_blocks = BTreeSet::new();
    collect_uncond_body_blocks(body, &mut uncond_body_blocks);

    // Check whether entry block `RBlockId(0)` is inside the loop and which entry parameters
    // receive non-self backedge arguments.
    let mut entry_params_mutated = BTreeSet::new();
    if loop_blocks.contains(&RBlockId(0)) {
        let entry_params = &cx.func.blocks[RBlockId(0)].params;
        for &b in &loop_blocks {
            let mut check_target = |target: &mires_jir_ssa::repr::BlockTarget| {
                if target.block == RBlockId(0) {
                    for (idx, &param) in entry_params.iter().enumerate() {
                        if target.args.get(idx).copied() != Some(param) {
                            entry_params_mutated.insert(param);
                        }
                    }
                }
            };
            match &cx.func.blocks[b].term {
                RTerm::Goto(t) => check_target(t),
                RTerm::Switch { cases, default, .. } => {
                    for c in cases {
                        check_target(&c.target);
                    }
                    check_target(default);
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    check_target(normal);
                    check_target(unwind);
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
            }
        }
    }

    let mut loop_has_calls = false;
    let mut loop_written_vals = BTreeSet::new();
    let mut loop_written_names = BTreeSet::new();

    for &b in &loop_blocks {
        let blk = &cx.func.blocks[b];
        if matches!(blk.term, RTerm::Invoke { .. }) {
            loop_has_calls = true;
        }
        for &param in &blk.params {
            if b != RBlockId(0) || entry_params_mutated.contains(&param) {
                loop_written_vals.insert(param);
                record_written_val_names(cx, param, &mut loop_written_names);
            }
        }
        for op in blk.all_ops() {
            if matches!(op.kind, OpKind::Call { .. }) {
                loop_has_calls = true;
            }
            if let Some(res) = op.result {
                loop_written_vals.insert(res);
                record_written_val_names(cx, res, &mut loop_written_names);
            }
            if let OpKind::CellStore { cell, .. } | OpKind::CellAlloc(cell) = &op.kind {
                if let Some(cname) = cx.plan.cell_names.get(cell) {
                    loop_written_names.insert(cname.clone());
                }
            }
        }
    }

    // Collect every edge copy emitted inside `body` or originating from `loop_blocks`.
    for (edge, copies) in &cx.plan.copies {
        if loop_edges.contains(edge) || loop_blocks.contains(&edge.from) {
            for copy in copies {
                if let CopyOperand::Value(dst) = copy.dst {
                    loop_written_vals.insert(dst);
                    record_written_val_names(cx, dst, &mut loop_written_names);
                }
            }
        }
    }

    LoopSummary {
        loop_blocks,
        has_nested_loop,
        nested_loops,
        entry_block,
        uncond_body_blocks,
        loop_has_calls,
        loop_written_vals,
        loop_written_names,
        entry_params_mutated,
    }
}

fn def_block_of(cx: &mut JsCx<'_>, v: ValueId) -> Option<RBlockId> {
    if let Some((blk, _)) = cx.env.defs.get(v).and_then(|d| *d) {
        return Some(RBlockId(blk));
    }
    let param_map = cx.state.block_param_defs.get_or_insert_with(|| {
        let mut map = BTreeMap::new();
        for (bi, blk) in cx.env.func.blocks.iter_enumerated() {
            for &p in &blk.params {
                map.insert(p, bi);
            }
        }
        map
    });
    param_map.get(&v).copied()
}

/// Returns the already-bound pure JS expression of non-inline value `v` without triggering lazy
/// inline evaluation or side effects.
fn bound_invariant_expr(cx: &JsCx<'_>, v: ValueId) -> Option<Expr> {
    if cx.is_inline(v)
        || cx.is_zst_value(v)
        || cx.is_soa_boxed_value(v)
        || cx.is_i64_pair_value(v)
        || cx.is_i128_limbs_value(v)
        || cx.state.special_value(v).is_some()
        || cx.env.ptr_to_int.sunk_addrs.contains_key(&v)
    {
        return None;
    }
    if let Some(expr) = cx.state.get_expr(v) {
        return Some(expr.clone());
    }
    let name = cx.name_of(v)?;
    if cx.plan.physical_slices.contains(&v) {
        return Some(ptr::fat_slice(
            jsast::id(format!("{name}$buf")),
            jsast::id(format!("{name}$off")),
            jsast::id(format!("{name}$len")),
        ));
    }
    if cx.is_plain_physical_slot_local(v) {
        return Some(ptr::slot(
            jsast::id(format!("{name}$buf")),
            jsast::id(format!("{name}$off")),
        ));
    }
    Some(jsast::id(name))
}

fn is_pure_atom_unwritten(expr: &Expr, written: &BTreeSet<String>) -> bool {
    match expr {
        Expr::Ident(name) => !written.contains(name),
        other => is_pure_atom(other),
    }
}

fn is_pure_invariant_expr(expr: &Expr, written: &BTreeSet<String>) -> bool {
    if is_pure_atom_unwritten(expr, written) {
        return true;
    }
    let Some(slot) = parse_slot_literal(expr) else {
        return false;
    };
    if !is_pure_atom_unwritten(slot.buf, written) || !is_pure_atom_unwritten(slot.off, written) {
        return false;
    }
    match slot.kind {
        SlotLiteralKind::Plain => true,
        SlotLiteralKind::Slice { len } => is_pure_atom_unwritten(len, written),
        SlotLiteralKind::Window { width } => is_pure_atom_unwritten(width, written),
        SlotLiteralKind::OwnedField { flag } => is_pure_atom_unwritten(flag, written),
        SlotLiteralKind::Extended => false,
    }
}

/// Strict, ironclad loop-invariance check over JIR-R dominance, emission order, and JS bindings.
fn is_loop_invariant(cx: &mut JsCx<'_>, summary: &LoopSummary, v: ValueId) -> bool {
    if cx.is_inline(v) || summary.loop_written_vals.contains(&v) {
        return false;
    }
    let Some(def_blk) = def_block_of(cx, v) else {
        return false;
    };
    let is_entry_param = cx.env.func.blocks[RBlockId(0)].params.contains(&v);
    let doms = cx
        .state
        .dominators
        .as_ref()
        .expect("dominators initialized in enter_loop");

    if is_entry_param {
        if summary.loop_blocks.contains(&RBlockId(0)) && summary.entry_params_mutated.contains(&v) {
            return false;
        }
        if !summary
            .loop_blocks
            .iter()
            .all(|&b| doms.dominates(RBlockId(0), b))
        {
            return false;
        }
    } else {
        if summary.loop_blocks.contains(&def_blk) || !cx.state.emitted_blocks.contains(&def_blk) {
            return false;
        }
        if !summary
            .loop_blocks
            .iter()
            .all(|&b| doms.dominates(def_blk, b))
        {
            return false;
        }
        // If `v` is the result of an `Invoke` op, it is only defined on the `normal` edge (not
        // the `unwind` handler), so require `normal.block` to dominate every loop block.
        if let Some((blk_idx, op_idx)) = cx.env.defs.get(v).and_then(|d| *d) {
            let def_block = &cx.env.func.blocks[RBlockId(blk_idx)];
            if def_block.is_invoke_op(op_idx as usize) {
                let RTerm::Invoke { normal, .. } = &def_block.term else {
                    return false;
                };
                if !summary
                    .loop_blocks
                    .iter()
                    .all(|&b| doms.dominates(normal.block, b))
                {
                    return false;
                }
            }
        }
    }

    let Some(expr) = bound_invariant_expr(cx, v) else {
        return false;
    };
    is_pure_invariant_expr(&expr, &summary.loop_written_names)
}

/// Returns `true` iff `v` is provably a valid non-null, non-`undefined` Rust value (rejecting
/// PEA `ConstTree::Unit` dummies, `MaybeUninit`/union fields, and arbitrary `RawPointer`s).
fn value_guaranteed_non_nullish(cx: &JsCx<'_>, v: ValueId) -> bool {
    let mut visited = BTreeSet::new();
    value_guaranteed_non_nullish_rec(cx, v, 0, &mut visited)
}

fn value_guaranteed_non_nullish_rec(
    cx: &JsCx<'_>,
    v: ValueId,
    depth: u8,
    visited: &mut BTreeSet<ValueId>,
) -> bool {
    if depth >= 8 {
        return false;
    }
    if !visited.insert(v) {
        return true;
    }
    let table = cx.table;
    let ty = cx.func.values[v].ty;
    if table.crosses_transparent_union(ty) {
        return false;
    }
    if !cx.ssa_value_may_be_undef_dummy(v) {
        return !value::is_raw(table, ty);
    }
    if let Some(op) = cx.def_of(v) {
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => {
                value_guaranteed_non_nullish_rec(cx, *src, depth + 1, visited)
            }
            OpKind::Cast {
                kind: CastKind::PointerCoercion | CastKind::Subtype,
                v: src,
                ..
            } => {
                !value::is_raw(table, ty)
                    && value_guaranteed_non_nullish_rec(cx, *src, depth + 1, visited)
            }
            OpKind::Field {
                base,
                variant: None,
                ..
            } => {
                let base_ty = cx.func.values[*base].ty;
                let base_peeled = table.peeled(base_ty);
                let is_plain_product = matches!(
                    value::kind(table, base_peeled),
                    Some(
                        TypeKind::Adt {
                            kind: AdtKind::Struct { .. },
                            ..
                        } | TypeKind::Tuple(_)
                    )
                );
                !value::is_raw(table, ty)
                    && is_plain_product
                    && !table.crosses_transparent_union(base_ty)
                    && value_guaranteed_non_nullish_rec(cx, *base, depth + 1, visited)
            }
            OpKind::Deref(p) => {
                let p_ty = cx.func.values[*p].ty;
                matches!(
                    value::kind(table, table.peeled(p_ty)),
                    Some(TypeKind::Reference { .. })
                ) && !table.crosses_transparent_union(p_ty)
                    && !value::is_raw(table, ty)
                    && value_guaranteed_non_nullish_rec(cx, *p, depth + 1, visited)
            }
            OpKind::BorrowView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Call { .. }
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_) => !value::is_raw(table, ty),
            OpKind::Const(ConstTree::Unit | ConstTree::Aggregate(_)) => false,
            _ => false,
        }
    } else {
        // Non-entry `BlockParam`: valid iff every incoming CFG edge passes a non-nullish value.
        if value::is_raw(table, ty) {
            return false;
        }
        let Some((blk_id, param_idx)) = cx
            .func
            .blocks
            .iter_enumerated()
            .find_map(|(bi, blk)| blk.params.iter().position(|&p| p == v).map(|pos| (bi, pos)))
        else {
            return false;
        };
        if blk_id == RBlockId(0) {
            return true;
        }
        let mut saw_edge = false;
        for blk in &cx.func.blocks {
            let mut check_target = |t: &mires_jir_ssa::repr::BlockTarget| -> bool {
                if t.block != blk_id {
                    return true;
                }
                saw_edge = true;
                let Some(&arg) = t.args.get(param_idx) else {
                    return false;
                };
                value_guaranteed_non_nullish_rec(cx, arg, depth + 1, visited)
            };
            let ok = match &blk.term {
                RTerm::Goto(t) => check_target(t),
                RTerm::Switch { cases, default, .. } => {
                    cases.iter().all(|c| check_target(&c.target)) && check_target(default)
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    check_target(normal) && check_target(unwind)
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => true,
            };
            if !ok {
                return false;
            }
        }
        saw_edge
    }
}

/// True iff `entry_block` unconditionally executes an op satisfying `matches_use` before any
/// potentially-trapping, unwinding, or effect-barrier op, making a preheader property read /
/// dereference 100% observationally equivalent even for nullable/dangling raw pointers on 0-trip
/// loops.
fn is_uncond_in_entry_block(
    cx: &JsCx<'_>,
    entry_block: Option<RBlockId>,
    matches_use: impl Fn(&Op) -> bool,
) -> bool {
    let Some(entry_id) = entry_block else {
        return false;
    };
    let blk = &cx.func.blocks[entry_id];
    for (idx, op) in blk.all_ops().enumerate() {
        if blk.is_invoke_op(idx) {
            return false;
        }
        if matches_use(op) {
            return true;
        }
        let eff = op.effects();
        if eff.may_panic_or_abort() || eff.is_effect_barrier() {
            return false;
        }
    }
    false
}

/// Returns `true` when `op` may mutate arbitrary memory or execute an unknown call.
fn op_may_mutate_memory_or_call(op: &Op) -> bool {
    let eff = op.effects();
    eff.may_mutate_memory() || eff.calls_unknown() || eff.host_visible()
}

// =================================================================================================
// T2 — Loop-Invariant `ResolveFnAddr` Preheader Binding
// =================================================================================================

fn hoist_resolve_fn_addrs(
    cx: &mut JsCx<'_>,
    summary: &LoopSummary,
    out: &mut Vec<Stmt>,
    guard: &mut LoopHoistGuard,
) {
    let mut candidates = BTreeSet::new();
    for &b in &summary.loop_blocks {
        for op in cx.func.blocks[b].all_ops() {
            if let OpKind::Call {
                callee: RCallee::Indirect { function, .. },
                ..
            } = &op.kind
            {
                candidates.insert(*function);
            }
        }
    }
    for fn_val in candidates {
        if cx.state.loop_hoist.resolved_fn_addrs.contains_key(&fn_val)
            || !is_loop_invariant(cx, summary, fn_val)
        {
            continue;
        }
        let Some(fn_expr) = bound_invariant_expr(cx, fn_val) else {
            continue;
        };
        if cx.is_known_callable_fn_ptr(fn_val, &fn_expr) {
            continue;
        }
        let (bind, tmp) = cx.temp_var(shim_call(ShimHelper::ResolveFnAddr, vec![fn_expr]));
        out.push(bind);
        let prev = cx.state.loop_hoist.resolved_fn_addrs.insert(fn_val, tmp);
        guard.resolved_fn_addrs.push((fn_val, prev));
    }
}

// =================================================================================================
// T4a — Loop-Invariant Fat-Slice Cached Scalar Lanes
// =================================================================================================

#[derive(Clone, Copy, Default)]
struct SliceLaneNeeds {
    buf_off: bool,
    len: bool,
}

fn is_hoistable_fat_slice_ty(cx: &JsCx<'_>, ty: TypeId) -> Option<(bool, bool)> {
    let table = cx.table;
    if table.pointer_form(ty) != Some(PointerForm::FatSlice) {
        return None;
    }
    let peeled = table.peeled(ty);
    let (is_safe_ref, pointee) = match value::kind(table, peeled)? {
        TypeKind::Reference { pointee, .. } => (true, *pointee),
        TypeKind::RawPointer { pointee, .. } => (false, *pointee),
        _ => return None,
    };
    let pt_peeled = table.peeled(pointee);
    match value::kind(table, pt_peeled)? {
        TypeKind::Slice(elem) => {
            if cx.is_utf16_str_slice_ty(pointee) {
                return None;
            }
            Some((is_safe_ref, table.is_zst(*elem)))
        }
        TypeKind::Str if cx.is_fat_str_ptr(ty) => Some((is_safe_ref, false)),
        _ => None,
    }
}

fn slice_already_scalarized(cx: &JsCx<'_>, s: ValueId) -> bool {
    if cx.plan.physical_slices.contains(&s) {
        return true;
    }
    if let Some(expr) = cx.state.get_expr(s) {
        if let Some(lit) = parse_slice_literal(expr) {
            return is_pure_atom(lit.buf) && is_pure_atom(lit.off) && is_pure_atom(lit.len);
        }
    }
    false
}

fn op_reads_slice_lanes(cx: &JsCx<'_>, op: &Op, s: ValueId) -> SliceLaneNeeds {
    let mut needs = SliceLaneNeeds::default();
    match &op.kind {
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v,
            ..
        } if *v == s => {
            needs.len = true;
        }
        OpKind::Intrinsic { name, args, .. } => match cx.interns.str(*name) {
            Some("ptr_metadata") if args.first() == Some(&s) => {
                needs.len = true;
            }
            Some("slice_get_unchecked") if args.first() == Some(&s) => {
                needs.buf_off = true;
            }
            _ => {}
        },
        OpKind::SoaVec(soa) if matches!(soa.action, SoaVecAction::SliceGetUnchecked { slice, .. } if slice == s) =>
        {
            needs.buf_off = true;
        }
        OpKind::BorrowView {
            root: Root::Value(r),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(r),
            path,
            ..
        } if *r == s => match path.as_slice() {
            [Proj::Deref, Proj::Index(_), ..] => {
                needs.buf_off = true;
            }
            [Proj::Deref, Proj::ConstantIndex { from_end, .. }, ..] => {
                needs.buf_off = true;
                if *from_end {
                    needs.len = true;
                }
            }
            [Proj::Deref, Proj::Subslice { from_end, .. }, ..] => {
                needs.buf_off = true;
                if *from_end {
                    needs.len = true;
                }
            }
            _ => {}
        },
        _ => {}
    }
    needs
}

fn hoist_slice_lanes(
    cx: &mut JsCx<'_>,
    summary: &LoopSummary,
    out: &mut Vec<Stmt>,
    guard: &mut LoopHoistGuard,
) {
    let mut needs_map: BTreeMap<ValueId, SliceLaneNeeds> = BTreeMap::new();
    for &b in &summary.loop_blocks {
        for op in cx.func.blocks[b].all_ops() {
            match &op.kind {
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } => {
                    needs_map.entry(*v).or_default().len = true;
                }
                OpKind::Intrinsic { name, args, .. } => match cx.interns.str(*name) {
                    Some("ptr_metadata") => {
                        if let Some(&s) = args.first() {
                            needs_map.entry(s).or_default().len = true;
                        }
                    }
                    Some("slice_get_unchecked") => {
                        if let Some(&s) = args.first() {
                            needs_map.entry(s).or_default().buf_off = true;
                        }
                    }
                    _ => {}
                },
                OpKind::SoaVec(soa) => {
                    if let SoaVecAction::SliceGetUnchecked { slice, .. } = soa.action {
                        needs_map.entry(slice).or_default().buf_off = true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(r),
                    path,
                    ..
                } => match path.as_slice() {
                    [Proj::Deref, Proj::Index(_), ..] => {
                        needs_map.entry(*r).or_default().buf_off = true;
                    }
                    [Proj::Deref, Proj::ConstantIndex { from_end, .. }, ..]
                    | [Proj::Deref, Proj::Subslice { from_end, .. }, ..] => {
                        let e = needs_map.entry(*r).or_default();
                        e.buf_off = true;
                        if *from_end {
                            e.len = true;
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }

    for (s, mut needs) in needs_map {
        if cx.byte_view(s).is_some()
            || slice_already_scalarized(cx, s)
            || !is_loop_invariant(cx, summary, s)
        {
            continue;
        }
        let Some((is_safe_ref, elem_is_zst)) = is_hoistable_fat_slice_ty(cx, cx.func.values[s].ty)
        else {
            continue;
        };
        if elem_is_zst {
            needs.buf_off = false;
        }
        if !needs.buf_off && !needs.len {
            continue;
        }
        let Some(s_expr @ Expr::Ident(_)) = bound_invariant_expr(cx, s) else {
            continue;
        };

        // 0-trip safety: require either guaranteed non-nullish safe reference OR unconditional
        // slice-lane access in the loop entry block before any potentially trapping op.
        let safe_preheader = (is_safe_ref && value_guaranteed_non_nullish(cx, s))
            || is_uncond_in_entry_block(cx, summary.entry_block, |op| {
                let n = op_reads_slice_lanes(cx, op, s);
                n.buf_off || n.len
            });
        if !safe_preheader {
            continue;
        }

        let prev = cx.state.loop_hoist.slice_lanes.get(&s).cloned();
        let mut binding = prev.clone().unwrap_or_default();
        let mut changed = false;

        if needs.buf_off && binding.buf.is_none() {
            let (bind_b, hb) = cx.temp(ptr::slot_buf(s_expr.clone()));
            let (bind_o, ho) = cx.temp(ptr::slot_off(s_expr.clone()));
            out.push(bind_b);
            out.push(bind_o);
            binding.buf = Some(hb);
            binding.off = Some(ho);
            changed = true;
        }
        if needs.len && binding.len.is_none() {
            let (bind_l, hl) = cx.temp(ptr::slot_len(s_expr));
            out.push(bind_l);
            binding.len = Some(hl);
            changed = true;
        }

        if changed {
            cx.state.loop_hoist.slice_lanes.insert(s, binding);
            guard.slice_lanes.push((s, prev));
        }
    }
}

// =================================================================================================
// T5 — Typed Zero-Offset Read-Only Slice View (`$hz_` replacement)
// =================================================================================================

fn is_t5_eligible_slice_ty(cx: &JsCx<'_>, ty: TypeId) -> bool {
    let table = cx.table;
    if table.crosses_transparent_union(ty) {
        return false;
    }
    let Some(TypeKind::Reference {
        mutable: false,
        pointee,
    }) = value::kind(table, table.peeled(ty))
    else {
        return false;
    };
    let pt_peeled = table.peeled(*pointee);
    match value::kind(table, pt_peeled) {
        Some(TypeKind::Slice(elem)) => {
            !table.is_zst(*elem)
                && !table.crosses_transparent_union(*elem)
                && table.is_freeze(*elem)
                && rvalue::typed_array_ctor(table, *elem).is_some()
                && cx.soa_slice_layout(*pointee).is_none()
                && !cx.is_utf16_str_slice_ty(*pointee)
        }
        Some(TypeKind::Str) => cx.is_fat_str_ptr(ty),
        _ => false,
    }
}

/// Resolves pure loop-invariant `(buf, off)` identifier expressions for fat slice `s` from
/// preheader `slice_lanes`, flat-ABI `state.exprs`, or `plan.physical_slices`.
fn slice_ident_buf_off(cx: &JsCx<'_>, s: ValueId) -> Option<(Expr, Expr)> {
    if let Some((b, o)) = cx.state.loop_hoist.slice_buf_off(s) {
        if matches!(b, Expr::Ident(_)) && matches!(o, Expr::Ident(_)) {
            return Some((b, o));
        }
    }
    let expr = bound_invariant_expr(cx, s)?;
    let lit = parse_slice_literal(&expr)?;
    if matches!(lit.buf, Expr::Ident(_)) && matches!(lit.off, Expr::Ident(_)) {
        return Some((lit.buf.clone(), lit.off.clone()));
    }
    None
}

fn is_known_zero_offset_slice_def(cx: &JsCx<'_>, s: ValueId) -> bool {
    let Some(def) = cx.def_of(s) else {
        return false;
    };
    matches!(
        &def.kind,
        OpKind::Call {
            semantic: CallSemantic::Standard(
                StandardOperation::VecAsSlice
                    | StandardOperation::NativeVecAsSlice
                    | StandardOperation::NativeVecAsMutSlice,
            ),
            ..
        }
    ) || matches!(
        &def.kind,
        OpKind::NativeVec(nv)
            if matches!(
                nv.action,
                mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
            )
    )
}

fn hoist_zero_off_slices(
    cx: &mut JsCx<'_>,
    summary: &LoopSummary,
    out: &mut Vec<Stmt>,
    guard: &mut LoopHoistGuard,
) {
    // Identify blocks belonging to call-free nested loops for the `inner_reads >= 2` heuristic.
    let mut call_free_inner_blocks = BTreeSet::new();
    for inner_blocks in &summary.nested_loops {
        let inner_has_call = inner_blocks.iter().any(|&b| {
            let blk = &cx.func.blocks[b];
            matches!(blk.term, RTerm::Invoke { .. })
                || blk
                    .all_ops()
                    .any(|op| matches!(op.kind, OpKind::Call { .. }))
        });
        if !inner_has_call {
            call_free_inner_blocks.extend(inner_blocks.iter().copied());
        }
    }

    // Collect read-only indexed slice accesses per `ValueId` in `(inner_reads, uncond_reads)`.
    let mut counts: BTreeMap<ValueId, (usize, usize)> = BTreeMap::new();
    let mut candidate_ops: Vec<(RBlockId, ValueId, Option<ValueId>)> = Vec::new();
    for &b in &summary.loop_blocks {
        let in_call_free_inner = call_free_inner_blocks.contains(&b);
        let in_uncond_body = summary.uncond_body_blocks.contains(&b);
        if !in_call_free_inner && !in_uncond_body {
            continue;
        }
        for op in cx.func.blocks[b].all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    mutable: false,
                } if matches!(
                    path.as_slice(),
                    [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                ) =>
                {
                    candidate_ops.push((b, *s, op.result));
                }
                OpKind::Intrinsic { name, args, .. }
                    if cx.interns.str(*name) == Some("slice_get_unchecked") && args.len() == 2 =>
                {
                    candidate_ops.push((b, args[0], op.result));
                }
                _ => {}
            }
        }
    }

    for (b, s, res_opt) in candidate_ops {
        let Some(res) = res_opt else {
            continue;
        };
        if !cx.is_deref_only_value(res) {
            continue;
        }
        let entry = counts.entry(s).or_insert((0, 0));
        if call_free_inner_blocks.contains(&b) {
            entry.0 += 1;
        }
        if summary.uncond_body_blocks.contains(&b) {
            entry.1 += 1;
        }
    }

    for (s, (inner_reads, uncond_reads)) in counts {
        let profitable = inner_reads >= 2
            || (!summary.has_nested_loop && !summary.loop_has_calls && uncond_reads >= 4);
        if !profitable {
            continue;
        }
        if cx.state.loop_hoist.zero_off_slices.contains_key(&s)
            || cx.byte_view(s).is_some()
            || !is_loop_invariant(cx, summary, s)
            || !is_t5_eligible_slice_ty(cx, cx.func.values[s].ty)
            || is_known_zero_offset_slice_def(cx, s)
        {
            continue;
        }
        let ptr_sum = cx.ptr_summary_of_val(Some(s));
        if ptr_sum.byte_view.raw_byte_derefs()
            || !ptr_sum.byte_view.elide_scale_scalar()
            || ptr_sum.world.is_world2_linear()
            || ptr_sum.world.needs_w2_guard()
        {
            continue;
        }
        let safe_preheader = value_guaranteed_non_nullish(cx, s)
            || is_uncond_in_entry_block(cx, summary.entry_block, |op| {
                op_reads_slice_lanes(cx, op, s).buf_off
            });
        if !safe_preheader {
            continue;
        }
        let Some((buf_expr, off_expr)) = slice_ident_buf_off(cx, s) else {
            continue;
        };
        if is_zero_num(&off_expr) {
            continue;
        }

        // `off === 0 ? buf : ArrayBuffer.isView(buf) ? buf.subarray(off) : Array.isArray(buf) ? buf.slice(off) : buf`
        // For TypedArrays, `.subarray(off)` is a live zero-copy view over the exact same
        // `ArrayBuffer` (ES2015 / ES2018). For plain `Array`s, Rust's `&[Freeze]` aliasing
        // guarantees immutability while live; the `Array.isArray` guard ensures zero throws on
        // 0-length subslices of `_field_view` objects.
        let init_expr = jsast::cond(
            jsast::binary(BinOp::StrictEq, off_expr.clone(), jsast::num(0)),
            buf_expr.clone(),
            jsast::cond(
                jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![buf_expr.clone()]),
                jsast::method_call(buf_expr.clone(), "subarray", vec![off_expr.clone()]),
                jsast::cond(
                    jsast::method_call(jsast::id("Array"), "isArray", vec![buf_expr.clone()]),
                    jsast::method_call(buf_expr.clone(), "slice", vec![off_expr]),
                    buf_expr,
                ),
            ),
        );
        let (bind, hz_name) = cx.temp_var(init_expr);
        out.push(bind);
        let prev = cx.state.loop_hoist.zero_off_slices.insert(s, hz_name);
        guard.zero_off_slices.push((s, prev));
    }
}

// =================================================================================================
// T6 — Typed SoA Column Preheader Caching (`$hc_` replacement — ZERO loop cloning!)
// =================================================================================================

#[derive(Clone, Copy)]
enum SoaContainerKind {
    Slice,
    Array,
    Vec,
}

fn classify_soa_container<'a>(
    cx: &JsCx<'a>,
    ty: TypeId,
) -> Option<(SoaContainerKind, &'a SoaLayout, bool)> {
    let table = cx.table;
    let peeled = table.peeled(ty);
    if let Some((layout, _)) = cx.soa_array_layout(peeled) {
        return Some((SoaContainerKind::Array, layout, true));
    }
    if let Some(layout) = cx.soa_vec_layout(peeled) {
        return Some((SoaContainerKind::Vec, layout, true));
    }
    let (is_safe_ref, pointee) = match value::kind(table, peeled)? {
        TypeKind::Reference { pointee, .. } => (true, *pointee),
        TypeKind::RawPointer { pointee, .. } => (false, *pointee),
        _ => return None,
    };
    if let Some(layout) = cx.soa_slice_layout(pointee) {
        return Some((SoaContainerKind::Slice, layout, is_safe_ref));
    }
    if let Some((layout, _)) = cx.soa_array_layout(pointee) {
        return Some((SoaContainerKind::Array, layout, is_safe_ref));
    }
    if let Some(layout) = cx.soa_vec_layout(pointee) {
        return Some((SoaContainerKind::Vec, layout, is_safe_ref));
    }
    None
}

/// Returns `true` when `loop_blocks` contains any operation that could reallocate or replace an
/// SoA `Vec<T, Global>`'s `.buf` (`SoaCols`) container.
fn loop_may_reallocate_soa_vec(cx: &JsCx<'_>, summary: &LoopSummary) -> bool {
    let table = cx.table;
    for &b in &summary.loop_blocks {
        let blk = &cx.func.blocks[b];
        if matches!(blk.term, RTerm::Invoke { .. }) {
            return true;
        }
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::SoaVec(soa) => {
                    let read_only = matches!(
                        soa.action,
                        SoaVecAction::Capacity { .. }
                            | SoaVecAction::AsPtr { .. }
                            | SoaVecAction::AsMutPtr { .. }
                            | SoaVecAction::AsSlice { .. }
                            | SoaVecAction::AsMutSlice { .. }
                            | SoaVecAction::SliceGetUnchecked { .. }
                    );
                    if !read_only {
                        return true;
                    }
                }
                OpKind::Call { semantic, .. } => {
                    let is_readonly_vec_query = matches!(
                        semantic,
                        CallSemantic::Standard(
                            StandardOperation::VecAsSlice
                                | StandardOperation::NativeVecAsSlice
                                | StandardOperation::NativeVecAsMutSlice
                                | StandardOperation::NativeVecAsPtr
                                | StandardOperation::NativeVecAsMutPtr
                                | StandardOperation::NativeVecCapacity
                        )
                    );
                    if !is_readonly_vec_query && op_may_mutate_memory_or_call(op) {
                        return true;
                    }
                }
                OpKind::Host { .. } => return true,
                OpKind::Intrinsic { name, .. } => {
                    let is_pure_or_elem_only = matches!(
                        cx.interns.str(*name),
                        Some("slice_get_unchecked" | "ptr_metadata" | "offset" | "arith_offset")
                    );
                    if !is_pure_or_elem_only && op_may_mutate_memory_or_call(op) {
                        return true;
                    }
                }
                OpKind::Drop { glue, .. } if !matches!(glue, DropGlue::None) => return true,
                OpKind::StoreThrough { v, .. } => {
                    let v_ty = table.peeled(cx.func.values[*v].ty);
                    // Only allow storing primitive scalars or SoA elements/sub-aggregates; fail
                    // closed if storing an aggregate/Vec that could overwrite a `Vec.buf`.
                    let is_safe_elem_store = !table.is_indirect(v_ty)
                        || cx.soa_layout(v_ty).is_some()
                        || cx
                            .plans
                            .soa
                            .is_some_and(|p| p.contains_sub_agg(table, v_ty));
                    if !is_safe_elem_store {
                        return true;
                    }
                }
                OpKind::SetField { base, .. } => {
                    let base_ty = table.peeled(cx.func.values[*base].ty);
                    if cx.soa_vec_layout(base_ty).is_some() {
                        return true;
                    }
                }
                OpKind::CellStore { cell, .. } => {
                    let c_ty = table.peeled(cx.func.cells[*cell].ty);
                    if cx.soa_vec_layout(c_ty).is_some() {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn collect_agg_leaf_cols(agg: &SoaAggregate, out: &mut BTreeSet<SoaColIdx>) {
    for child in &agg.children {
        match &child.kind {
            SoaChildKind::Leaf { col_idx } => {
                out.insert(*col_idx);
            }
            SoaChildKind::Nested(sub) => collect_agg_leaf_cols(sub, out),
        }
    }
}

struct SoaRootInfo<'a> {
    kind: SoaContainerKind,
    layout: &'a SoaLayout,
    is_safe_ref: bool,
}

fn collect_soa_accessed_cols<'a>(
    cx: &JsCx<'a>,
    summary: &LoopSummary,
    roots: &BTreeMap<ValueId, SoaRootInfo<'a>>,
) -> BTreeMap<ValueId, BTreeSet<SoaColIdx>> {
    // Maps SSA value -> (root_container_val, sub_path_within_elem, at_elem_level).
    let mut alias: BTreeMap<ValueId, (ValueId, Vec<u32>, bool)> = BTreeMap::new();
    for &root_v in roots.keys() {
        alias.insert(root_v, (root_v, Vec::new(), false));
    }
    let mut accessed_cols: BTreeMap<ValueId, BTreeSet<SoaColIdx>> = BTreeMap::new();

    for _ in 0..4 {
        let mut changed = false;
        for &b in &summary.loop_blocks {
            for op in cx.func.blocks[b].all_ops() {
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if let Some(res) = op.result {
                            if let Some(info) = alias.get(src).cloned() {
                                if alias.insert(res, info).is_none() {
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::SoaVec(soa) => match soa.action {
                        SoaVecAction::AsSlice { vec }
                        | SoaVecAction::AsMutSlice { vec }
                        | SoaVecAction::AsPtr { vec }
                        | SoaVecAction::AsMutPtr { vec } => {
                            if let (Some(res), Some(&(root_v, _, _))) = (op.result, alias.get(&vec))
                            {
                                let next = (root_v, Vec::new(), false);
                                if alias.get(&res) != Some(&next) {
                                    alias.insert(res, next);
                                    changed = true;
                                }
                            }
                        }
                        SoaVecAction::SliceGetUnchecked { slice, .. } => {
                            if let (Some(res), Some(&(root_v, _, _))) =
                                (op.result, alias.get(&slice))
                            {
                                let next = (root_v, Vec::new(), true);
                                if alias.get(&res) != Some(&next) {
                                    alias.insert(res, next);
                                    changed = true;
                                }
                            }
                        }
                        SoaVecAction::SliceReverse { slice } => {
                            if let Some(&(root_v, _, _)) = alias.get(&slice) {
                                collect_agg_leaf_cols(
                                    &roots[&root_v].layout.root,
                                    accessed_cols.entry(root_v).or_default(),
                                );
                            }
                        }
                        SoaVecAction::TypedSwapNonoverlapping { a, b } => {
                            for p in [a, b] {
                                if let Some(&(root_v, _, _)) = alias.get(&p) {
                                    collect_agg_leaf_cols(
                                        &roots[&root_v].layout.root,
                                        accessed_cols.entry(root_v).or_default(),
                                    );
                                }
                            }
                        }
                        SoaVecAction::PtrCopy { src, dst, .. } => {
                            for p in [src, dst] {
                                if let Some(&(root_v, _, _)) = alias.get(&p) {
                                    collect_agg_leaf_cols(
                                        &roots[&root_v].layout.root,
                                        accessed_cols.entry(root_v).or_default(),
                                    );
                                }
                            }
                        }
                        _ => {}
                    },
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::VecAsSlice
                                | StandardOperation::NativeVecAsSlice
                                | StandardOperation::NativeVecAsMutSlice
                                | StandardOperation::NativeVecAsPtr
                                | StandardOperation::NativeVecAsMutPtr,
                            ),
                        args,
                        ..
                    } => {
                        if let (Some(res), Some(&vec)) = (op.result, args.first()) {
                            if let Some(&(root_v, _, _)) = alias.get(&vec) {
                                let next = (root_v, Vec::new(), false);
                                if alias.get(&res) != Some(&next) {
                                    alias.insert(res, next);
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => match cx.interns.str(*name) {
                        Some("slice_get_unchecked") => {
                            if let (Some(res), Some(&slice)) = (op.result, args.first()) {
                                if let Some(&(root_v, _, _)) = alias.get(&slice) {
                                    let next = (root_v, Vec::new(), true);
                                    if alias.get(&res) != Some(&next) {
                                        alias.insert(res, next);
                                        changed = true;
                                    }
                                }
                            }
                        }
                        Some("typed_swap_nonoverlapping") => {
                            for &p in args.iter().take(2) {
                                if let Some(&(root_v, _, _)) = alias.get(&p) {
                                    collect_agg_leaf_cols(
                                        &roots[&root_v].layout.root,
                                        accessed_cols.entry(root_v).or_default(),
                                    );
                                }
                            }
                        }
                        _ => {}
                    },
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } => {
                        let Some((root_v, mut sub_path, mut at_elem)) = alias.get(r).cloned()
                        else {
                            continue;
                        };
                        let layout = roots[&root_v].layout;
                        let mut hit_leaf = false;
                        for step in path {
                            match step {
                                Proj::Deref => {
                                    if !at_elem {
                                        let r_ty = cx.func.values[*r].ty;
                                        if let Some(pt) = value::pointee_of(cx.table, r_ty) {
                                            if cx.soa_layout(pt).is_some() {
                                                at_elem = true;
                                            }
                                        }
                                    }
                                }
                                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                                    at_elem = true;
                                }
                                Proj::Field { field, .. } if at_elem => {
                                    if let Some(child) =
                                        layout.aggregate_at(&sub_path).and_then(|a| a.child(*field))
                                    {
                                        match child.kind {
                                            SoaChildKind::Leaf { col_idx } => {
                                                // `JsPlace::SoaBool` reads `buf.<col>` in
                                                // `place/read_write.rs`; only hoist non-bool
                                                // leaves from direct field projections (whole
                                                // element reads/writes hoist all columns below).
                                                if !layout.fields[col_idx].scalar.is_bool() {
                                                    accessed_cols
                                                        .entry(root_v)
                                                        .or_default()
                                                        .insert(col_idx);
                                                }
                                                hit_leaf = true;
                                                break;
                                            }
                                            SoaChildKind::Nested(_) => {
                                                sub_path.push(*field);
                                            }
                                        }
                                    }
                                }
                                Proj::Subslice { .. }
                                | Proj::Downcast { .. }
                                | Proj::Field { .. } => {}
                            }
                        }
                        if !hit_leaf {
                            if let Some(res) = op.result {
                                let next = (root_v, sub_path, at_elem);
                                if alias.get(&res) != Some(&next) {
                                    alias.insert(res, next);
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Whole-element or nested sub-aggregate `Deref` / `StoreThrough` accesses all leaf columns
    // of that aggregate via `soa_read_agg` / `soa_write_agg_maybe_uninit`.
    for &b in &summary.loop_blocks {
        for op in cx.func.blocks[b].all_ops() {
            let ptr_v = match &op.kind {
                OpKind::Deref(p) | OpKind::StoreThrough { ptr: p, .. } => *p,
                _ => continue,
            };
            if let Some((root_v, sub_path, true)) = alias.get(&ptr_v) {
                let layout = roots[root_v].layout;
                if let Some(agg) = layout.aggregate_at(sub_path) {
                    collect_agg_leaf_cols(agg, accessed_cols.entry(*root_v).or_default());
                }
            }
        }
    }

    accessed_cols
}

fn emit_soa_col_bindings(
    cx: &mut JsCx<'_>,
    summary: &LoopSummary,
    ordered_roots: Vec<(ValueId, SoaRootInfo<'_>, BTreeSet<SoaColIdx>)>,
    derived_vec_slices: &BTreeMap<ValueId, Vec<ValueId>>,
    out: &mut Vec<Stmt>,
    guard: &mut LoopHoistGuard,
) {
    for (root_v, info, cols) in ordered_roots {
        let SoaRootInfo {
            kind,
            layout,
            is_safe_ref,
        } = info;
        let safe_preheader = (is_safe_ref && value_guaranteed_non_nullish(cx, root_v))
            || is_uncond_in_entry_block(cx, summary.entry_block, |op| {
                let mut uses_root = false;
                op.kind.for_each_use(|u| {
                    if u == root_v {
                        uses_root = true;
                    }
                });
                uses_root
                    && matches!(
                        op.kind,
                        OpKind::BorrowView { .. }
                            | OpKind::RawView { .. }
                            | OpKind::SoaVec(_)
                            | OpKind::Deref(_)
                            | OpKind::Intrinsic { .. }
                    )
            });
        if !safe_preheader {
            continue;
        }

        let mut keys: Vec<SoaColsKey> = Vec::new();
        let cols_expr: Expr = match kind {
            SoaContainerKind::Slice => {
                if let Some((b, _)) = cx.state.loop_hoist.slice_buf_off(root_v) {
                    if let Some(k) = SoaColsKey::from_expr(&b) {
                        keys.push(k);
                    }
                    if let Some(Expr::Ident(s_name)) = bound_invariant_expr(cx, root_v) {
                        keys.push(SoaColsKey::SliceBuf(s_name));
                    }
                    b
                } else if let Some(expr) = bound_invariant_expr(cx, root_v) {
                    if let Some(lit) = parse_slice_literal(&expr) {
                        if let Some(k) = SoaColsKey::from_expr(lit.buf) {
                            keys.push(k);
                        }
                        lit.buf.clone()
                    } else if let Expr::Ident(s_name) = expr {
                        let (bind_b, hb_name) =
                            cx.temp_var(ptr::slot_buf(jsast::id(s_name.clone())));
                        out.push(bind_b);
                        keys.push(SoaColsKey::Ident(hb_name.clone()));
                        keys.push(SoaColsKey::SliceBuf(s_name));
                        jsast::id(hb_name)
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            SoaContainerKind::Array => {
                let Some(Expr::Ident(a_name)) = bound_invariant_expr(cx, root_v) else {
                    continue;
                };
                keys.push(SoaColsKey::Ident(a_name.clone()));
                jsast::id(a_name)
            }
            SoaContainerKind::Vec => {
                let Some(Expr::Ident(v_name)) = bound_invariant_expr(cx, root_v) else {
                    continue;
                };
                let cols_ident =
                    if let Some(existing) = cx.state.loop_hoist.soa_vec_bufs.get(&v_name) {
                        existing.clone()
                    } else {
                        let (bind_buf, hb_name) =
                            cx.temp_var(jsast::member(jsast::id(v_name.clone()), "buf"));
                        out.push(bind_buf);
                        let prev = cx
                            .state
                            .loop_hoist
                            .soa_vec_bufs
                            .insert(v_name.clone(), hb_name.clone());
                        guard.soa_vec_bufs.push((v_name.clone(), prev));
                        hb_name
                    };
                keys.push(SoaColsKey::Ident(cols_ident.clone()));
                keys.push(SoaColsKey::VecBuf(v_name));
                if let Some(slices) = derived_vec_slices.get(&root_v) {
                    for &sl in slices {
                        if let std::collections::btree_map::Entry::Vacant(e) =
                            cx.state.loop_hoist.slice_lanes.entry(sl)
                        {
                            e.insert(SliceLaneBinding {
                                buf: Some(jsast::id(cols_ident.clone())),
                                off: Some(jsast::num(0)),
                                len: None,
                            });
                            guard.slice_lanes.push((sl, None));
                        }
                    }
                }
                jsast::id(cols_ident)
            }
        };

        if keys.is_empty() {
            continue;
        }
        keys.sort();
        keys.dedup();

        for col_idx in cols {
            let col_name = &layout.fields[col_idx].col_name;
            let already_hoisted = keys.iter().all(|k| {
                cx.state
                    .loop_hoist
                    .soa_cols
                    .contains_key(&(k.clone(), col_name.clone()))
            });
            if already_hoisted {
                continue;
            }
            let col_tmp = if let Some(existing) = keys.iter().find_map(|k| {
                cx.state
                    .loop_hoist
                    .soa_cols
                    .get(&(k.clone(), col_name.clone()))
                    .cloned()
            }) {
                existing
            } else {
                let (bind_c, hc_name) =
                    cx.temp_var(jsast::member(cols_expr.clone(), col_name.clone()));
                out.push(bind_c);
                hc_name
            };
            for k in &keys {
                let map_key = (k.clone(), col_name.clone());
                let prev = cx
                    .state
                    .loop_hoist
                    .soa_cols
                    .insert(map_key.clone(), col_tmp.clone());
                guard.soa_cols.push((map_key, prev));
            }
        }
    }
}

fn hoist_soa_cols(
    cx: &mut JsCx<'_>,
    summary: &LoopSummary,
    out: &mut Vec<Stmt>,
    guard: &mut LoopHoistGuard,
) {
    let vec_may_realloc = loop_may_reallocate_soa_vec(cx, summary);

    let mut used_vals = BTreeSet::new();
    for &b in &summary.loop_blocks {
        for op in cx.func.blocks[b].all_ops() {
            op.kind.for_each_use(|u| {
                used_vals.insert(u);
            });
        }
    }
    let mut roots: BTreeMap<ValueId, SoaRootInfo<'_>> = BTreeMap::new();
    for v in used_vals {
        if !is_loop_invariant(cx, summary, v) {
            continue;
        }
        let Some((kind, layout, is_safe_ref)) = classify_soa_container(cx, cx.func.values[v].ty)
        else {
            continue;
        };
        if matches!(kind, SoaContainerKind::Vec) && vec_may_realloc {
            continue;
        }
        roots.insert(
            v,
            SoaRootInfo {
                kind,
                layout,
                is_safe_ref,
            },
        );
    }
    if roots.is_empty() {
        return;
    }

    let accessed_cols = collect_soa_accessed_cols(cx, summary, &roots);
    // Track `SoaVec::{AsSlice, AsMutSlice}` ops inside `loop_blocks` directly backed by a
    // non-reallocating loop-invariant SoA `Vec` so indexing them reuses `(hoisted_buf, 0)`
    // directly instead of rereading `tmp.$b.fK[tmp.$o + i]`.
    let mut derived_vec_slices: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    for &b in &summary.loop_blocks {
        for op in cx.func.blocks[b].all_ops() {
            if let (Some(res), OpKind::SoaVec(soa)) = (op.result, &op.kind) {
                if let SoaVecAction::AsSlice { vec } | SoaVecAction::AsMutSlice { vec } = soa.action
                {
                    if roots
                        .get(&vec)
                        .is_some_and(|info| matches!(info.kind, SoaContainerKind::Vec))
                    {
                        derived_vec_slices.entry(vec).or_default().push(res);
                    }
                }
            }
        }
    }
    let ordered_roots: Vec<(ValueId, SoaRootInfo<'_>, BTreeSet<SoaColIdx>)> = accessed_cols
        .into_iter()
        .filter_map(|(v, cols)| {
            if cols.is_empty() {
                return None;
            }
            let info = roots.remove(&v)?;
            Some((v, info, cols))
        })
        .collect();
    emit_soa_col_bindings(cx, summary, ordered_roots, &derived_vec_slices, out, guard);
}

// =================================================================================================
// T8b — Loop-Invariant Unwindow & `raw_array_to_ref` Preheader Hoisting
// =================================================================================================

/// Conservative check: returns `true` iff `loop_blocks` contains a mutating call, host op,
/// memory-writing intrinsic, or `StoreThrough` overwriting a whole aggregate of type `arr_peeled`
/// (which could replace a plain slot's `p.$b[p.$o]` array reference across iterations).
fn loop_may_replace_array_slot(cx: &JsCx<'_>, summary: &LoopSummary, arr_peeled: TypeId) -> bool {
    let table = cx.table;
    for &b in &summary.loop_blocks {
        let blk = &cx.func.blocks[b];
        if matches!(blk.term, RTerm::Invoke { .. }) {
            return true;
        }
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::Call { .. } | OpKind::Host { .. } => {
                    if op_may_mutate_memory_or_call(op) {
                        return true;
                    }
                }
                OpKind::Intrinsic { name, .. } => {
                    let pure = matches!(
                        cx.interns.str(*name),
                        Some("slice_get_unchecked" | "ptr_metadata" | "offset" | "arith_offset")
                    );
                    if !pure && op_may_mutate_memory_or_call(op) {
                        return true;
                    }
                }
                OpKind::Drop { glue, .. } if !matches!(glue, DropGlue::None) => return true,
                OpKind::StoreThrough { v, .. } => {
                    let v_peeled = table.peeled(cx.func.values[*v].ty);
                    // Element-level writes into `[E; N]` store `E` (in-place mutation on the
                    // live array/subarray). Fail closed on any indirect/whole-array store.
                    if table.is_indirect(v_peeled) || v_peeled == arr_peeled {
                        return true;
                    }
                }
                OpKind::CellStore { cell, .. } => {
                    let c_peeled = table.peeled(cx.func.cells[*cell].ty);
                    if table.is_indirect(c_peeled) || c_peeled == arr_peeled {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn is_array_slot_ptr_ty(cx: &JsCx<'_>, ty: TypeId) -> Option<(TypeId, TypeId, u64, bool)> {
    let table = cx.table;
    if !value::is_slot(table, ty) {
        return None;
    }
    let pointee = value::pointee_of(table, ty)?;
    let shape = table.peeled(pointee);
    if cx.flat_i64_array_info(shape).is_some()
        || cx.byte_layout_union_size(shape).is_some()
        || cx
            .flat_fields_plan()
            .is_some_and(|p| p.standalone_array(table, shape).is_some())
    {
        return None;
    }
    let (element, length) = cx.flat_array_shape(shape)?;
    if length == 0 {
        return None;
    }
    let is_safe_ref = matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Reference { .. })
    );
    Some((pointee, element, length, is_safe_ref))
}

struct UnwindowCand {
    pointee: TypeId,
    element: TypeId,
    is_safe_ref: bool,
}

struct ArrayRefCand {
    pointee: TypeId,
    element: TypeId,
    is_safe_ref: bool,
    seeds: Option<Vec<ValueId>>,
}

struct UnwindowAndRefCands {
    unwindow: BTreeMap<(ValueId, u64), UnwindowCand>,
    array_refs: BTreeMap<(ValueId, TypeId, u64), ArrayRefCand>,
}

fn collect_unwindow_and_array_ref_cands(
    cx: &JsCx<'_>,
    summary: &LoopSummary,
) -> UnwindowAndRefCands {
    let mut unwindow: BTreeMap<(ValueId, u64), UnwindowCand> = BTreeMap::new();
    let mut array_refs: BTreeMap<(ValueId, TypeId, u64), ArrayRefCand> = BTreeMap::new();

    for &b in &summary.loop_blocks {
        for op in cx.func.blocks[b].all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Value(p),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(p),
                    path,
                    ..
                } => {
                    let Some((pointee, element, length, is_safe_ref)) =
                        is_array_slot_ptr_ty(cx, cx.func.values[*p].ty)
                    else {
                        continue;
                    };
                    match path.as_slice() {
                        [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. }, ..] =>
                        {
                            unwindow.entry((*p, length)).or_insert(UnwindowCand {
                                pointee,
                                element,
                                is_safe_ref,
                            });
                        }
                        [Proj::Deref]
                            if matches!(op.kind, OpKind::BorrowView { .. })
                                && cx.table.is_indirect(pointee) =>
                        {
                            let key = (*p, cx.table.peeled(pointee), length);
                            let entry = array_refs.entry(key).or_insert(ArrayRefCand {
                                pointee,
                                element,
                                is_safe_ref,
                                seeds: Some(Vec::new()),
                            });
                            match (&mut entry.seeds, op.result) {
                                (Some(seeds), Some(res)) => {
                                    if !seeds.contains(&res) {
                                        seeds.push(res);
                                    }
                                }
                                (seeds_opt, None) => *seeds_opt = None,
                                (None, _) => {}
                            }
                        }
                        _ => {}
                    }
                }
                OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    v: p,
                    from,
                    to,
                } if value::is_raw(cx.table, *from)
                    && matches!(
                        value::kind(cx.table, cx.table.peeled(*to)),
                        Some(TypeKind::Reference { .. })
                    ) =>
                {
                    let Some((pointee, element, length, _)) = is_array_slot_ptr_ty(cx, *from)
                    else {
                        continue;
                    };
                    let Some(to_pt) = value::pointee_of(cx.table, *to) else {
                        continue;
                    };
                    if cx.table.peeled(to_pt) != cx.table.peeled(pointee)
                        || !cx.table.is_indirect(to_pt)
                    {
                        continue;
                    }
                    let key = (*p, cx.table.peeled(to_pt), length);
                    let entry = array_refs.entry(key).or_insert(ArrayRefCand {
                        pointee: to_pt,
                        element,
                        is_safe_ref: false,
                        seeds: Some(Vec::new()),
                    });
                    match (&mut entry.seeds, op.result) {
                        (Some(seeds), Some(res)) => {
                            if !seeds.contains(&res) {
                                seeds.push(res);
                            }
                        }
                        (seeds_opt, None) => *seeds_opt = None,
                        (None, _) => {}
                    }
                }
                _ => {}
            }
        }
    }

    UnwindowAndRefCands {
        unwindow,
        array_refs,
    }
}

fn emit_unwindow_bindings(
    cx: &mut JsCx<'_>,
    summary: &LoopSummary,
    cands: BTreeMap<(ValueId, u64), UnwindowCand>,
    out: &mut Vec<Stmt>,
    guard: &mut LoopHoistGuard,
) {
    for ((p, length), cand) in cands {
        let UnwindowCand {
            pointee,
            element,
            is_safe_ref,
        } = cand;
        if cx
            .state
            .loop_hoist
            .unwindowed_ptrs
            .contains_key(&(p, length))
            || cx.byte_view(p).is_some()
            || !is_loop_invariant(cx, summary, p)
        {
            continue;
        }
        let p_sum = cx.ptr_summary_of_val(Some(p));
        if p_sum.world.is_world2_linear() || p_sum.world.needs_w2_guard() {
            continue;
        }
        // 0-trip safety: never unwindow a nullable/dangling raw pointer before the loop unless
        // it is unconditionally dereferenced in the loop entry block before any trap.
        let safe_preheader = (is_safe_ref && value_guaranteed_non_nullish(cx, p))
            || is_uncond_in_entry_block(cx, summary.entry_block, |op| {
                matches!(
                    &op.kind,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == p && matches!(
                        path.as_slice(),
                        [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. }, ..]
                    )
                )
            });
        if !safe_preheader {
            continue;
        }
        let Some(p_expr) = bound_invariant_expr(cx, p) else {
            continue;
        };

        let is_proven_win = !cx.plans.byte_views.raw_byte_derefs()
            && !cx.table.crosses_transparent_union(pointee)
            && cx.pod_flat_layout(cx.table.peeled(pointee)).is_none()
            && cx.is_proven_windowed_chunk_ptr(p, pointee, element, length);

        let arr_peeled = cx.table.peeled(pointee);
        if !is_proven_win && !is_safe_ref && loop_may_replace_array_slot(cx, summary, arr_peeled) {
            continue;
        }

        let binding = if is_proven_win {
            if let Some(lit) = parse_slot_literal(&p_expr) {
                let buf = if is_pure_atom(lit.buf) {
                    lit.buf.clone()
                } else {
                    let (bind_b, hb) = cx.temp(lit.buf.clone());
                    out.push(bind_b);
                    hb
                };
                let off = if is_pure_atom(lit.off) {
                    lit.off.clone()
                } else {
                    let (bind_o, ho) = cx.temp(lit.off.clone());
                    out.push(bind_o);
                    ho
                };
                UnwindowedSlotBinding { buf, off }
            } else {
                let (bind_b, hb) = cx.temp(ptr::slot_buf(p_expr.clone()));
                let (bind_o, ho) = cx.temp(ptr::slot_off(p_expr));
                out.push(bind_b);
                out.push(bind_o);
                UnwindowedSlotBinding { buf: hb, off: ho }
            }
        } else if cx.is_provably_non_window_array_ptr(p, pointee) {
            let (bind_b, hb) = cx.temp(jsast::index(
                ptr::slot_buf(p_expr.clone()),
                ptr::slot_off(p_expr),
            ));
            out.push(bind_b);
            UnwindowedSlotBinding {
                buf: hb,
                off: jsast::num(0),
            }
        } else {
            let unwin = cx
                .lower_unwindow_cx(WindowSlotExpr::from_expr(p_expr), length)
                .into_expr();
            if let Some(slot) =
                parse_slot_literal(&unwin).filter(|s| matches!(s.kind, SlotLiteralKind::Plain))
            {
                let buf = if matches!(slot.buf, Expr::Ident(_)) {
                    slot.buf.clone()
                } else {
                    let (bind_b, hb) = cx.temp(slot.buf.clone());
                    out.push(bind_b);
                    hb
                };
                let off = if matches!(slot.off, Expr::Ident(_) | Expr::Num(_)) {
                    slot.off.clone()
                } else {
                    let (bind_o, ho) = cx.temp(slot.off.clone());
                    out.push(bind_o);
                    ho
                };
                UnwindowedSlotBinding { buf, off }
            } else {
                let (bind_w, hw) = cx.temp(unwin);
                let (bind_b, hb) = cx.temp(ptr::slot_buf(hw.clone()));
                let (bind_o, ho) = cx.temp(ptr::slot_off(hw));
                out.push(bind_w);
                out.push(bind_b);
                out.push(bind_o);
                UnwindowedSlotBinding { buf: hb, off: ho }
            }
        };

        let prev = cx
            .state
            .loop_hoist
            .unwindowed_ptrs
            .insert((p, length), binding);
        guard.unwindowed_ptrs.push(((p, length), prev));
    }
}

fn emit_array_ref_bindings(
    cx: &mut JsCx<'_>,
    summary: &LoopSummary,
    cands: BTreeMap<(ValueId, TypeId, u64), ArrayRefCand>,
    out: &mut Vec<Stmt>,
    guard: &mut LoopHoistGuard,
) {
    for ((p, peeled_pt, length), cand) in cands {
        let ArrayRefCand {
            pointee,
            element,
            is_safe_ref,
            seeds,
        } = cand;
        if cx.byte_view(p).is_some() || !is_loop_invariant(cx, summary, p) {
            continue;
        }
        let Some(Expr::Ident(p_name)) = bound_invariant_expr(cx, p) else {
            continue;
        };
        let key = (p_name.clone(), peeled_pt, length);
        if cx.state.loop_hoist.array_refs.contains_key(&key) {
            continue;
        }
        let p_sum = cx.ptr_summary_of_val(Some(p));
        if p_sum.world.is_world2_linear() || p_sum.world.needs_w2_guard() {
            continue;
        }
        // 0-trip safety: require either safe non-nullish ref or unconditional conversion in entry block.
        let safe_preheader = (is_safe_ref && value_guaranteed_non_nullish(cx, p))
            || is_uncond_in_entry_block(cx, summary.entry_block, |op| match &op.kind {
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } => *r == p && matches!(path.as_slice(), [Proj::Deref]),
                OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    v,
                    ..
                } => *v == p,
                _ => false,
            });
        if !safe_preheader {
            continue;
        }
        if loop_may_replace_array_slot(cx, summary, peeled_pt) {
            continue;
        }
        let ref_expr = cx.raw_array_to_ref_for(
            pointee,
            element,
            length,
            jsast::id(p_name),
            seeds.as_deref(),
        );
        let (bind, ha_name) = cx.temp_var(ref_expr);
        out.push(bind);
        let prev = cx.state.loop_hoist.array_refs.insert(key.clone(), ha_name);
        guard.array_refs.push((key, prev));
    }
}

fn hoist_unwindow_and_array_refs(
    cx: &mut JsCx<'_>,
    summary: &LoopSummary,
    out: &mut Vec<Stmt>,
    guard: &mut LoopHoistGuard,
) {
    let cands = collect_unwindow_and_array_ref_cands(cx, summary);
    emit_unwindow_bindings(cx, summary, cands.unwindow, out, guard);
    emit_array_ref_bindings(cx, summary, cands.array_refs, out, guard);
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{
        BlockTarget, CellId, Func, FuncBuilder, OpKind, Proj, RBlockId, RCallee, RTerm, Root,
        SoaVecAction, SoaVecMeta, SoaVecOp, SwitchCase, ValueId,
    };
    use mires_jsast::jsast;
    use mires_object::index_vec::{Idx, IndexVec};
    use mires_object::item::JsName;
    use mires_object::jir::interns::{Interns, SigId};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, DirectItemRef,
        GlobalReference, ItemId, Signature, TypeId, UnaryOp,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, FloatWidth, HeapAllocator, IntFacts, IntWidth, JsFacts,
        JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
        TypeDescriptor, TypeKind,
    };
    use mires_object::opts::{OptimizerConfig, Opts, Profile};

    use crate::lower::fuse;
    use crate::lower::js::{JsCx, TestLowerConfig};
    use crate::lower::WholeProgramPlans;
    use crate::plan::soa_vec::{
        SoaAggregate, SoaAggregateKind, SoaChild, SoaChildKind, SoaColIdx, SoaField, SoaFieldKey,
        SoaFields, SoaLayout, SoaPlan, SoaScalar,
    };

    const NO_ORIG: OriginId = OriginId(0);

    struct Tb(FuncBuilder);

    impl Tb {
        fn new(hash: u64, params: &[TypeId], result: TypeId) -> (Self, Vec<ValueId>) {
            let sig = Signature {
                arguments: params.to_vec(),
                result,
                abi: AbiSignature {
                    parameters: params.len() as u16,
                    ..Default::default()
                },
            };
            let mut b = FuncBuilder::new(dummy_item(hash), sig);
            let ps = params.iter().map(|&ty| b.param(ty, NO_ORIG)).collect();
            (Self(b), ps)
        }

        fn block(&mut self) -> RBlockId {
            self.0.block()
        }

        fn bparam(&mut self, blk: RBlockId, ty: TypeId) -> ValueId {
            self.0.block_param(blk, ty, NO_ORIG)
        }

        fn cell(&mut self, ty: TypeId, boxed: bool) -> CellId {
            self.0.cell(ty, boxed, NO_ORIG)
        }

        fn op(&mut self, blk: RBlockId, ty: TypeId, kind: OpKind) -> ValueId {
            self.0.op(blk, kind, ty, NO_ORIG)
        }

        fn effect(&mut self, blk: RBlockId, kind: OpKind) {
            self.0.effect(blk, kind, NO_ORIG);
        }

        fn goto(&mut self, blk: RBlockId, target: RBlockId, args: Vec<ValueId>) {
            self.0.terminate(
                blk,
                RTerm::Goto(BlockTarget {
                    block: target,
                    args,
                }),
            );
        }

        fn branch_bool(
            &mut self,
            blk: RBlockId,
            cond: ValueId,
            bool_ty: TypeId,
            then_b: RBlockId,
            else_b: RBlockId,
        ) {
            self.0.terminate(
                blk,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: then_b,
                            args: Vec::new(),
                        },
                    }],
                    default: BlockTarget {
                        block: else_b,
                        args: Vec::new(),
                    },
                },
            );
        }

        fn ret(&mut self, blk: RBlockId, v: ValueId) {
            self.0.terminate(blk, RTerm::Return(Some(v)));
        }

        fn finish(self) -> Func {
            self.0.finish()
        }
    }

    struct TestTypes {
        interns: Interns,
        t_unit: TypeId,
        t_bool: TypeId,
        t_u8: TypeId,
        t_u32: TypeId,
        t_f64: TypeId,
        t_ref_slice_u8: TypeId,
        t_mut_slice_u8: TypeId,
        t_ref_u8: TypeId,
        t_fn_ptr: TypeId,
        t_arr4_u8: TypeId,
        t_raw_arr4_u8: TypeId,
        t_ref_arr4_u8: TypeId,
        t_raw_u8: TypeId,
        t_body: TypeId,
        t_ref_slice_body: TypeId,
        t_mut_slice_body: TypeId,
        t_ref_f64: TypeId,
        t_mut_f64: TypeId,
        t_vec_body: TypeId,
        t_mut_vec_body: TypeId,
    }

    fn freeze_facts(id: TypeId) -> JsFacts {
        JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: JsShape::Plain,
            is_freeze: true,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "constructs synthetic type table fixture covering primitives, slices, arrays, fn ptrs, and SoA structs/Vecs"
    )]
    fn build_test_types() -> TestTypes {
        let mut interns = Interns::new();
        let t_unit = TypeId(1);
        let t_bool = TypeId(2);
        let t_u8 = TypeId(3);
        let t_u32 = TypeId(4);
        let t_f64 = TypeId(5);
        let t_slice_u8 = TypeId(6);
        let t_ref_slice_u8 = TypeId(7);
        let t_mut_slice_u8 = TypeId(8);
        let t_ref_u8 = TypeId(9);
        let t_fn_ptr = TypeId(10);
        let t_arr4_u8 = TypeId(11);
        let t_raw_arr4_u8 = TypeId(12);
        let t_ref_arr4_u8 = TypeId(13);
        let t_raw_u8 = TypeId(14);
        let t_body = TypeId(15);
        let t_slice_body = TypeId(16);
        let t_ref_slice_body = TypeId(17);
        let t_mut_slice_body = TypeId(18);
        let t_ref_f64 = TypeId(19);
        let t_mut_f64 = TypeId(20);
        let t_vec_body = TypeId(21);
        let t_mut_vec_body = TypeId(22);

        let nz1 = NonZeroU64::new(1).expect("1");
        let nz4 = NonZeroU64::new(4).expect("4");
        let nz8 = NonZeroU64::new(8).expect("8");

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, nz1),
            js: freeze_facts(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, nz1),
            js: freeze_facts(t_bool),
        });
        let mut u8_js = freeze_facts(t_u8);
        u8_js.byte_element = true;
        u8_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W8,
        });
        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, nz1),
            js: u8_js,
        });
        let mut u32_js = freeze_facts(t_u32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: u32_js,
        });
        interns.types.insert(TypeDescriptor {
            id: t_f64,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, nz8),
            js: freeze_facts(t_f64),
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: LayoutFacts::unsized_layout(0, nz1),
            js: freeze_facts(t_slice_u8),
        });
        let fat_js = |id: TypeId| {
            let mut js = freeze_facts(id);
            js.shape = JsShape::Pointer(PointerForm::FatSlice);
            js
        };
        let slot_js = |id: TypeId| {
            let mut js = freeze_facts(id);
            js.shape = JsShape::Pointer(PointerForm::Slot);
            js
        };
        let thin_js = |id: TypeId| {
            let mut js = freeze_facts(id);
            js.shape = JsShape::Pointer(PointerForm::Thin);
            js
        };
        interns.types.insert(TypeDescriptor {
            id: t_ref_slice_u8,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice_u8,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: fat_js(t_ref_slice_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_slice_u8,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice_u8,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: fat_js(t_mut_slice_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_u8,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_u8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: slot_js(t_ref_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_fn_ptr,
            name: None,
            kind: TypeKind::FnPtr { sig: SigId(0) },
            layout: LayoutFacts::sized(4, nz4),
            js: freeze_facts(t_fn_ptr),
        });
        let mut arr4_js = freeze_facts(t_arr4_u8);
        arr4_js.is_indirect = true;
        arr4_js.needs_clone = true;
        interns.types.insert(TypeDescriptor {
            id: t_arr4_u8,
            name: None,
            kind: TypeKind::Array {
                element: t_u8,
                length: 4,
            },
            layout: LayoutFacts::sized(4, nz1),
            js: arr4_js,
        });
        interns.types.insert(TypeDescriptor {
            id: t_raw_arr4_u8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_arr4_u8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: slot_js(t_raw_arr4_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_arr4_u8,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_arr4_u8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: thin_js(t_ref_arr4_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_raw_u8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_u8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: slot_js(t_raw_u8),
        });

        let s_x = interns.intern_str("x");
        let s_y = interns.intern_str("y");
        let s_z = interns.intern_str("z");
        let s_body = interns.intern_str("Body");
        let s_vec = interns.intern_str("Vec");
        let mut body_js = freeze_facts(t_body);
        body_js.is_indirect = true;
        body_js.needs_clone = true;
        interns.types.insert(TypeDescriptor {
            id: t_body,
            name: Some(s_body),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_body,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: t_f64,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_y),
                            ty: t_f64,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_z),
                            ty: t_f64,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, nz8),
            js: body_js,
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_body,
            name: None,
            kind: TypeKind::Slice(t_body),
            layout: LayoutFacts::unsized_layout(0, nz8),
            js: freeze_facts(t_slice_body),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_slice_body,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice_body,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: fat_js(t_ref_slice_body),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_slice_body,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice_body,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: fat_js(t_mut_slice_body),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_f64,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_f64,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: slot_js(t_ref_f64),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_f64,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_f64,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: slot_js(t_mut_f64),
        });
        let mut vec_js = freeze_facts(t_vec_body);
        vec_js.is_indirect = true;
        vec_js.needs_clone = true;
        let vec_meta = StructMeta {
            candidate: StructCandidate::Vec(HeapAllocator::Global),
            ..StructMeta::default()
        };
        interns.types.insert(TypeDescriptor {
            id: t_vec_body,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 200,
                },
                args: vec![t_body],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::new(),
                    meta: vec_meta,
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: vec_js,
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_vec_body,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_vec_body,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: thin_js(t_mut_vec_body),
        });

        TestTypes {
            interns,
            t_unit,
            t_bool,
            t_u8,
            t_u32,
            t_f64,
            t_ref_slice_u8,
            t_mut_slice_u8,
            t_ref_u8,
            t_fn_ptr,
            t_arr4_u8,
            t_raw_arr4_u8,
            t_ref_arr4_u8,
            t_raw_u8,
            t_body,
            t_ref_slice_body,
            t_mut_slice_body,
            t_ref_f64,
            t_mut_f64,
            t_vec_body,
            t_mut_vec_body,
        }
    }

    fn test_soa_plan(tt: &TestTypes) -> SoaPlan {
        let mut field_to_child = BTreeMap::new();
        field_to_child.insert(0, 0);
        field_to_child.insert(1, 1);
        field_to_child.insert(2, 2);
        let root = SoaAggregate {
            ty: tt.t_body,
            kind: SoaAggregateKind::Struct,
            children: vec![
                SoaChild {
                    field_idx: 0,
                    key: SoaFieldKey::StructProp("x".to_owned()),
                    ty: tt.t_f64,
                    kind: SoaChildKind::Leaf {
                        col_idx: SoaColIdx::new(0),
                    },
                },
                SoaChild {
                    field_idx: 1,
                    key: SoaFieldKey::StructProp("y".to_owned()),
                    ty: tt.t_f64,
                    kind: SoaChildKind::Leaf {
                        col_idx: SoaColIdx::new(1),
                    },
                },
                SoaChild {
                    field_idx: 2,
                    key: SoaFieldKey::StructProp("z".to_owned()),
                    ty: tt.t_f64,
                    kind: SoaChildKind::Leaf {
                        col_idx: SoaColIdx::new(2),
                    },
                },
            ],
            field_to_child,
        };
        let layout = SoaLayout {
            elem_ty: tt.t_body,
            root,
            fields: SoaFields::from(vec![
                SoaField {
                    field_path: vec![0],
                    col_name: "f0".to_owned(),
                    ty: tt.t_f64,
                    scalar: SoaScalar::F64,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
                SoaField {
                    field_path: vec![1],
                    col_name: "f1".to_owned(),
                    ty: tt.t_f64,
                    scalar: SoaScalar::F64,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
                SoaField {
                    field_path: vec![2],
                    col_name: "f2".to_owned(),
                    ty: tt.t_f64,
                    scalar: SoaScalar::F64,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
            ]),
            elem_size: NonZeroU64::new(24).expect("24"),
            min_cap: 4,
            max_elems: 1_000_000,
            id: 0,
            empty_name: JsName::new("$__soa_e0".to_owned()),
            alloc_name: JsName::new("$__soa_a0".to_owned()),
            zeroed_name: JsName::new("$__soa_z0".to_owned()),
            grow_name: JsName::new("$__soa_g0".to_owned()),
            reserve_name: JsName::new("$__soa_r0".to_owned()),
            try_reserve_name: JsName::new("$__soa_tr0".to_owned()),
            shrink_name: JsName::new("$__soa_s0".to_owned()),
            copy_name: JsName::new("$__soa_c0".to_owned()),
        };
        let mut layouts = BTreeMap::new();
        layouts.insert(tt.t_body, layout);
        SoaPlan::from_layouts_for_test(layouts)
    }

    fn emit_loop_js(
        name: &str,
        func: &Func,
        interns: &Interns,
        plans: &WholeProgramPlans<'_>,
        optimized: bool,
        strip_physical_slices: bool,
    ) -> String {
        let opts = if optimized {
            Opts::default()
                .with_optimizer(OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed))
        } else {
            Opts::default()
        };
        let mut plan = fuse::plan_raw(func, None, &interns.types, interns, &opts);
        if strip_physical_slices {
            plan.physical_slices.clear();
        }
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let mut cx = JsCx::for_test(
            func,
            &plan,
            &interns.types,
            interns,
            &opts,
            &summary,
            TestLowerConfig {
                plans,
                ..TestLowerConfig::default()
            },
        );
        let structured =
            crate::lower::structure::structure_raw(func, &plan, &interns.types).expect("structure");
        let (body, _tmps) = super::super::emit(&mut cx, structured.region).expect("emit");
        let params = func
            .params()
            .iter()
            .map(|v| plan.names.get(v).cloned().unwrap_or_default())
            .collect();
        jsast::stmt_to_string(&jsast::function(name.to_owned(), params, body))
    }

    fn split_before_and_inside_first_loop(js: &str) -> (&str, &str) {
        let idx = js
            .find("while (")
            .or_else(|| js.find("for (;;)"))
            .unwrap_or_else(|| panic!("expected a loop in emitted JS:\n{js}"));
        (&js[..idx], &js[idx..])
    }

    fn u32_const(bits: u32) -> OpKind {
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(bits),
            width: IntWidth::W32,
        })
    }

    fn f64_zero() -> OpKind {
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W64,
        })
    }

    fn dummy_item(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    #[test]
    fn t2_hoists_resolve_fn_addr_in_optimized_loop_and_skips_known_callable_and_dev() {
        let tt = build_test_types();
        let (mut b, ps) = Tb::new(1, &[tt.t_fn_ptr, tt.t_u32], tt.t_u32);
        let (fn_p, n_p) = (ps[0], ps[1]);
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();

        let zero = b.op(FuncBuilder::ENTRY, tt.t_u32, u32_const(0));
        b.goto(FuncBuilder::ENTRY, hdr, vec![zero, zero]);
        let i = b.bparam(hdr, tt.t_u32);
        let acc = b.bparam(hdr, tt.t_u32);
        let cond = b.op(
            hdr,
            tt.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n_p,
                ty: tt.t_u32,
            },
        );
        b.branch_bool(hdr, cond, tt.t_bool, body, exit);
        let call_res = b.op(
            body,
            tt.t_u32,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: fn_p,
                    signature: tt.t_fn_ptr,
                },
                args: vec![i],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        );
        let acc2 = b.op(
            body,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: call_res,
                ty: tt.t_u32,
            },
        );
        let one = b.op(body, tt.t_u32, u32_const(1));
        let i2 = b.op(
            body,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: tt.t_u32,
            },
        );
        b.goto(body, hdr, vec![i2, acc2]);
        b.ret(exit, acc);
        let func = b.finish();

        let plans = WholeProgramPlans {
            has_int_to_ptr: true,
            ..WholeProgramPlans::default()
        };

        let js_opt = emit_loop_js("t2_opt", &func, &tt.interns, &plans, true, false);
        let (pre, lp) = split_before_and_inside_first_loop(&js_opt);
        assert!(
            pre.contains("__rt.resolve_fn_addr("),
            "T2 must hoist __rt.resolve_fn_addr into preheader:\n{js_opt}"
        );
        assert!(
            !lp.contains("__rt.resolve_fn_addr("),
            "T2 must not repeat __rt.resolve_fn_addr inside loop:\n{js_opt}"
        );

        let js_dev = emit_loop_js("t2_dev", &func, &tt.interns, &plans, false, false);
        let (pre_dev, lp_dev) = split_before_and_inside_first_loop(&js_dev);
        assert!(
            !pre_dev.contains("__rt.resolve_fn_addr(") && lp_dev.contains("__rt.resolve_fn_addr("),
            "unoptimized mode must keep __rt.resolve_fn_addr inside loop:\n{js_dev}"
        );

        let mut tt2 = build_test_types();
        let sym_known = tt2.interns.intern_str("known_callee");
        let (mut b2, ps2) = Tb::new(2, &[tt2.t_u32], tt2.t_u32);
        let n2 = ps2[0];
        let fn_const = b2.op(
            FuncBuilder::ENTRY,
            tt2.t_fn_ptr,
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(DirectItemRef {
                    item: dummy_item(96),
                    link_name: sym_known,
                }),
                offset: 0,
            }),
        );
        let z2 = b2.op(FuncBuilder::ENTRY, tt2.t_u32, u32_const(0));
        let h2 = b2.block();
        let bd2 = b2.block();
        let ex2 = b2.block();
        b2.goto(FuncBuilder::ENTRY, h2, vec![z2, z2]);
        let ik = b2.bparam(h2, tt2.t_u32);
        let ak = b2.bparam(h2, tt2.t_u32);
        let ck = b2.op(
            h2,
            tt2.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: ik,
                r: n2,
                ty: tt2.t_u32,
            },
        );
        b2.branch_bool(h2, ck, tt2.t_bool, bd2, ex2);
        let cr = b2.op(
            bd2,
            tt2.t_u32,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: fn_const,
                    signature: tt2.t_fn_ptr,
                },
                args: vec![ik],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        );
        let ak2 = b2.op(
            bd2,
            tt2.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: ak,
                r: cr,
                ty: tt2.t_u32,
            },
        );
        let one_k = b2.op(bd2, tt2.t_u32, u32_const(1));
        let ik2 = b2.op(
            bd2,
            tt2.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: ik,
                r: one_k,
                ty: tt2.t_u32,
            },
        );
        b2.goto(bd2, h2, vec![ik2, ak2]);
        b2.ret(ex2, ak);
        let js_known = emit_loop_js("t2_known", &b2.finish(), &tt2.interns, &plans, true, false);
        assert!(
            !js_known.contains("resolve_fn_addr"),
            "known callable fn ptr must not emit resolve_fn_addr:\n{js_known}"
        );
    }

    #[test]
    fn t4a_hoists_only_used_fat_slice_lanes_and_preserves_escaping_slice_ident() {
        let mut tt = build_test_types();
        let sym_sink = tt.interns.intern_str("sink_slice");

        let (mut b, ps) = Tb::new(10, &[tt.t_ref_slice_u8], tt.t_u32);
        let s = ps[0];
        let zero = b.op(FuncBuilder::ENTRY, tt.t_u32, u32_const(0));
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        b.goto(FuncBuilder::ENTRY, hdr, vec![zero, zero]);
        let i = b.bparam(hdr, tt.t_u32);
        let acc = b.bparam(hdr, tt.t_u32);
        let len = b.op(
            hdr,
            tt.t_u32,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s,
                ty: tt.t_ref_slice_u8,
            },
        );
        let cond = b.op(
            hdr,
            tt.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: len,
                ty: tt.t_u32,
            },
        );
        b.branch_bool(hdr, cond, tt.t_bool, body, exit);
        let elem_ref = b.op(
            body,
            tt.t_ref_u8,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![Proj::Deref, Proj::Index(i)],
                mutable: false,
            },
        );
        let elem = b.op(body, tt.t_u8, OpKind::Deref(elem_ref));
        let elem32 = b.op(
            body,
            tt.t_u32,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: elem,
                from: tt.t_u8,
                to: tt.t_u32,
            },
        );
        let _call = b.op(
            body,
            tt.t_unit,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_item(99),
                    link_name: sym_sink,
                },
                args: vec![s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        );
        let acc2 = b.op(
            body,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: elem32,
                ty: tt.t_u32,
            },
        );
        let one = b.op(body, tt.t_u32, u32_const(1));
        let i2 = b.op(
            body,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: tt.t_u32,
            },
        );
        b.goto(body, hdr, vec![i2, acc2]);
        b.ret(exit, acc);

        let plans = WholeProgramPlans::default();
        let js = emit_loop_js("t4a_escape", &b.finish(), &tt.interns, &plans, true, true);
        let (pre, lp) = split_before_and_inside_first_loop(&js);
        assert!(
            pre.contains(".$b") && pre.contains(".$o") && pre.contains(".$l"),
            "T4a must hoist $b, $o, $l into preheader:\n{js}"
        );
        assert!(
            !lp.contains(".$b") && !lp.contains(".$o") && !lp.contains(".$l"),
            "T4a must eliminate $b/$o/$l property reads inside loop:\n{js}"
        );
        assert!(
            lp.contains("sink_slice(") && !lp.contains("{ $b:"),
            "escaping whole slice call must pass original ident with zero object rebuild:\n{js}"
        );

        let (mut bl, psl) = Tb::new(11, &[tt.t_ref_slice_u8], tt.t_u32);
        let s2 = psl[0];
        let z2 = bl.op(FuncBuilder::ENTRY, tt.t_u32, u32_const(0));
        let h2 = bl.block();
        let bd2 = bl.block();
        let ex2 = bl.block();
        bl.goto(FuncBuilder::ENTRY, h2, vec![z2]);
        let iv = bl.bparam(h2, tt.t_u32);
        let l2 = bl.op(
            h2,
            tt.t_u32,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s2,
                ty: tt.t_ref_slice_u8,
            },
        );
        let c2 = bl.op(
            h2,
            tt.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: iv,
                r: l2,
                ty: tt.t_u32,
            },
        );
        bl.branch_bool(h2, c2, tt.t_bool, bd2, ex2);
        let one2 = bl.op(bd2, tt.t_u32, u32_const(1));
        let iv2 = bl.op(
            bd2,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: iv,
                r: one2,
                ty: tt.t_u32,
            },
        );
        bl.goto(bd2, h2, vec![iv2]);
        bl.ret(ex2, iv);
        let js_len = emit_loop_js(
            "t4a_len_only",
            &bl.finish(),
            &tt.interns,
            &plans,
            true,
            true,
        );
        let (pre_l, lp_l) = split_before_and_inside_first_loop(&js_len);
        assert!(
            pre_l.contains(".$l") && !pre_l.contains(".$b") && !pre_l.contains(".$o"),
            "PtrMetadata-only loop must hoist ONLY .$l:\n{js_len}"
        );
        assert!(
            !lp_l.contains(".$l"),
            "PtrMetadata-only loop must not reread .$l inside loop:\n{js_len}"
        );
    }

    fn build_unrolled_slice_sum_loop(
        tt: &TestTypes,
        slice_ty: TypeId,
        num_reads: usize,
        hash: u64,
    ) -> Func {
        let (mut b, ps) = Tb::new(hash, &[slice_ty, tt.t_u32], tt.t_u32);
        let (s, n) = (ps[0], ps[1]);
        let z = b.op(FuncBuilder::ENTRY, tt.t_u32, u32_const(0));
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        b.goto(FuncBuilder::ENTRY, hdr, vec![z, z]);
        let i = b.bparam(hdr, tt.t_u32);
        let acc = b.bparam(hdr, tt.t_u32);
        let cond = b.op(
            hdr,
            tt.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: tt.t_u32,
            },
        );
        b.branch_bool(hdr, cond, tt.t_bool, body, exit);
        let mut cur_acc = acc;
        for k in 0..num_reads {
            let ck = b.op(body, tt.t_u32, u32_const(k as u32));
            let idx = b.op(
                body,
                tt.t_u32,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: ck,
                    ty: tt.t_u32,
                },
            );
            let r = b.op(
                body,
                tt.t_ref_u8,
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
            );
            let v = b.op(body, tt.t_u8, OpKind::Deref(r));
            let v32 = b.op(
                body,
                tt.t_u32,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    from: tt.t_u8,
                    to: tt.t_u32,
                },
            );
            cur_acc = b.op(
                body,
                tt.t_u32,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur_acc,
                    r: v32,
                    ty: tt.t_u32,
                },
            );
        }
        let step = b.op(body, tt.t_u32, u32_const(num_reads as u32));
        let i2 = b.op(
            body,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: step,
                ty: tt.t_u32,
            },
        );
        b.goto(body, hdr, vec![i2, cur_acc]);
        b.ret(exit, acc);
        b.finish()
    }

    #[test]
    fn t5_hoists_zero_off_readonly_slice_view_and_rejects_mut_and_low_reads() {
        let tt = build_test_types();
        let plans = WholeProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            ..WholeProgramPlans::default()
        };

        let func4 = build_unrolled_slice_sum_loop(&tt, tt.t_ref_slice_u8, 4, 24);
        let js4 = emit_loop_js("t5_pos4", &func4, &tt.interns, &plans, true, true);
        let (pre4, lp4) = split_before_and_inside_first_loop(&js4);
        assert!(
            pre4.contains("ArrayBuffer.isView") && pre4.contains(".subarray("),
            "T5 must hoist zero-offset subarray view for 4 reads on &[u8]:\n{js4}"
        );
        assert!(
            !lp4.contains("subarray"),
            "T5 must not repeat subarray inside loop:\n{js4}"
        );

        let func_mut = build_unrolled_slice_sum_loop(&tt, tt.t_mut_slice_u8, 4, 25);
        let js_mut = emit_loop_js("t5_neg_mut", &func_mut, &tt.interns, &plans, true, true);
        assert!(
            !js_mut.contains("subarray"),
            "T5 MUST NOT hoist zero-offset view for &mut [u8]:\n{js_mut}"
        );

        let func2 = build_unrolled_slice_sum_loop(&tt, tt.t_ref_slice_u8, 2, 26);
        let js2 = emit_loop_js("t5_neg_low", &func2, &tt.interns, &plans, true, true);
        assert!(
            !js2.contains("subarray"),
            "T5 MUST NOT hoist zero-offset view for only 2 flat-loop reads:\n{js2}"
        );

        // Negative 3: `ByteViewPlan::RawByteDerefs` (possible Proxy backing) must fail closed.
        let plans_bv = WholeProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
            ..WholeProgramPlans::default()
        };
        let js_bv = emit_loop_js("t5_neg_bv", &func4, &tt.interns, &plans_bv, true, true);
        assert!(
            !js_bv.contains("subarray"),
            "T5 MUST fail closed under ByteViewPlan::RawByteDerefs:\n{js_bv}"
        );
    }

    #[test]
    fn t5_hoists_to_outer_loop_for_call_free_inner_loop_and_preserves_escaping_elem_ref() {
        let mut tt = build_test_types();
        let sym_sink_ref = tt.interns.intern_str("sink_elem_ref");
        let (mut b, ps) = Tb::new(35, &[tt.t_ref_slice_u8, tt.t_u32], tt.t_u32);
        let (s, n) = (ps[0], ps[1]);
        let z = b.op(FuncBuilder::ENTRY, tt.t_u32, u32_const(0));
        let outer_hdr = b.block();
        let outer_body = b.block();
        let inner_hdr = b.block();
        let inner_body = b.block();
        let outer_latch = b.block();
        let exit = b.block();

        b.goto(FuncBuilder::ENTRY, outer_hdr, vec![z, z]);
        let i = b.bparam(outer_hdr, tt.t_u32);
        let acc = b.bparam(outer_hdr, tt.t_u32);
        let oc = b.op(
            outer_hdr,
            tt.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: tt.t_u32,
            },
        );
        b.branch_bool(outer_hdr, oc, tt.t_bool, outer_body, exit);
        let esc_ref = b.op(
            outer_body,
            tt.t_ref_u8,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 1,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
        );
        let _c = b.op(
            outer_body,
            tt.t_unit,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_item(98),
                    link_name: sym_sink_ref,
                },
                args: vec![esc_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        );
        b.goto(outer_body, inner_hdr, vec![z, acc]);
        let j = b.bparam(inner_hdr, tt.t_u32);
        let iacc = b.bparam(inner_hdr, tt.t_u32);
        let ic = b.op(
            inner_hdr,
            tt.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: j,
                r: n,
                ty: tt.t_u32,
            },
        );
        b.branch_bool(inner_hdr, ic, tt.t_bool, inner_body, outer_latch);
        let r1 = b.op(
            inner_body,
            tt.t_ref_u8,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![Proj::Deref, Proj::Index(j)],
                mutable: false,
            },
        );
        let v1 = b.op(inner_body, tt.t_u8, OpKind::Deref(r1));
        let r2 = b.op(
            inner_body,
            tt.t_ref_u8,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![Proj::Deref, Proj::Index(i)],
                mutable: false,
            },
        );
        let v2 = b.op(inner_body, tt.t_u8, OpKind::Deref(r2));
        let sum_u8 = b.op(
            inner_body,
            tt.t_u8,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v1,
                r: v2,
                ty: tt.t_u8,
            },
        );
        let sum32 = b.op(
            inner_body,
            tt.t_u32,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: sum_u8,
                from: tt.t_u8,
                to: tt.t_u32,
            },
        );
        let iacc2 = b.op(
            inner_body,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: iacc,
                r: sum32,
                ty: tt.t_u32,
            },
        );
        let one = b.op(inner_body, tt.t_u32, u32_const(1));
        let j2 = b.op(
            inner_body,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: j,
                r: one,
                ty: tt.t_u32,
            },
        );
        b.goto(inner_body, inner_hdr, vec![j2, iacc2]);
        let one_o = b.op(outer_latch, tt.t_u32, u32_const(1));
        let i2 = b.op(
            outer_latch,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one_o,
                ty: tt.t_u32,
            },
        );
        b.goto(outer_latch, outer_hdr, vec![i2, iacc]);
        b.ret(exit, acc);

        let plans = WholeProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            ..WholeProgramPlans::default()
        };
        let js = emit_loop_js("t5_nested", &b.finish(), &tt.interns, &plans, true, true);
        let (pre, lp) = split_before_and_inside_first_loop(&js);
        assert!(
            pre.contains("ArrayBuffer.isView") && pre.contains(".subarray("),
            "T5 must hoist zero-offset view BEFORE the outer loop:\n{js}"
        );
        assert!(
            !lp.contains(".subarray("),
            "inner loop must reuse outer-loop zero-offset view without re-hoisting:\n{js}"
        );
        assert!(
            lp.contains("sink_elem_ref({"),
            "escaping &s[0] must preserve original slot identity instead of zero-offset view:\n{js}"
        );
    }

    #[test]
    fn t6_hoists_soa_slice_and_non_realloc_vec_cols_and_rejects_push_in_loop() {
        let tt = build_test_types();
        let soa_plan = test_soa_plan(&tt);
        let plans = WholeProgramPlans {
            soa: Some(&soa_plan),
            ..WholeProgramPlans::default()
        };

        let (mut b, ps) = Tb::new(40, &[tt.t_ref_slice_body, tt.t_u32], tt.t_f64);
        let (s, n) = (ps[0], ps[1]);
        let z0 = b.op(FuncBuilder::ENTRY, tt.t_u32, u32_const(0));
        let fz = b.op(FuncBuilder::ENTRY, tt.t_f64, f64_zero());
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        b.goto(FuncBuilder::ENTRY, hdr, vec![z0, fz]);
        let i = b.bparam(hdr, tt.t_u32);
        let acc = b.bparam(hdr, tt.t_f64);
        let cond = b.op(
            hdr,
            tt.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: tt.t_u32,
            },
        );
        b.branch_bool(hdr, cond, tt.t_bool, body, exit);
        let rx = b.op(
            body,
            tt.t_ref_f64,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![
                    Proj::Deref,
                    Proj::Index(i),
                    Proj::Field {
                        field: 0,
                        ty: tt.t_f64,
                    },
                ],
                mutable: false,
            },
        );
        let vx = b.op(body, tt.t_f64, OpKind::Deref(rx));
        let ry = b.op(
            body,
            tt.t_ref_f64,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![
                    Proj::Deref,
                    Proj::Index(i),
                    Proj::Field {
                        field: 1,
                        ty: tt.t_f64,
                    },
                ],
                mutable: false,
            },
        );
        let vy = b.op(body, tt.t_f64, OpKind::Deref(ry));
        let sum_xy = b.op(
            body,
            tt.t_f64,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: vx,
                r: vy,
                ty: tt.t_f64,
            },
        );
        let acc2 = b.op(
            body,
            tt.t_f64,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: sum_xy,
                ty: tt.t_f64,
            },
        );
        let one = b.op(body, tt.t_u32, u32_const(1));
        let i2 = b.op(
            body,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: tt.t_u32,
            },
        );
        b.goto(body, hdr, vec![i2, acc2]);
        b.ret(exit, acc);

        let js_slice = emit_loop_js("t6_soa_slice", &b.finish(), &tt.interns, &plans, true, true);
        let (pre_s, lp_s) = split_before_and_inside_first_loop(&js_slice);
        assert!(
            pre_s.contains(".f0") && pre_s.contains(".f1") && !pre_s.contains(".f2"),
            "T6 must hoist ONLY accessed columns f0/f1 (not unused f2):\n{js_slice}"
        );
        assert!(
            !lp_s.contains(".f0") && !lp_s.contains(".f1"),
            "T6 must eliminate .f0/.f1 column property loads inside loop:\n{js_slice}"
        );

        let build_vec_loop = |with_push: bool| -> Func {
            let (mut bv, psv) = Tb::new(
                41 + u64::from(with_push),
                &[tt.t_mut_vec_body, tt.t_u32],
                tt.t_f64,
            );
            let (vp, nv) = (psv[0], psv[1]);
            let zv = bv.op(FuncBuilder::ENTRY, tt.t_u32, u32_const(0));
            let fzv = bv.op(FuncBuilder::ENTRY, tt.t_f64, f64_zero());
            let h = bv.block();
            let bd = bv.block();
            let ex = bv.block();
            bv.goto(FuncBuilder::ENTRY, h, vec![zv, fzv]);
            let iv = bv.bparam(h, tt.t_u32);
            let av = bv.bparam(h, tt.t_f64);
            let cv = bv.op(
                h,
                tt.t_bool,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: iv,
                    r: nv,
                    ty: tt.t_u32,
                },
            );
            bv.branch_bool(h, cv, tt.t_bool, bd, ex);
            let sl = bv.op(
                bd,
                tt.t_mut_slice_body,
                OpKind::SoaVec(Box::new(SoaVecOp {
                    action: SoaVecAction::AsMutSlice { vec: vp },
                    meta: SoaVecMeta {
                        elem_ty: tt.t_body,
                        vec_ty: Some(tt.t_vec_body),
                        has_js_ref_cols: false,
                    },
                })),
            );
            let rxv = bv.op(
                bd,
                tt.t_mut_f64,
                OpKind::BorrowView {
                    root: Root::Value(sl),
                    path: vec![
                        Proj::Deref,
                        Proj::Index(iv),
                        Proj::Field {
                            field: 0,
                            ty: tt.t_f64,
                        },
                    ],
                    mutable: true,
                },
            );
            let vxv = bv.op(bd, tt.t_f64, OpKind::Deref(rxv));
            if with_push {
                let agg = bv.op(
                    bd,
                    tt.t_body,
                    OpKind::Aggregate {
                        ty: tt.t_body,
                        variant: 0,
                        active_field: None,
                        fields: vec![vxv, vxv, vxv],
                    },
                );
                bv.effect(
                    bd,
                    OpKind::SoaVec(Box::new(SoaVecOp {
                        action: SoaVecAction::Push { vec: vp, elem: agg },
                        meta: SoaVecMeta {
                            elem_ty: tt.t_body,
                            vec_ty: Some(tt.t_vec_body),
                            has_js_ref_cols: false,
                        },
                    })),
                );
            }
            let av2 = bv.op(
                bd,
                tt.t_f64,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: av,
                    r: vxv,
                    ty: tt.t_f64,
                },
            );
            let onev = bv.op(bd, tt.t_u32, u32_const(1));
            let iv2 = bv.op(
                bd,
                tt.t_u32,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: iv,
                    r: onev,
                    ty: tt.t_u32,
                },
            );
            bv.goto(bd, h, vec![iv2, av2]);
            bv.ret(ex, av);
            bv.finish()
        };

        let js_vec_ok = emit_loop_js(
            "t6_soa_vec_ok",
            &build_vec_loop(false),
            &tt.interns,
            &plans,
            true,
            true,
        );
        let (pre_v, lp_v) = split_before_and_inside_first_loop(&js_vec_ok);
        assert!(
            pre_v.contains(".buf") && pre_v.contains(".f0"),
            "T6 must hoist v.buf and .f0 for non-reallocating SoA Vec loop:\n{js_vec_ok}"
        );
        assert!(
            !lp_v.contains(".f0"),
            "T6 must eliminate .f0 loads inside non-reallocating SoA Vec loop:\n{js_vec_ok}"
        );

        let js_vec_push = emit_loop_js(
            "t6_soa_vec_push",
            &build_vec_loop(true),
            &tt.interns,
            &plans,
            true,
            true,
        );
        let (pre_p, _lp_p) = split_before_and_inside_first_loop(&js_vec_push);
        assert!(
            !pre_p.contains(".buf") && !pre_p.contains(".f0"),
            "T6 MUST NOT hoist v.buf or .f0 when SoaVec::Push can reallocate in loop:\n{js_vec_push}"
        );
    }

    #[test]
    fn t8_unwindow_hoisting_and_zero_trip_nullable_raw_ptr_guard() {
        let tt = build_test_types();
        let plans = WholeProgramPlans::default();

        // 1. Negative: raw `*const [u8; 4]` indexed ONLY inside `while (i < n)` body (0-trip safe!).
        let (mut b_neg, ps0) = Tb::new(50, &[tt.t_raw_arr4_u8, tt.t_u32], tt.t_u32);
        let (p_raw, n_raw) = (ps0[0], ps0[1]);
        let z0 = b_neg.op(FuncBuilder::ENTRY, tt.t_u32, u32_const(0));
        let h0 = b_neg.block();
        let bd0 = b_neg.block();
        let ex0 = b_neg.block();
        b_neg.goto(FuncBuilder::ENTRY, h0, vec![z0, z0]);
        let i0 = b_neg.bparam(h0, tt.t_u32);
        let acc0 = b_neg.bparam(h0, tt.t_u32);
        let c0 = b_neg.op(
            h0,
            tt.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i0,
                r: n_raw,
                ty: tt.t_u32,
            },
        );
        b_neg.branch_bool(h0, c0, tt.t_bool, bd0, ex0);
        let er0 = b_neg.op(
            bd0,
            tt.t_ref_u8,
            OpKind::BorrowView {
                root: Root::Value(p_raw),
                path: vec![Proj::Deref, Proj::Index(i0)],
                mutable: false,
            },
        );
        let v0 = b_neg.op(bd0, tt.t_u8, OpKind::Deref(er0));
        let v0_32 = b_neg.op(
            bd0,
            tt.t_u32,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: v0,
                from: tt.t_u8,
                to: tt.t_u32,
            },
        );
        let a0_2 = b_neg.op(
            bd0,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc0,
                r: v0_32,
                ty: tt.t_u32,
            },
        );
        let o0 = b_neg.op(bd0, tt.t_u32, u32_const(1));
        let i0_2 = b_neg.op(
            bd0,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i0,
                r: o0,
                ty: tt.t_u32,
            },
        );
        b_neg.goto(bd0, h0, vec![i0_2, a0_2]);
        b_neg.ret(ex0, acc0);
        let js_neg = emit_loop_js(
            "t8_neg_zero_trip",
            &b_neg.finish(),
            &tt.interns,
            &plans,
            true,
            false,
        );
        let (pre_n, lp_n) = split_before_and_inside_first_loop(&js_neg);
        assert!(
            !pre_n.contains("unwindow") && lp_n.contains("unwindow"),
            "T8 MUST NOT hoist unwindow for nullable raw ptr only indexed inside 0-trip body:\n{js_neg}"
        );

        // 2. Positive (T8b unwindow hoisting): unconditionally indexed in loop entry block.
        let (mut b_pos, ps1) = Tb::new(51, &[tt.t_raw_arr4_u8, tt.t_u32], tt.t_u32);
        let (p1, n1) = (ps1[0], ps1[1]);
        let z1 = b_pos.op(FuncBuilder::ENTRY, tt.t_u32, u32_const(0));
        let h1 = b_pos.block();
        let bd1 = b_pos.block();
        let ex1 = b_pos.block();
        b_pos.goto(FuncBuilder::ENTRY, h1, vec![z1, z1]);
        let i1 = b_pos.bparam(h1, tt.t_u32);
        let acc1 = b_pos.bparam(h1, tt.t_u32);
        let er_hdr = b_pos.op(
            h1,
            tt.t_ref_u8,
            OpKind::BorrowView {
                root: Root::Value(p1),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
        );
        let vh = b_pos.op(h1, tt.t_u8, OpKind::Deref(er_hdr));
        let vh32 = b_pos.op(
            h1,
            tt.t_u32,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: vh,
                from: tt.t_u8,
                to: tt.t_u32,
            },
        );
        let c1 = b_pos.op(
            h1,
            tt.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i1,
                r: n1,
                ty: tt.t_u32,
            },
        );
        b_pos.branch_bool(h1, c1, tt.t_bool, bd1, ex1);
        let er_bd = b_pos.op(
            bd1,
            tt.t_ref_u8,
            OpKind::BorrowView {
                root: Root::Value(p1),
                path: vec![Proj::Deref, Proj::Index(i1)],
                mutable: false,
            },
        );
        let vb = b_pos.op(bd1, tt.t_u8, OpKind::Deref(er_bd));
        let vb32 = b_pos.op(
            bd1,
            tt.t_u32,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: vb,
                from: tt.t_u8,
                to: tt.t_u32,
            },
        );
        let sum1 = b_pos.op(
            bd1,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: vh32,
                r: vb32,
                ty: tt.t_u32,
            },
        );
        let acc1_2 = b_pos.op(
            bd1,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc1,
                r: sum1,
                ty: tt.t_u32,
            },
        );
        let o1 = b_pos.op(bd1, tt.t_u32, u32_const(1));
        let i1_2 = b_pos.op(
            bd1,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i1,
                r: o1,
                ty: tt.t_u32,
            },
        );
        b_pos.goto(bd1, h1, vec![i1_2, acc1_2]);
        b_pos.ret(ex1, acc1);
        let js_pos = emit_loop_js(
            "t8_pos_unwindow",
            &b_pos.finish(),
            &tt.interns,
            &plans,
            true,
            false,
        );
        let (pre_p, lp_p) = split_before_and_inside_first_loop(&js_pos);
        assert!(
            pre_p.contains("__rt.unwindow("),
            "T8b must hoist __rt.unwindow into preheader when unconditionally dereferenced:\n{js_pos}"
        );
        assert!(
            !lp_p.contains("unwindow"),
            "T8b must eliminate __rt.unwindow inside the loop:\n{js_pos}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises T8a non-window cell elision, T8a proven window elision, and T8b raw_array_to_ref hoisting"
    )]
    fn t8_non_window_proven_window_elision_and_array_ref_hoisting() {
        let tt = build_test_types();
        let plans = WholeProgramPlans::default();

        // 3. Positive (T8a non-window elision): boxed local `[u8; 4]` cell -> zero `__rt.unwindow`!
        let (mut b_nw, ps_nw) = Tb::new(52, &[tt.t_u32], tt.t_u32);
        let n_nw = ps_nw[0];
        let cell_id = b_nw.cell(tt.t_arr4_u8, true);
        b_nw.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell_id));
        let b7 = b_nw.op(
            FuncBuilder::ENTRY,
            tt.t_u8,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W8,
            }),
        );
        let arr_val = b_nw.op(
            FuncBuilder::ENTRY,
            tt.t_arr4_u8,
            OpKind::Repeat { v: b7, count: 4 },
        );
        b_nw.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: cell_id,
                v: arr_val,
            },
        );
        let raw_cell = b_nw.op(
            FuncBuilder::ENTRY,
            tt.t_raw_arr4_u8,
            OpKind::RawView {
                root: Root::Cell(cell_id),
                path: Vec::new(),
                mutable: false,
            },
        );
        let z_nw = b_nw.op(FuncBuilder::ENTRY, tt.t_u32, u32_const(0));
        let h_nw = b_nw.block();
        let bd_nw = b_nw.block();
        let ex_nw = b_nw.block();
        b_nw.goto(FuncBuilder::ENTRY, h_nw, vec![z_nw, z_nw]);
        let i_nw = b_nw.bparam(h_nw, tt.t_u32);
        let a_nw = b_nw.bparam(h_nw, tt.t_u32);
        let er_nw = b_nw.op(
            h_nw,
            tt.t_ref_u8,
            OpKind::BorrowView {
                root: Root::Value(raw_cell),
                path: vec![Proj::Deref, Proj::Index(i_nw)],
                mutable: false,
            },
        );
        let v_nw = b_nw.op(h_nw, tt.t_u8, OpKind::Deref(er_nw));
        let v_nw32 = b_nw.op(
            h_nw,
            tt.t_u32,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: v_nw,
                from: tt.t_u8,
                to: tt.t_u32,
            },
        );
        let c_nw = b_nw.op(
            h_nw,
            tt.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i_nw,
                r: n_nw,
                ty: tt.t_u32,
            },
        );
        b_nw.branch_bool(h_nw, c_nw, tt.t_bool, bd_nw, ex_nw);
        let a_nw2 = b_nw.op(
            bd_nw,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a_nw,
                r: v_nw32,
                ty: tt.t_u32,
            },
        );
        let o_nw = b_nw.op(bd_nw, tt.t_u32, u32_const(1));
        let i_nw2 = b_nw.op(
            bd_nw,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i_nw,
                r: o_nw,
                ty: tt.t_u32,
            },
        );
        b_nw.goto(bd_nw, h_nw, vec![i_nw2, a_nw2]);
        b_nw.ret(ex_nw, a_nw);
        let js_nonwin = emit_loop_js(
            "t8a_non_window",
            &b_nw.finish(),
            &tt.interns,
            &plans,
            true,
            false,
        );
        assert!(
            !js_nonwin.contains("unwindow"),
            "T8a non-window boxed [u8; 4] cell ptr must elide __rt.unwindow completely:\n{js_nonwin}"
        );

        // 4. Positive (T8a proven windowed chunk ptr): `*const u8 -> *const [u8; 4]` cast.
        let (mut b_win, ps_w) = Tb::new(53, &[tt.t_raw_u8, tt.t_u32], tt.t_u32);
        let (raw_b, n_w) = (ps_w[0], ps_w[1]);
        let win_p = b_win.op(
            FuncBuilder::ENTRY,
            tt.t_raw_arr4_u8,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_b,
                from: tt.t_raw_u8,
                to: tt.t_raw_arr4_u8,
            },
        );
        let zw = b_win.op(FuncBuilder::ENTRY, tt.t_u32, u32_const(0));
        let hw = b_win.block();
        let bdw = b_win.block();
        let exw = b_win.block();
        b_win.goto(FuncBuilder::ENTRY, hw, vec![zw, zw]);
        let iw = b_win.bparam(hw, tt.t_u32);
        let aw = b_win.bparam(hw, tt.t_u32);
        let erw = b_win.op(
            hw,
            tt.t_ref_u8,
            OpKind::BorrowView {
                root: Root::Value(win_p),
                path: vec![Proj::Deref, Proj::Index(iw)],
                mutable: false,
            },
        );
        let vw = b_win.op(hw, tt.t_u8, OpKind::Deref(erw));
        let vw32 = b_win.op(
            hw,
            tt.t_u32,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: vw,
                from: tt.t_u8,
                to: tt.t_u32,
            },
        );
        let cw = b_win.op(
            hw,
            tt.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: iw,
                r: n_w,
                ty: tt.t_u32,
            },
        );
        b_win.branch_bool(hw, cw, tt.t_bool, bdw, exw);
        let aw2 = b_win.op(
            bdw,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: aw,
                r: vw32,
                ty: tt.t_u32,
            },
        );
        let ow = b_win.op(bdw, tt.t_u32, u32_const(1));
        let iw2 = b_win.op(
            bdw,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: iw,
                r: ow,
                ty: tt.t_u32,
            },
        );
        b_win.goto(bdw, hw, vec![iw2, aw2]);
        b_win.ret(exw, aw);
        let js_win = emit_loop_js(
            "t8a_proven_win",
            &b_win.finish(),
            &tt.interns,
            &plans,
            true,
            false,
        );
        assert!(
            !js_win.contains("unwindow"),
            "T8a proven windowed chunk ptr must elide __rt.unwindow completely:\n{js_win}"
        );

        // 5. Positive (T8b `raw_array_to_ref` hoisting): unconditionally converted in entry block.
        let (mut b_ref, ps_r) = Tb::new(54, &[tt.t_raw_arr4_u8, tt.t_u32], tt.t_u32);
        let (pr, nr) = (ps_r[0], ps_r[1]);
        let zr = b_ref.op(FuncBuilder::ENTRY, tt.t_u32, u32_const(0));
        let hr = b_ref.block();
        let bdr = b_ref.block();
        let exr = b_ref.block();
        b_ref.goto(FuncBuilder::ENTRY, hr, vec![zr, zr]);
        let ir = b_ref.bparam(hr, tt.t_u32);
        let ar = b_ref.bparam(hr, tt.t_u32);
        let arr_ref = b_ref.op(
            hr,
            tt.t_ref_arr4_u8,
            OpKind::BorrowView {
                root: Root::Value(pr),
                path: vec![Proj::Deref],
                mutable: false,
            },
        );
        let er_r = b_ref.op(
            hr,
            tt.t_ref_u8,
            OpKind::BorrowView {
                root: Root::Value(arr_ref),
                path: vec![Proj::Deref, Proj::Index(ir)],
                mutable: false,
            },
        );
        let vr = b_ref.op(hr, tt.t_u8, OpKind::Deref(er_r));
        let vr32 = b_ref.op(
            hr,
            tt.t_u32,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: vr,
                from: tt.t_u8,
                to: tt.t_u32,
            },
        );
        let cr = b_ref.op(
            hr,
            tt.t_bool,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: ir,
                r: nr,
                ty: tt.t_u32,
            },
        );
        b_ref.branch_bool(hr, cr, tt.t_bool, bdr, exr);
        let ar2 = b_ref.op(
            bdr,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: ar,
                r: vr32,
                ty: tt.t_u32,
            },
        );
        let or = b_ref.op(bdr, tt.t_u32, u32_const(1));
        let ir2 = b_ref.op(
            bdr,
            tt.t_u32,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: ir,
                r: or,
                ty: tt.t_u32,
            },
        );
        b_ref.goto(bdr, hr, vec![ir2, ar2]);
        b_ref.ret(exr, ar);
        let js_ref = emit_loop_js(
            "t8b_array_ref",
            &b_ref.finish(),
            &tt.interns,
            &plans,
            true,
            false,
        );
        let (pre_r, lp_r) = split_before_and_inside_first_loop(&js_ref);
        assert!(
            pre_r.contains("__rt.array_ref("),
            "T8b must hoist raw_array_to_ref into preheader:\n{js_ref}"
        );
        assert!(
            !lp_r.contains("array_ref"),
            "T8b must eliminate raw_array_to_ref inside loop:\n{js_ref}"
        );
    }
}
