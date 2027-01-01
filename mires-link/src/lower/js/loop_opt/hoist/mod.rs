//! Loop-invariant property hoisting (LICM across cold diverging calls).

mod alias;
mod copy_opt;
mod guarded;
mod iv_norm;
mod props;
mod slice_sink;
#[cfg(test)]
mod tests;
mod window;

use std::collections::{BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{self, ArgOrElem, AssignTarget, Expr, Stmt, Visit};

use crate::item::JsName;
use crate::lower::js::ast_util::{
    collect_written_idents_expr, collect_written_idents_stmts_with, scan_local_rw_usage,
    stmts_definitely_diverge, LocalRwSummary, WriteScanMode,
};
use crate::lower::js::loop_opt::util::{
    collect_any_prop_name_writes_stmts, stmts_have_loop, stmts_have_mutating_nested_fn,
};

use alias::{
    collect_escaped_idents_stmts, collect_prop_writes_expr, count_all_ident_reads_in_fn,
    is_fresh_unaliased_rhs, is_fresh_vec_with_fresh_buf_rhs, prune_escaped_fresh_assign_target,
    prune_escaped_fresh_expr, prune_escaped_fresh_stmts,
};
use props::{hoist_loop_props, is_guaranteed_non_null_rhs_in, UncondPropVisitor};
use slice_sink::sink_speculative_loop_stmts;
use window::{expr_has_mutating_call, stmts_have_mutating_call};

#[derive(Clone, Default)]
pub(super) struct LicmState {
    pub(super) non_null: HashSet<String>,
    pub(super) non_null_props: HashSet<(String, String)>,
    pub(super) prop_aliases: HashMap<String, (String, String)>,
    /// Pre-loop locals freshly allocated via object/array/NativeVec constructors that have never
    /// escaped as whole objects since their latest definition.
    pub(super) fresh_unaliased_objs: HashSet<String>,
    /// Subset of `fresh_unaliased_objs` whose `.buf` backing storage also has never escaped.
    pub(super) fresh_unaliased_bufs: HashSet<String>,
}

impl LicmState {
    fn invalidate_ident(&mut self, w: &str) {
        self.non_null.remove(w);
        self.prop_aliases.remove(w);
        self.prop_aliases.retain(|_, (base, _)| base != w);
        self.non_null_props.retain(|(base, _)| base != w);
        self.fresh_unaliased_objs.remove(w);
        self.fresh_unaliased_bufs.remove(w);
    }

    fn invalidate_prop_name(&mut self, prop: &str) {
        self.prop_aliases.retain(|_, (_, p)| p != prop);
        self.non_null_props.retain(|(_, p)| p != prop);
    }

    fn invalidate_calls(&mut self) {
        self.prop_aliases.clear();
        self.non_null_props.clear();
    }

    fn invalidate_effects(
        &mut self,
        written: impl IntoIterator<Item = String>,
        prop_writes: impl IntoIterator<Item = String>,
        has_call: bool,
    ) {
        for w in written {
            self.invalidate_ident(&w);
        }
        for p in prop_writes {
            self.invalidate_prop_name(&p);
        }
        if has_call {
            self.invalidate_calls();
        }
    }

    fn record_unconditional_expr(
        &mut self,
        expr: &Expr,
        local_names: &HashSet<String>,
        readonly_callees: Option<&BTreeSet<JsName>>,
    ) {
        let mut bases = HashSet::new();
        UncondPropVisitor {
            bases: &mut bases,
            nested: Some(&mut self.non_null_props),
        }
        .visit_expr(expr);
        for b in bases {
            if let Some((orig_obj, orig_prop)) = self.prop_aliases.get(&b).cloned() {
                self.non_null_props.insert((orig_obj, orig_prop));
            }
            self.non_null.insert(b);
        }
        if expr_has_mutating_call(expr, local_names, readonly_callees) {
            self.invalidate_calls();
        }
        let mut prop_w = HashSet::new();
        collect_prop_writes_expr(expr, &mut prop_w);
        for (_, p) in prop_w {
            self.invalidate_prop_name(&p);
        }
        prune_escaped_fresh_expr(
            expr,
            &mut self.fresh_unaliased_objs,
            &mut self.fresh_unaliased_bufs,
        );
    }

    fn record_unconditional_assign_target(
        &mut self,
        lhs: &AssignTarget,
        local_names: &HashSet<String>,
        readonly_callees: Option<&BTreeSet<JsName>>,
    ) {
        let mut bases = HashSet::new();
        UncondPropVisitor {
            bases: &mut bases,
            nested: Some(&mut self.non_null_props),
        }
        .visit_assign_target(lhs);
        for b in bases {
            if let Some((orig_obj, orig_prop)) = self.prop_aliases.get(&b).cloned() {
                self.non_null_props.insert((orig_obj, orig_prop));
            }
            self.non_null.insert(b);
        }
        let check_sub = |sub: &Expr, st: &mut Self| {
            if expr_has_mutating_call(sub, local_names, readonly_callees) {
                st.invalidate_calls();
            }
            let mut prop_w = HashSet::new();
            collect_prop_writes_expr(sub, &mut prop_w);
            for (_, p) in prop_w {
                st.invalidate_prop_name(&p);
            }
        };
        match lhs {
            AssignTarget::Ident(_) => {}
            AssignTarget::Member { object: obj, .. } => check_sub(obj, self),
            AssignTarget::Index(obj, key) => {
                check_sub(obj, self);
                check_sub(key, self);
            }
        }
        prune_escaped_fresh_assign_target(
            lhs,
            &mut self.fresh_unaliased_objs,
            &mut self.fresh_unaliased_bufs,
        );
    }
}

/// Proven-immutable slice descriptors and read-only flat `(buf, off)` parameter pairs.
#[derive(Default)]
pub(in crate::lower::js) struct ImmutableSliceFacts {
    /// Non-flat slice descriptors (`&[T]` and `&mut [T]`) whose `$b`/`$o`/`$l` descriptor fields
    /// are immutable throughout the function.
    pub descriptors: HashSet<String>,
    /// Subset of `descriptors` whose element storage is strictly read-only (`&[FreezeScalar]`).
    pub readonly_descriptors: HashSet<String>,
    /// Flat-ABI read-only scalar slice `(buf_ident, off_ident)` parameter pairs (`&[FreezeScalar]`).
    pub readonly_flat_pairs: Vec<(String, String)>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct FallbackSuppression(u8);

impl FallbackSuppression {
    const SOA: u8 = 1 << 0;
    const GUARDED: u8 = 1 << 1;

    pub(super) const fn in_soa(self) -> bool {
        (self.0 & Self::SOA) != 0
    }

    pub(super) const fn in_guarded(self) -> bool {
        (self.0 & Self::GUARDED) != 0
    }

    fn suppress_for_guard(self, cond: &Expr) -> Self {
        let mut bits = self.0;
        if props::is_soa_hoist_guard_cond(cond) {
            bits |= Self::SOA;
        }
        if props::is_guarded_loop_guard_cond(cond) {
            bits |= Self::GUARDED;
        }
        Self(bits)
    }
}

pub(super) struct HoistPropsCx<'a> {
    pub(super) local_names: &'a mut HashSet<String>,
    extra_decls: &'a mut Vec<(String, Option<Expr>)>,
    escaped_locals: &'a mut HashSet<String>,
    pub(super) immutable_slices: &'a HashSet<String>,
    pub(super) readonly_slice_descriptors: &'a HashSet<String>,
    pub(super) readonly_flat_pairs: &'a [(String, String)],
    readonly_callees: Option<&'a BTreeSet<JsName>>,
    fn_ident_reads: HashMap<String, usize>,
    pub(super) fn_has_raw: bool,
    pub(super) fallback: FallbackSuppression,
    pub(super) changed: bool,
}

pub(super) struct LoopHoistAnalysis {
    pub(super) assigned_in_loop: HashSet<String>,
    pub(super) props_written_in_loop: HashSet<(String, String)>,
    pub(super) any_prop_name_written: HashSet<String>,
    /// Objects passed directly to (or receivers of) any non-read-only call in the loop
    /// other than `arg0` of `is_nv_buf_realloc_helper` (which already marks `(v, "buf")` written).
    pub(super) call_mutated_objs: HashSet<String>,
    field_prop_reads: HashMap<(String, String), usize>,
    unwindow_field_reads: HashSet<(String, String)>,
    has_non_panic: bool,
    pub(super) has_mutating_call: bool,
    pub(super) loop_non_null: HashSet<String>,
    pub(super) loop_fresh_objs: HashSet<String>,
    pub(super) loop_fresh_bufs: HashSet<String>,
}

#[cfg(test)]
pub(in crate::lower::js) fn hoist_loop_invariant_props(
    stmts: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
    immutable_slices: &HashSet<String>,
    readonly_callees: Option<&BTreeSet<JsName>>,
) -> bool {
    let empty_ro = HashSet::new();
    hoist_loop_invariant_props_inner(
        stmts,
        local_names,
        extra_decls,
        immutable_slices,
        &empty_ro,
        &[],
        readonly_callees,
    )
}

pub(in crate::lower::js) fn hoist_loop_invariant_props_with_facts(
    stmts: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
    slice_facts: &ImmutableSliceFacts,
    readonly_callees: Option<&BTreeSet<JsName>>,
) -> bool {
    hoist_loop_invariant_props_inner(
        stmts,
        local_names,
        extra_decls,
        &slice_facts.descriptors,
        &slice_facts.readonly_descriptors,
        &slice_facts.readonly_flat_pairs,
        readonly_callees,
    )
}

/// Compact bitmask of pre-computed subtree properties in [`LoopTree`].
#[derive(Clone, Copy, Default)]
pub(super) struct LoopTreeFlags(u8);

impl LoopTreeFlags {
    pub(super) const HAS_LOOP: u8 = 1 << 0;
    pub(super) const HAS_WHILE: u8 = 1 << 1;
    pub(super) const HAS_BULK_SET: u8 = 1 << 2;

    #[inline]
    pub(super) const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }

    #[inline]
    const fn with(self, bit: u8) -> Self {
        Self(self.0 | bit)
    }

    #[inline]
    const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

pub(super) enum StmtTreeChildren {
    None,
    One(usize),
    Two(usize, usize),
    Many(Vec<usize>),
}

pub(super) struct StmtTreeNode {
    pub(super) flags: LoopTreeFlags,
    pub(super) children: StmtTreeChildren,
}

pub(super) struct BlockTreeNode {
    pub(super) flags: LoopTreeFlags,
    pub(super) stmts: Vec<StmtTreeNode>,
}

/// Pre-computed O(N) loop-presence (and optional TypedArray bulk-set) summary over all blocks
/// of a statement list, eliminating repeated O(D^2) `stmts_have_loop` scans on chained `if`/`else`.
pub(super) struct LoopTree {
    blocks: Vec<BlockTreeNode>,
}

fn expr_has_subarray_call(expr: &Expr) -> bool {
    match expr {
        Expr::Call(callee, _) => {
            matches!(callee.as_ref(), Expr::Member(_, prop) if prop == "subarray")
        }
        Expr::Cond(_, t, e) => expr_has_subarray_call(t) || expr_has_subarray_call(e),
        _ => false,
    }
}

fn expr_has_typed_array_bulk_set(expr: &Expr) -> bool {
    struct Scan {
        hit: bool,
    }
    impl Visit for Scan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.hit && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(callee, args) = expr {
                if matches!(callee.as_ref(), Expr::Member(_, prop) if prop == "set")
                    && (1..=2).contains(&args.len())
                    && matches!(args.first(), Some(ArgOrElem::Value(v)) if expr_has_subarray_call(v))
                {
                    self.hit = true;
                    return;
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut s = Scan { hit: false };
    s.visit_expr(expr);
    s.hit
}

fn leaf_stmt_has_bulk_set(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Const(_, e) => expr_has_typed_array_bulk_set(e),
        Stmt::Let(_, Some(e)) | Stmt::Return(Some(e)) => expr_has_typed_array_bulk_set(e),
        Stmt::Lets(decls) => decls
            .iter()
            .any(|(_, init)| init.as_ref().is_some_and(expr_has_typed_array_bulk_set)),
        _ => false,
    }
}

impl LoopTree {
    pub(super) fn build(stmts: &[Stmt], scan_bulk_set: bool) -> (Self, usize) {
        let mut tree = Self { blocks: Vec::new() };
        let root = tree.build_block(stmts, scan_bulk_set);
        (tree, root)
    }

    fn build_block(&mut self, stmts: &[Stmt], scan_bulk_set: bool) -> usize {
        let mut block_flags = LoopTreeFlags::default();
        let mut nodes = Vec::with_capacity(stmts.len());
        for stmt in stmts {
            let node = match stmt {
                Stmt::FunctionDecl { .. } => StmtTreeNode {
                    flags: LoopTreeFlags::default(),
                    children: StmtTreeChildren::None,
                },
                Stmt::Block(b) => {
                    let id = self.build_block(b, scan_bulk_set);
                    StmtTreeNode {
                        flags: self.blocks[id].flags,
                        children: StmtTreeChildren::One(id),
                    }
                }
                Stmt::LoopForever(b) => {
                    let id = self.build_block(b, scan_bulk_set);
                    StmtTreeNode {
                        flags: self.blocks[id].flags.with(LoopTreeFlags::HAS_LOOP),
                        children: StmtTreeChildren::One(id),
                    }
                }
                Stmt::While(c, b) => {
                    let id = self.build_block(b, scan_bulk_set);
                    let mut f = self.blocks[id]
                        .flags
                        .with(LoopTreeFlags::HAS_LOOP)
                        .with(LoopTreeFlags::HAS_WHILE);
                    if scan_bulk_set
                        && !f.has(LoopTreeFlags::HAS_BULK_SET)
                        && expr_has_typed_array_bulk_set(c)
                    {
                        f = f.with(LoopTreeFlags::HAS_BULK_SET);
                    }
                    StmtTreeNode {
                        flags: f,
                        children: StmtTreeChildren::One(id),
                    }
                }
                Stmt::If(c, tb, eb) => {
                    let t_id = self.build_block(tb, scan_bulk_set);
                    let mut f = self.blocks[t_id].flags;
                    let children = if let Some(e) = eb {
                        let e_id = self.build_block(e, scan_bulk_set);
                        f = f.union(self.blocks[e_id].flags);
                        StmtTreeChildren::Two(t_id, e_id)
                    } else {
                        StmtTreeChildren::One(t_id)
                    };
                    if scan_bulk_set
                        && !f.has(LoopTreeFlags::HAS_BULK_SET)
                        && expr_has_typed_array_bulk_set(c)
                    {
                        f = f.with(LoopTreeFlags::HAS_BULK_SET);
                    }
                    StmtTreeNode { flags: f, children }
                }
                Stmt::Labeled(_, inner) => {
                    let id = self.build_block(std::slice::from_ref(inner.as_ref()), scan_bulk_set);
                    StmtTreeNode {
                        flags: self.blocks[id].flags,
                        children: StmtTreeChildren::One(id),
                    }
                }
                Stmt::Switch(d, cases) => {
                    let mut f = LoopTreeFlags::default();
                    let mut case_ids = Vec::with_capacity(cases.len());
                    for case in cases {
                        let cid = self.build_block(case.body(), scan_bulk_set);
                        f = f.union(self.blocks[cid].flags);
                        if scan_bulk_set
                            && !f.has(LoopTreeFlags::HAS_BULK_SET)
                            && case.tests().any(expr_has_typed_array_bulk_set)
                        {
                            f = f.with(LoopTreeFlags::HAS_BULK_SET);
                        }
                        case_ids.push(cid);
                    }
                    if scan_bulk_set
                        && !f.has(LoopTreeFlags::HAS_BULK_SET)
                        && expr_has_typed_array_bulk_set(d)
                    {
                        f = f.with(LoopTreeFlags::HAS_BULK_SET);
                    }
                    StmtTreeNode {
                        flags: f,
                        children: StmtTreeChildren::Many(case_ids),
                    }
                }
                Stmt::TryCatch { body, handler, .. } => {
                    let b_id = self.build_block(body, scan_bulk_set);
                    let h_id = self.build_block(handler, scan_bulk_set);
                    StmtTreeNode {
                        flags: self.blocks[b_id].flags.union(self.blocks[h_id].flags),
                        children: StmtTreeChildren::Two(b_id, h_id),
                    }
                }
                other => {
                    let f = if scan_bulk_set && leaf_stmt_has_bulk_set(other) {
                        LoopTreeFlags::default().with(LoopTreeFlags::HAS_BULK_SET)
                    } else {
                        LoopTreeFlags::default()
                    };
                    StmtTreeNode {
                        flags: f,
                        children: StmtTreeChildren::None,
                    }
                }
            };
            block_flags = block_flags.union(node.flags);
            nodes.push(node);
        }
        let id = self.blocks.len();
        self.blocks.push(BlockTreeNode {
            flags: block_flags,
            stmts: nodes,
        });
        id
    }

    #[inline]
    pub(super) fn block(&self, block_id: usize) -> &BlockTreeNode {
        &self.blocks[block_id]
    }

    #[inline]
    pub(super) fn block_has(&self, block_id: usize, flag: u8) -> bool {
        self.blocks[block_id].flags.has(flag)
    }

    #[inline]
    pub(super) fn last_stmt_with(&self, block_id: usize, flag: u8) -> Option<usize> {
        self.blocks[block_id]
            .stmts
            .iter()
            .rposition(|n| n.flags.has(flag))
    }
}

pub(super) fn get_or_scan_rw<'a>(
    cache: &'a mut Option<LocalRwSummary>,
    stmts: &[Stmt],
    local_names: &HashSet<String>,
) -> &'a LocalRwSummary {
    cache.get_or_insert_with(|| scan_local_rw_usage(stmts, Some(local_names)))
}

pub(in crate::lower::js) fn prune_redundant_bracketed_counter_spills(
    stmts: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    if !stmts_have_loop(stmts) || stmts_have_mutating_nested_fn(stmts) {
        return false;
    }
    props::prune_redundant_bracketed_counter_spills(stmts, local_names)
}

fn hoist_loop_invariant_props_inner(
    stmts: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
    immutable_slices: &HashSet<String>,
    readonly_slice_descriptors: &HashSet<String>,
    readonly_flat_pairs: &[(String, String)],
    readonly_callees: Option<&BTreeSet<JsName>>,
) -> bool {
    if !stmts_have_loop(stmts) || stmts_have_mutating_nested_fn(stmts) {
        return false;
    }
    let mut cached_rw: Option<LocalRwSummary> = None;
    let sink_changed = sink_speculative_loop_stmts(stmts, local_names, &mut cached_rw);
    let mut escaped_locals: HashSet<String> = HashSet::new();
    collect_escaped_idents_stmts(stmts, local_names, &mut escaped_locals);
    let (fn_ident_reads, fn_has_raw) = count_all_ident_reads_in_fn(stmts);
    let mut state = LicmState::default();
    state.non_null.extend(immutable_slices.iter().cloned());
    let mut cx = HoistPropsCx {
        local_names,
        extra_decls,
        escaped_locals: &mut escaped_locals,
        immutable_slices,
        readonly_slice_descriptors,
        readonly_flat_pairs,
        readonly_callees,
        fn_ident_reads,
        fn_has_raw,
        fallback: FallbackSuppression::default(),
        changed: false,
    };
    hoist_props_in_block(stmts, &mut cx, &mut state);
    if cx.changed {
        cached_rw = None;
    }
    let norm_changed = iv_norm::normalize_counted_loops_in_block(stmts);
    if norm_changed {
        cached_rw = None;
    }
    let counter_changed =
        props::promote_loop_scalar_counters(stmts, cx.local_names, cx.extra_decls, &mut cached_rw);
    if counter_changed {
        cached_rw = None;
    }
    let unswitch_changed = copy_opt::unswitch_invariant_loop_guards(stmts, cx.local_names);
    if unswitch_changed {
        cached_rw = None;
    }
    let copy_changed = copy_opt::optimize_typed_array_copy_loops(
        stmts,
        cx.local_names,
        cx.extra_decls,
        &mut cached_rw,
    );
    if copy_changed {
        cached_rw = None;
    }
    let iv_changed = iv_norm::strength_reduce_loop_iv_muls(
        stmts,
        cx.local_names,
        cx.extra_decls,
        &mut cached_rw,
    );
    sink_changed
        || cx.changed
        || norm_changed
        || counter_changed
        || unswitch_changed
        || copy_changed
        || iv_changed
}

pub(super) fn hoist_props_in_block(
    stmts: &mut Vec<Stmt>,
    cx: &mut HoistPropsCx<'_>,
    state: &mut LicmState,
) {
    let (tree, root) = LoopTree::build(stmts, false);
    hoist_props_in_block_with_tree(stmts, &tree, root, cx, state, false);
}

fn hoist_props_in_block_with_tree(
    stmts: &mut Vec<Stmt>,
    tree: &LoopTree,
    block_id: usize,
    cx: &mut HoistPropsCx<'_>,
    state: &mut LicmState,
    need_state_after: bool,
) {
    let Some(last_loop_orig) = tree.last_stmt_with(block_id, LoopTreeFlags::HAS_LOOP) else {
        if need_state_after {
            update_licm_state_stmts(stmts, state, cx.local_names, cx.readonly_callees);
        }
        return;
    };
    let mut i = 0usize;
    let mut orig_idx = 0usize;
    while orig_idx <= last_loop_orig {
        let need_after_i = orig_idx < last_loop_orig || need_state_after;
        if stmts[i].as_loop().is_some() {
            let spliced = hoist_loop_props(stmts, i, cx, state);
            i += spliced + 1;
        } else {
            let node = &tree.block(block_id).stmts[orig_idx];
            hoist_props_in_stmt_with_tree(&mut stmts[i], tree, node, cx, state, need_after_i);
            i += 1;
        }
        orig_idx += 1;
    }
    if need_state_after && i < stmts.len() {
        update_licm_state_stmts(&stmts[i..], state, cx.local_names, cx.readonly_callees);
    }
}

pub(super) fn static_prop_access(expr: &Expr) -> Option<(&Expr, &str)> {
    match expr {
        Expr::Member(obj, prop) => Some((obj.as_ref(), prop.as_str())),
        Expr::Index(obj, key) => match key.as_ref() {
            Expr::Str(prop) => Some((obj.as_ref(), prop.as_str())),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn static_target_prop_access(target: &AssignTarget) -> Option<(&Expr, &str)> {
    match target {
        AssignTarget::Member { object: obj, prop } => Some((obj.as_ref(), prop.as_str())),
        AssignTarget::Index(obj, key) => match key.as_ref() {
            Expr::Str(prop) => Some((obj.as_ref(), prop.as_str())),
            _ => None,
        },
        AssignTarget::Ident(_) => None,
    }
}

fn record_binding_init(
    name: &str,
    init: Option<&Expr>,
    state: &mut LicmState,
    local_names: &HashSet<String>,
    readonly_callees: Option<&BTreeSet<JsName>>,
) {
    if let Some(rhs) = init {
        state.record_unconditional_expr(rhs, local_names, readonly_callees);
        let alias = static_prop_access(rhs).and_then(|(base, prop)| match base {
            Expr::Ident(b) => Some((b.clone(), prop.to_owned())),
            _ => None,
        });
        let guaranteed_nn = is_guaranteed_non_null_rhs_in(rhs, state);
        let is_fresh_obj = is_fresh_unaliased_rhs(rhs);
        let is_fresh_buf = is_fresh_vec_with_fresh_buf_rhs(rhs);
        state.invalidate_ident(name);
        if guaranteed_nn {
            state.non_null.insert(name.to_owned());
        }
        if is_fresh_obj {
            state.fresh_unaliased_objs.insert(name.to_owned());
        }
        if is_fresh_buf {
            state.fresh_unaliased_bufs.insert(name.to_owned());
        }
        if let Some((b, p)) = alias {
            if b != name {
                state.prop_aliases.insert(name.to_owned(), (b, p));
            }
        }
    } else {
        state.invalidate_ident(name);
    }
}

fn step_expr_licm_state(
    expr: &Expr,
    state: &mut LicmState,
    local_names: &HashSet<String>,
    readonly_callees: Option<&BTreeSet<JsName>>,
) {
    match expr {
        Expr::Seq(items) => {
            for item in items {
                step_expr_licm_state(item, state, local_names, readonly_callees);
            }
        }
        Expr::Assign(lhs, rhs) => {
            state.record_unconditional_expr(rhs, local_names, readonly_callees);
            if let AssignTarget::Ident(dst) = lhs {
                let dst_clone = dst.clone();
                let alias = static_prop_access(rhs.as_ref()).and_then(|(base, prop)| match base {
                    Expr::Ident(b) => Some((b.clone(), prop.to_owned())),
                    _ => None,
                });
                let guaranteed_nn = is_guaranteed_non_null_rhs_in(rhs, state);
                let is_fresh_obj = is_fresh_unaliased_rhs(rhs);
                let is_fresh_buf = is_fresh_vec_with_fresh_buf_rhs(rhs);
                state.invalidate_ident(&dst_clone);
                if guaranteed_nn {
                    state.non_null.insert(dst_clone.clone());
                }
                if is_fresh_obj {
                    state.fresh_unaliased_objs.insert(dst_clone.clone());
                }
                if is_fresh_buf {
                    state.fresh_unaliased_bufs.insert(dst_clone.clone());
                }
                if let Some((b, p)) = alias {
                    if b != dst_clone {
                        state.prop_aliases.insert(dst_clone, (b, p));
                    }
                }
            } else {
                state.record_unconditional_assign_target(lhs, local_names, readonly_callees);
                let mut written = HashSet::new();
                match lhs {
                    AssignTarget::Ident(_) => unreachable!(),
                    AssignTarget::Member { object: obj, prop } => {
                        state.invalidate_prop_name(prop.as_str());
                        collect_written_idents_expr(obj, &mut written);
                    }
                    AssignTarget::Index(obj, key) => {
                        match key.as_ref() {
                            Expr::Str(prop) => state.invalidate_prop_name(prop),
                            Expr::Member(_, p) if p == mires_jsast::ptr::OFF => {
                                state.invalidate_calls();
                            }
                            _ => {}
                        }
                        collect_written_idents_expr(obj, &mut written);
                        collect_written_idents_expr(key, &mut written);
                    }
                }
                for w in written {
                    state.invalidate_ident(&w);
                }
            }
        }
        other => {
            state.record_unconditional_expr(other, local_names, readonly_callees);
            let mut written = HashSet::new();
            collect_written_idents_expr(other, &mut written);
            for w in written {
                state.invalidate_ident(&w);
            }
        }
    }
}

fn join_licm_states(a: &LicmState, b: &LicmState) -> LicmState {
    let non_null = a.non_null.intersection(&b.non_null).cloned().collect();
    let non_null_props = a
        .non_null_props
        .intersection(&b.non_null_props)
        .cloned()
        .collect();
    let prop_aliases = a
        .prop_aliases
        .iter()
        .filter(|(k, v)| b.prop_aliases.get(*k) == Some(*v))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let fresh_unaliased_objs = a
        .fresh_unaliased_objs
        .intersection(&b.fresh_unaliased_objs)
        .cloned()
        .collect();
    let fresh_unaliased_bufs = a
        .fresh_unaliased_bufs
        .intersection(&b.fresh_unaliased_bufs)
        .cloned()
        .collect();
    LicmState {
        non_null,
        non_null_props,
        prop_aliases,
        fresh_unaliased_objs,
        fresh_unaliased_bufs,
    }
}

fn update_licm_state_stmts(
    stmts: &[Stmt],
    state: &mut LicmState,
    local_names: &HashSet<String>,
    readonly_callees: Option<&BTreeSet<JsName>>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                step_expr_licm_state(e, state, local_names, readonly_callees);
            }
            Stmt::Let(n, init) => {
                record_binding_init(n, init.as_ref(), state, local_names, readonly_callees);
            }
            Stmt::Const(n, rhs) => {
                record_binding_init(n, Some(rhs), state, local_names, readonly_callees);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    record_binding_init(n, init.as_ref(), state, local_names, readonly_callees);
                }
            }
            Stmt::Block(b) => update_licm_state_stmts(b, state, local_names, readonly_callees),
            Stmt::If(cond, a, b) => {
                state.record_unconditional_expr(cond, local_names, readonly_callees);
                let mut a_st = state.clone();
                update_licm_state_stmts(a, &mut a_st, local_names, readonly_callees);
                let a_div = stmts_definitely_diverge(a);
                if let Some(eb) = b {
                    let mut b_st = state.clone();
                    update_licm_state_stmts(eb, &mut b_st, local_names, readonly_callees);
                    let b_div = stmts_definitely_diverge(eb);
                    if b_div && !a_div {
                        *state = a_st;
                    } else if a_div && !b_div {
                        *state = b_st;
                    } else {
                        *state = join_licm_states(&a_st, &b_st);
                    }
                } else if !a_div {
                    *state = join_licm_states(state, &a_st);
                }
            }
            other => {
                let mut written = HashSet::new();
                let mut prop_w = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(other),
                    &mut written,
                    WriteScanMode::NON_DIVERGING,
                );
                collect_any_prop_name_writes_stmts(std::slice::from_ref(other), &mut prop_w);
                let has_call = stmts_have_mutating_call(
                    std::slice::from_ref(other),
                    local_names,
                    readonly_callees,
                    false,
                );
                state.invalidate_effects(written, prop_w, has_call);
                prune_escaped_fresh_stmts(
                    std::slice::from_ref(other),
                    &mut state.fresh_unaliased_objs,
                    &mut state.fresh_unaliased_bufs,
                );
            }
        }
    }
}

fn hoist_props_if_with_tree(
    cond: &Expr,
    branches: (&mut Vec<Stmt>, &mut Option<Vec<Stmt>>),
    tree: &LoopTree,
    children: &StmtTreeChildren,
    cx: &mut HoistPropsCx<'_>,
    state: &mut LicmState,
    need_state_after: bool,
) {
    let (a, b) = branches;
    let (a_id, b_id) = match children {
        StmtTreeChildren::One(aid) => (*aid, None),
        StmtTreeChildren::Two(aid, bid) => (*aid, Some(*bid)),
        _ => unreachable!(),
    };
    let a_has_loop = tree.block_has(a_id, LoopTreeFlags::HAS_LOOP);
    let b_has_loop = b_id.is_some_and(|id| tree.block_has(id, LoopTreeFlags::HAS_LOOP));

    if !need_state_after {
        if !a_has_loop && !b_has_loop {
            return;
        }
        state.record_unconditional_expr(cond, cx.local_names, cx.readonly_callees);
        if a_has_loop && b_has_loop {
            let mut a_st = state.clone();
            hoist_props_in_block_with_tree(a, tree, a_id, cx, &mut a_st, false);
            if let (Some(eb), Some(eb_id)) = (b.as_mut(), b_id) {
                let prev_fallback = cx.fallback;
                cx.fallback = cx.fallback.suppress_for_guard(cond);
                hoist_props_in_block_with_tree(eb, tree, eb_id, cx, state, false);
                cx.fallback = prev_fallback;
            }
        } else if a_has_loop {
            hoist_props_in_block_with_tree(a, tree, a_id, cx, state, false);
        } else if let (Some(eb), Some(eb_id)) = (b.as_mut(), b_id) {
            hoist_props_in_block_with_tree(eb, tree, eb_id, cx, state, false);
        }
        return;
    }

    state.record_unconditional_expr(cond, cx.local_names, cx.readonly_callees);
    let mut a_st = state.clone();
    hoist_props_in_block_with_tree(a, tree, a_id, cx, &mut a_st, true);
    let a_div = stmts_definitely_diverge(a);

    if let (Some(eb), Some(eb_id)) = (b.as_mut(), b_id) {
        let mut b_st = state.clone();
        let prev_fallback = cx.fallback;
        if b_has_loop && a_has_loop {
            cx.fallback = cx.fallback.suppress_for_guard(cond);
        }
        hoist_props_in_block_with_tree(eb, tree, eb_id, cx, &mut b_st, true);
        cx.fallback = prev_fallback;
        let b_div = stmts_definitely_diverge(eb);
        if b_div && !a_div {
            *state = a_st;
        } else if a_div && !b_div {
            *state = b_st;
        } else {
            *state = join_licm_states(&a_st, &b_st);
        }
    } else if !a_div {
        *state = join_licm_states(state, &a_st);
    }
}

fn hoist_props_switch_with_tree(
    disc: &Expr,
    cases: &mut [jsast::SwitchCase],
    tree: &LoopTree,
    case_ids: &[usize],
    cx: &mut HoistPropsCx<'_>,
    state: &mut LicmState,
    need_state_after: bool,
) {
    let any_case_has_loop = case_ids
        .iter()
        .any(|&id| tree.block_has(id, LoopTreeFlags::HAS_LOOP));
    if any_case_has_loop || need_state_after {
        state.record_unconditional_expr(disc, cx.local_names, cx.readonly_callees);
    }
    for (c, &case_id) in cases.iter_mut().zip(case_ids) {
        if tree.block_has(case_id, LoopTreeFlags::HAS_LOOP) {
            let mut c_st = state.clone();
            hoist_props_in_block_with_tree(c.body_mut(), tree, case_id, cx, &mut c_st, false);
        }
    }
    if !need_state_after {
        return;
    }
    let mut written = HashSet::new();
    let mut prop_w = HashSet::new();
    let mut has_call = false;
    for c in cases.iter() {
        collect_written_idents_stmts_with(c.body(), &mut written, WriteScanMode::NON_DIVERGING);
        collect_any_prop_name_writes_stmts(c.body(), &mut prop_w);
        has_call |= stmts_have_mutating_call(c.body(), cx.local_names, cx.readonly_callees, false);
    }
    state.invalidate_effects(written, prop_w, has_call);
    for c in cases.iter() {
        prune_escaped_fresh_stmts(
            c.body(),
            &mut state.fresh_unaliased_objs,
            &mut state.fresh_unaliased_bufs,
        );
    }
}

fn hoist_props_in_stmt_with_tree(
    stmt: &mut Stmt,
    tree: &LoopTree,
    node: &StmtTreeNode,
    cx: &mut HoistPropsCx<'_>,
    state: &mut LicmState,
    need_state_after: bool,
) {
    match stmt {
        Stmt::If(cond, a, b) => {
            hoist_props_if_with_tree(
                cond,
                (a, b),
                tree,
                &node.children,
                cx,
                state,
                need_state_after,
            );
        }
        Stmt::Switch(disc, cases) => {
            let StmtTreeChildren::Many(case_ids) = &node.children else {
                unreachable!()
            };
            hoist_props_switch_with_tree(disc, cases, tree, case_ids, cx, state, need_state_after);
        }
        Stmt::Block(b) => {
            let StmtTreeChildren::One(b_id) = node.children else {
                unreachable!()
            };
            hoist_props_in_block_with_tree(b, tree, b_id, cx, state, need_state_after);
        }
        Stmt::TryCatch { body, handler, .. } => {
            let StmtTreeChildren::Two(b_id, h_id) = node.children else {
                unreachable!()
            };
            let b_has_loop = tree.block_has(b_id, LoopTreeFlags::HAS_LOOP);
            let h_has_loop = tree.block_has(h_id, LoopTreeFlags::HAS_LOOP);
            if b_has_loop {
                if !h_has_loop && !need_state_after {
                    hoist_props_in_block_with_tree(body, tree, b_id, cx, state, false);
                } else {
                    let mut b_st = state.clone();
                    hoist_props_in_block_with_tree(body, tree, b_id, cx, &mut b_st, false);
                }
            }
            if h_has_loop || need_state_after {
                let mut written = HashSet::new();
                collect_written_idents_stmts_with(body, &mut written, WriteScanMode::ALL);
                state.invalidate_effects(written, std::iter::empty(), true);
                prune_escaped_fresh_stmts(
                    body,
                    &mut state.fresh_unaliased_objs,
                    &mut state.fresh_unaliased_bufs,
                );
            }
            if h_has_loop {
                if !need_state_after {
                    hoist_props_in_block_with_tree(handler, tree, h_id, cx, state, false);
                } else {
                    let mut h_st = state.clone();
                    hoist_props_in_block_with_tree(handler, tree, h_id, cx, &mut h_st, false);
                }
            }
            if need_state_after {
                let mut h_written = HashSet::new();
                collect_written_idents_stmts_with(handler, &mut h_written, WriteScanMode::ALL);
                state.invalidate_effects(h_written, std::iter::empty(), true);
                prune_escaped_fresh_stmts(
                    handler,
                    &mut state.fresh_unaliased_objs,
                    &mut state.fresh_unaliased_bufs,
                );
            }
        }
        Stmt::Labeled(_, inner) => {
            let StmtTreeChildren::One(inner_block_id) = node.children else {
                unreachable!()
            };
            let inner_node = &tree.block(inner_block_id).stmts[0];
            match inner.as_mut() {
                Stmt::Block(b) => {
                    let StmtTreeChildren::One(b_id) = inner_node.children else {
                        unreachable!()
                    };
                    if tree.block_has(b_id, LoopTreeFlags::HAS_LOOP) {
                        if !need_state_after {
                            hoist_props_in_block_with_tree(b, tree, b_id, cx, state, false);
                        } else {
                            let mut b_st = state.clone();
                            hoist_props_in_block_with_tree(b, tree, b_id, cx, &mut b_st, false);
                        }
                    }
                    if need_state_after {
                        let mut written = HashSet::new();
                        let mut prop_w = HashSet::new();
                        collect_written_idents_stmts_with(b, &mut written, WriteScanMode::ALL);
                        collect_any_prop_name_writes_stmts(b, &mut prop_w);
                        let has_call =
                            stmts_have_mutating_call(b, cx.local_names, cx.readonly_callees, false);
                        state.invalidate_effects(written, prop_w, has_call);
                        prune_escaped_fresh_stmts(
                            b,
                            &mut state.fresh_unaliased_objs,
                            &mut state.fresh_unaliased_bufs,
                        );
                    }
                }
                Stmt::Switch(disc, cases) => {
                    let StmtTreeChildren::Many(case_ids) = &inner_node.children else {
                        unreachable!()
                    };
                    hoist_props_switch_with_tree(
                        disc,
                        cases,
                        tree,
                        case_ids,
                        cx,
                        state,
                        need_state_after,
                    );
                }
                Stmt::If(cond, a, b) => {
                    hoist_props_if_with_tree(
                        cond,
                        (a, b),
                        tree,
                        &inner_node.children,
                        cx,
                        state,
                        need_state_after,
                    );
                }
                _ => {
                    if need_state_after {
                        let mut written = HashSet::new();
                        collect_written_idents_stmts_with(
                            std::slice::from_ref(inner.as_ref()),
                            &mut written,
                            WriteScanMode::NON_DIVERGING,
                        );
                        state.invalidate_effects(written, std::iter::empty(), true);
                        prune_escaped_fresh_stmts(
                            std::slice::from_ref(inner.as_ref()),
                            &mut state.fresh_unaliased_objs,
                            &mut state.fresh_unaliased_bufs,
                        );
                    }
                }
            }
        }
        Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) if need_state_after => {
            step_expr_licm_state(e, state, cx.local_names, cx.readonly_callees);
        }
        Stmt::Let(n, init) if need_state_after => {
            record_binding_init(n, init.as_ref(), state, cx.local_names, cx.readonly_callees);
        }
        Stmt::Const(n, rhs) if need_state_after => {
            record_binding_init(n, Some(rhs), state, cx.local_names, cx.readonly_callees);
        }
        Stmt::Lets(decls) if need_state_after => {
            for (n, init) in decls {
                record_binding_init(n, init.as_ref(), state, cx.local_names, cx.readonly_callees);
            }
        }
        _ => {}
    }
}
