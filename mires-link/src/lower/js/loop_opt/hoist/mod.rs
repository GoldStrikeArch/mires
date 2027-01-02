//! Loop normalization, guard unswitching, TypedArray copy-loop lowering, and IV strength reduction
//! (Step B6).

mod copy_opt;
mod iv_norm;

#[cfg(test)]
use std::collections::BTreeSet;
use std::collections::HashSet;

use mires_jsast::jsast::{self, ArgOrElem, Expr, Stmt, Visit};

#[cfg(test)]
use crate::item::JsName;
use crate::lower::js::ast_util::{scan_local_rw_usage, LocalRwSummary};
use crate::lower::js::loop_opt::util::{stmts_have_loop, stmts_have_mutating_nested_fn};

/// Proven-immutable slice descriptors (`&[T]` / `&mut [T]`) whose `$b`/`$o`/`$l` descriptor
/// fields are immutable throughout the function.
#[derive(Default)]
pub(in crate::lower::js) struct ImmutableSliceFacts {
    /// Non-flat slice descriptors (`&[T]` and `&mut [T]`) whose `$b`/`$o`/`$l` descriptor fields
    /// are immutable throughout the function.
    pub descriptors: HashSet<String>,
}

/// Compact bitmask of pre-computed subtree properties in [`LoopTree`].
#[derive(Clone, Copy, Default)]
pub(super) struct LoopTreeFlags(u8);

impl LoopTreeFlags {
    pub(super) const HAS_WHILE: u8 = 1 << 0;
    pub(super) const HAS_BULK_SET: u8 = 1 << 1;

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

/// Pre-computed O(N) `while`-loop (and optional TypedArray bulk-set) summary over all blocks
/// of a statement list, eliminating repeated O(D^2) scans on chained `if`/`else`.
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
                Stmt::Block(b) | Stmt::LoopForever(b) => {
                    let id = self.build_block(b, scan_bulk_set);
                    StmtTreeNode {
                        flags: self.blocks[id].flags,
                        children: StmtTreeChildren::One(id),
                    }
                }
                Stmt::While(c, b) => {
                    let id = self.build_block(b, scan_bulk_set);
                    let mut f = self.blocks[id].flags.with(LoopTreeFlags::HAS_WHILE);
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

/// Runs the Step B6 JS-AST loop passes (`iv_norm` + `copy_opt`) in canonical order.
pub(in crate::lower::js) fn optimize_loops(
    stmts: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) -> bool {
    if !stmts_have_loop(stmts) || stmts_have_mutating_nested_fn(stmts) {
        return false;
    }
    let norm_changed = iv_norm::normalize_counted_loops_in_block(stmts);
    let unswitch_changed = copy_opt::unswitch_invariant_loop_guards(stmts, local_names);
    let mut cached_rw: Option<LocalRwSummary> = None;
    let copy_changed =
        copy_opt::optimize_typed_array_copy_loops(stmts, local_names, extra_decls, &mut cached_rw);
    if copy_changed {
        cached_rw = None;
    }
    let iv_changed =
        iv_norm::strength_reduce_loop_iv_muls(stmts, local_names, extra_decls, &mut cached_rw);
    norm_changed || unswitch_changed || copy_changed || iv_changed
}

#[cfg(test)]
pub(in crate::lower::js) fn hoist_loop_invariant_props(
    stmts: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
    _immutable_slices: &HashSet<String>,
    _readonly_callees: Option<&BTreeSet<JsName>>,
) -> bool {
    optimize_loops(stmts, local_names, extra_decls)
}
